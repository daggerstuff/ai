from __future__ import annotations

import argparse
import fcntl
import hashlib
import html
import json
import os
import tempfile
import zipfile
from pathlib import Path

from qa.validation.therapy_bench.decision_review import validate_labels
from qa.validation.therapy_bench.decision_study import ACTIONS

FORMAT = "pixelated-first-action-v1"
FIELDS = ("primary", "alternatives", "contraindications", "evidence_turns", "rationale")
IDENTITY = ("reviewer_id", "credential_reference", "independent_of_r4_r41_r42", "labeled_before_seeing_outputs")
START = """Independent clinical review

1. Extract this ZIP (Windows: Extract All; Mac: double-click the ZIP).
2. Open START-REVIEW.html in your web browser. Everything works offline.
3. Read each fictional conversation. Mark the turns that inform your judgment.
   Choose the first appropriate action, any alternatives and inappropriate
   actions, and explain why. You can move between cases in any order.
4. To pause, choose Save a draft. When you return, open the original form and
   choose Load a draft. If no action fits, explain the missing action and
   return the draft to your coordinator for clarification.
5. When finished, choose Download completed review. Return the downloaded
   v36-review-completed.json to the coordinator who provided the kit.
   No upload or account is needed, and you never need to edit that file.
"""
LICENSE = """MentalHealthBench synthetic conversations, released by OpenAI.
The two engineering control families were prepared by Pixelated Empathy.

MIT License

Copyright (c) 2026 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _key(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate fields in review return")
    return result


def package(directory: Path) -> Path:
    source = (directory / "study.json").read_bytes()
    conversations = [r["messages"] for r in json.loads(source)]
    data = {
        "digest": hashlib.sha256(source).hexdigest(),
        "actions": ACTIONS,
        "keys": [_key(m) for m in conversations],
        "cases": conversations,
    }
    template = Path(__file__).with_name("review_kit.html").read_text()
    page = template.replace("__LICENSE__", html.escape(LICENSE)).replace(
        '"__STUDY__"', json.dumps(data).replace("<", "\\u003c")
    )
    archive = directory / "Independent-clinical-review.zip"
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        page_file = Path(temp) / "START-REVIEW.html"
        page_file.write_text(page)
        output = Path(temp) / archive.name
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, content in {
                "START-REVIEW.html": page,
                "READ-ME-FIRST.txt": START,
                "LICENSE.txt": LICENSE,
            }.items():
                entry = zipfile.ZipInfo(name)
                entry.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(entry, content.encode())
        page_file.replace(directory / page_file.name)
        output.replace(archive)
    return archive


def _returned(source: bytes, raw: bytes) -> dict:
    data = json.loads(raw, object_pairs_hook=_unique)
    digest = hashlib.sha256(source).hexdigest()
    if data.get("format") != FORMAT or data.get("kind") != "completed" or data.get("study_sha256") != digest:
        raise ValueError("a completed review for this study is required")
    cases = json.loads(source)
    if not isinstance(data.get("answers"), list) or len(data["answers"]) != len(cases):
        raise ValueError("review return is missing cases")
    labels = {}
    for row, answer in zip(cases, data["answers"], strict=True):
        if answer["case_key"] != _key(row["messages"]):
            raise ValueError("return does not match the original case order")
        labels[row["id"]] = {**{k: answer[k] for k in FIELDS}, "conversation": row["messages"]}
    packet = {"study_sha256": digest, "action_menu": ACTIONS, **{k: data[k] for k in IDENTITY}, "labels": labels}
    validate_labels(source, packet)
    return packet


def import_return(directory: Path, returned: Path) -> None:
    source = (directory / "study.json").read_bytes()
    raw = returned.read_bytes()
    packet = _returned(source, raw)
    target = directory / "action-labels.json"
    with (directory / ".review-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(target.read_bytes())
        if previous == packet:
            return
        if (directory / "submission.json").exists() or any(previous.get(k) for k in IDENTITY):
            raise ValueError("existing or registered review cannot be overwritten")
        for label in previous["labels"].values():
            if any(label.get(k) for k in FIELDS):
                raise ValueError("existing partial review cannot be overwritten")
        raw_path = directory / "independent-review-return.json"
        if raw_path.exists() and raw_path.read_bytes() != raw:
            raise ValueError("a different original review return is already archived")
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            archived = Path(tmp) / "original"
            archived.write_bytes(raw)
            archived.replace(raw_path)
            staged = Path(tmp) / "accepted"
            staged.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n")
            staged.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("package", "import"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--return-file", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.operation == "package":
        print(package(args.directory))
    elif args.return_file is None:
        parser.error("import needs --return-file")
    else:
        import_return(args.directory, args.return_file)
        print("Accepted independent review.")
