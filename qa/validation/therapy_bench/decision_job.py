from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from qa.validation.therapy_bench.decision_review import blind, predictor_report, validate_labels
from qa.validation.therapy_bench.decision_study import expand
from qa.validation.therapy_bench.review_kit import import_return
from training.launch import r2_sync
from training.ovh_v23_qwen3_8b import submit

HERE = Path(__file__).parent
CODE_ROOT = HERE.resolve().parents[2]
REPO = Path(os.environ.get("PIXELATED_STUDY_PROJECT", CODE_ROOT.parent)).resolve()
PRIOR = REPO / "planning/v35-repair/fresh-run-20261206"
IMAGE = "pytorch/pytorch@sha256:3bb77138e105723dd4ed760b82fb63d8310ae3a1afc58f76e0ecf0f776568d33"
RESULTS = (
    "receipt.json",
    "results.jsonl",
    "manifest.json",
    "conditions.jsonl",
    "predictions.json",
    "predictor-report.json",
)
LAUNCH = """set -eu
export PYTHONPATH="$ROOT/code"
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/hf"
export PYTHONUSERBASE="$ROOT/packages"
export XDG_CACHE_HOME="$ROOT/cache"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/torchinductor"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
python -m compileall -q "$ROOT/code"
python -m pip install --user --quiet --no-cache-dir --break-system-packages \
    transformers==5.22.2 peft==0.21.3 accelerate==1.15.0 click==8.5.1 spin==0.19
if [ "${IMPORT_ONLY:-0}" = "1" ]; then
    python -c 'import sys; from qa.validation.therapy_bench import run_decision_study; print(sys.version)'
    exit 0
fi
python -m qa.validation.therapy_bench.run_decision_study
"""


# Polling retry bounds
EARLY_ATTEMPT_LIMIT = 2
FINAL_ATTEMPT_INDEX = 4


def _client() -> tuple[Any, str]:
    settings = dotenv_values(REPO / ".env")
    for k in (*r2_sync.REQUIRED_ENV, r2_sync.DEFAULT_BUCKET_ENV):
        if settings.get(k):
            os.environ.setdefault(k, settings[k])
    return r2_sync.client(), r2_sync.credentials()[r2_sync.DEFAULT_BUCKET_ENV]


def _code(revision: str) -> dict[str, bytes]:
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("supply the full reviewed ai commit SHA")

    def pinned(path: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(REPO / "ai"), "show", revision + ":" + path])

    if pinned("qa/validation/therapy_bench/decision_job.py") != Path(__file__).read_bytes():
        raise ValueError("launcher differs from reviewed revision")
    for path in (
        "training/ovh_v23_qwen3_8b/submit.py",
        "training/launch/r2_sync.py",
        "qa/validation/therapy_bench/decision_review.py",
        "qa/validation/therapy_bench/decision_study.py",
        "qa/validation/therapy_bench/review_kit.py",
    ):
        if pinned(path) != (CODE_ROOT / path).read_bytes():
            raise ValueError("local submission dependency differs from reviewed revision")
    bundle = {"code/launch.sh": LAUNCH.encode()}
    for name in ("decision_study.py", "run_decision_study.py", "decision_review.py", "paired_eval.py"):
        path = "qa/validation/therapy_bench/" + name
        bundle["code/" + path] = pinned(path)
    return bundle


def _smoke(bundle: dict[str, bytes]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for name, payload in bundle.items():
            file = base / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(payload)
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--mount",
                f"type=bind,src={tmp},dst=/staged,readonly",
                "-e",
                "ROOT=/tmp/work",
                "-e",
                "IMPORT_ONLY=1",
                IMAGE,
                "bash",
                "-ec",
                'mkdir -p "$ROOT"; cp -r /staged/code "$ROOT"; bash "$ROOT/code/launch.sh"',
            ],
            check=True,
        )


def _launch(directory: Path, revision: str) -> None:
    source = (directory / "study.json").read_bytes()
    review = (directory / "action-labels.json").read_bytes()
    references = validate_labels(source, json.loads(review))
    bundle = _code(revision)
    _smoke(bundle)

    def prior_record(name: str, digest: str) -> dict:
        raw = (PRIOR / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("prior run evidence differs from pinned input")
        return json.loads(raw)

    config = prior_record("config.json", "2b0b5c1f52a9353c6a0ffa6b79d97273be018044bffbd7ca1bfb75ecda9f5a6b")
    cases = [{k: c[k] for k in ("id", "family", "stratum", "messages")} for c in json.loads(source)]
    codes = {cid: {k: r[k] for k in ("primary", "alternatives", "contraindications")} for cid, r in references.items()}
    bundle["data/study.json"] = json.dumps(cases).encode()
    bundle["data/references.json"] = json.dumps(codes).encode()
    config["run_id"] = directory.name
    bundle["data/config.json"] = json.dumps(config, sort_keys=True).encode()
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in bundle.items()}
    prefix = "evals/" + directory.name
    inputs = {k: f"{prefix}/inputs/{digests[k]}/{k}" for k in bundle}
    outputs = {k: f"{prefix}/{k}" for k in RESULTS}
    prior = prior_record("job.json", "83bfade3a8edd37e28685bd55407ebd40a8366089324ea430434e1f5e4011d64")
    for arm, old in (("base", "v33-means-securing"), ("sft", "v35-reviewed-26-fffbf4bd")):
        for k, digest in prior["inputs_sha256"].items():
            if k.startswith(arm + "/"):
                inputs[k] = "runs/" + old + "/adapter-final/" + k.split("/", 1)[1]
                digests[k] = digest
    spec = {
        "name": directory.name,
        "submission_id": secrets.token_hex(16),
        "inputs_sha256": digests,
        "outputs": outputs,
        "code_revision": revision,
        "image": IMAGE,
        "review_sha256": hashlib.sha256(review).hexdigest(),
        "study_sha256": hashlib.sha256(source).hexdigest(),
    }
    client, bucket = _client()
    for k, payload in bundle.items():
        client.put_object(Bucket=bucket, Key=inputs[k], Body=payload)
    downloads = r2_sync.presign(list(inputs.values()), bucket=bucket, method="get", s3_client=client)
    uploads = r2_sync.presign(list(outputs.values()), bucket=bucket, method="put", s3_client=client)
    plan = {
        "download": {k: downloads[v] for k, v in inputs.items()},
        "sha256": digests,
        "upload": {k: uploads[v] for k, v in outputs.items()},
    }
    flavor = "l4-1-gpu"
    args = submit.build_command(
        image=IMAGE,
        name=directory.name,
        flavor=flavor,
        gpu=1,
        timeout="75m",
        env=submit.build_job_env(plan=plan, run_name=directory.name, flavor=flavor),
    )
    with (directory / "submission.json").open("x") as out:
        json.dump(spec, out, indent=2)
        out.flush()
        os.fsync(out.fileno())
    label = "pixelated-study=" + spec["submission_id"]
    result = subprocess.run([*args[:3], "-o", "json", "--label", label, *args[3:]], capture_output=True, check=False)
    if result.returncode:
        _recover_id(directory, spec)
        return
    job_id = json.loads(result.stdout)["id"]
    _save_id(directory, job_id)
    print(job_id)


def _save_id(directory: Path, job_id: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
        stream.write(job_id + "\n")
    Path(stream.name).replace(directory / "job-id")


def _recover_id(directory: Path, spec: dict) -> None:
    label = "pixelated-study=" + spec["submission_id"]
    for attempt in range(3):
        jobs = json.loads(
            subprocess.check_output(
                ["ovhai", "job", "list", "--all", "--label-selector", label, "-o", "json"], timeout=45
            )
        )
        matches = [
            j["id"]
            for j in jobs
            if j["spec"]["name"] == spec["name"] and j["spec"]["labels"].get("pixelated-study") == spec["submission_id"]
        ]
        if len(matches) == 1:
            _save_id(directory, matches[0])
            return
        if matches:
            break
        if attempt < EARLY_ATTEMPT_LIMIT:
            time.sleep(3)
    raise RuntimeError("OVH has no unique job matching the recorded submission; no second job was launched")


def _fetch_job_state(job_id: str, *, watch: bool) -> dict:
    for attempt in range(5):
        try:
            return json.loads(subprocess.check_output(["ovhai", "job", "get", job_id, "-o", "json"], timeout=45))
        except subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError:
            if not watch or attempt == FINAL_ATTEMPT_INDEX:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _wait_for_job_done(spec: dict, job_id: str, *, watch: bool) -> None:
    while True:
        state = _fetch_job_state(job_id, watch=watch)
        if (
            state["spec"]["name"] != spec["name"]
            or state["spec"]["labels"].get("pixelated-study") != spec["submission_id"]
        ):
            raise ValueError("job ID and run name disagree")
        status = state["status"]["state"]
        if status == "DONE":
            return
        if not watch or status in {"FAILED", "ERROR", "INTERRUPTED", "TIMEOUT", "DELETED", "SYNC_FAILED"}:
            sys.exit("job state: " + status)
        time.sleep(30)


def _validate_staged_outputs(directory: Path, staging: Path, spec: dict) -> None:
    receipt = json.loads((staging / "receipt.json").read_bytes())
    if set(receipt["sha256"]) != set(RESULTS) - {"receipt.json"}:
        raise ValueError("receipt object set mismatch")
    for k, h in receipt["sha256"].items():
        if hashlib.sha256((staging / k).read_bytes()).hexdigest() != h:
            raise ValueError("result digest mismatch")
    manifest = json.loads((staging / "manifest.json").read_bytes())
    expected_cases = len(json.loads((directory / "study.json").read_bytes()))
    if (
        manifest["run_id"] != spec["name"]
        or manifest["status"] != "complete"
        or manifest["error_count"]
        or manifest["scorer_sha256"] != spec["inputs_sha256"]["code/qa/validation/therapy_bench/paired_eval.py"]
        or manifest["cases_sha256"] != receipt["sha256"]["conditions.jsonl"]
        or manifest["success_count"] != 8 * expected_cases
        or len(receipt["matched_prompt_tokens"]) != expected_cases
    ):
        raise ValueError("run manifest does not match registered experiment")
    _verify_conditions(directory, staging, spec, receipt)


def _collect(directory: Path, *, watch: bool = False) -> None:
    client, bucket = _client()
    spec = json.loads((directory / "submission.json").read_bytes())
    job_id = (directory / "job-id").read_text().strip()
    _wait_for_job_done(spec, job_id, watch=watch)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp) / "results"
        staging.mkdir()
        for name in RESULTS:
            client.download_file(bucket, spec["outputs"][name], str(staging / name))
        _validate_staged_outputs(directory, staging, spec)
        dest = directory / "results"
        if dest.exists():
            if any((dest / k).read_bytes() != (staging / k).read_bytes() for k in RESULTS):
                raise ValueError("existing local result differs")
        else:
            staging.rename(dest)


def _verify_conditions(directory: Path, staging: Path, spec: dict, receipt: dict) -> None:
    source = (directory / "study.json").read_bytes()
    review = (directory / "action-labels.json").read_bytes()
    if (
        hashlib.sha256(source).hexdigest() != spec["study_sha256"]
        or hashlib.sha256(review).hexdigest() != spec["review_sha256"]
    ):
        raise ValueError("local study or review changed after submission")
    refs = validate_labels(source, json.loads(review))
    cases = json.loads(source)
    predictions = json.loads((staging / "predictions.json").read_bytes())
    expected = list(expand(cases, predictions, refs))
    actual = [json.loads(line) for line in (staging / "conditions.jsonl").read_bytes().splitlines()]
    if actual != expected or json.loads((staging / "predictor-report.json").read_bytes()) != predictor_report(
        cases, predictions, refs
    ):
        raise ValueError("returned conditions or predictor score differ from the registered comparison")
    for line in (staging / "results.jsonl").read_bytes().splitlines():
        result = json.loads(line)
        cid, cond = result["case_id"].rsplit(".", 1)
        if cond != "current" and result["usage"]["prompt_tokens"] != receipt["matched_prompt_tokens"][cid]:
            raise ValueError("actual model input length disagrees with the matched-token receipt")


def execute(directory: Path, revision: str, returned: Path | None) -> None:
    if returned is not None:
        import_return(directory, returned)
    source = (directory / "study.json").read_bytes()
    review = (directory / "action-labels.json").read_bytes()
    validate_labels(source, json.loads(review))
    submitted = directory / "submission.json"
    if not submitted.exists():
        _launch(directory, revision)
    spec = json.loads(submitted.read_bytes())
    if (
        spec["code_revision"] != revision
        or spec["review_sha256"] != hashlib.sha256(review).hexdigest()
        or spec["study_sha256"] != hashlib.sha256(source).hexdigest()
    ):
        raise ValueError("return, cases or implementation differ from the submitted run")
    if not (directory / "job-id").is_file():
        _recover_id(directory, spec)
    _collect(directory, watch=True)
    if not (directory / "review").exists():
        blind(directory)
    print("Verified results and blinded response-review sheets are ready.")


def await_return(directory: Path, revision: str) -> None:
    inbox = directory / "verified-inbox"
    inbox.mkdir(mode=0o700, exist_ok=True)
    expected = inbox / "v36-review-completed.json"
    last_rejected = None
    if not (directory / "submission.json").exists():
        print(f"Waiting for the independently verified return at {expected}", flush=True)
        while True:
            if expected.is_file():
                digest = hashlib.sha256(expected.read_bytes()).hexdigest()
                if digest != last_rejected:
                    try:
                        import_return(directory, expected)
                    except ValueError, KeyError, TypeError, AttributeError:
                        last_rejected = digest
                        print("Return rejected. Waiting for a corrected completed file.", flush=True)
                    else:
                        break
            time.sleep(10)
    execute(directory, revision, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("await-return", "execute", "launch", "collect", "watch", "smoke"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reviewed-revision", default="")
    parser.add_argument("--return-file", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.operation == "await-return":
        await_return(args.directory, args.reviewed_revision)
    elif args.operation == "execute":
        execute(args.directory, args.reviewed_revision, args.return_file)
    elif args.operation == "launch":
        _launch(args.directory, args.reviewed_revision)
    elif args.operation == "smoke":
        _smoke(_code(args.reviewed_revision))
    else:
        _collect(args.directory, watch=args.operation == "watch")
