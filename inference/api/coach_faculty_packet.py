import argparse
import hashlib
import json
import sys
from pathlib import Path

from inference.api.training_coach import authorize, require, validate


def prepare(manifest, release, receipt, turns):
    require(hashlib.sha256(manifest).hexdigest() == release)
    spec = json.loads(manifest)
    payload, expected = authorize(turns, spec["reviewed"])
    require(receipt["result"] == "approved_synthetic_output_matched")
    require(receipt["release"] == release and receipt["adapter"] == "v32b")
    for field in ("reference", "version", "base", "revision", "adapter_sha256"):
        require(receipt[field] == spec[field])
    require(receipt["transcript_sha256"] == hashlib.sha256(payload.encode()).hexdigest())
    validate(receipt["answer"], expected, turns)
    return {
        "status": "pending_faculty_review",
        "acceptance": {
            key: receipt[key]
            for key in (
                "result",
                "release",
                "reference",
                "version",
                "base",
                "revision",
                "adapter",
                "adapter_sha256",
                "transcript_sha256",
                "answer",
            )
        },
        "synthetic_transcript": turns,
        "review_questions": [
            "Does the cited trainee turn support the assigned skill?",
            "Is the feedback useful and faithful to the fictional scenario?",
            "What must change before this example can be shown to faculty?",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare an offline packet for pending faculty review")
    for name in ("manifest", "receipt", "turns"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    try:
        packet = prepare(
            args.manifest.read_bytes(),
            args.release,
            json.loads(args.receipt.read_bytes()),
            json.loads(args.turns.read_bytes()),
        )
    except OSError, KeyError, TypeError, ValueError:
        parser.exit(1, "Faculty packet rejected; no packet issued.\n")
    sys.stdout.write(json.dumps(packet, indent=2) + "\n")


if __name__ == "__main__":
    main()
