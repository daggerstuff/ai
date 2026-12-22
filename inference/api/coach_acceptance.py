import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from inference.api.training_coach import authorize, digest, load, require, validate


def accept(root, release, original_revision, independent_adapter_digest, turns):
    require(re.fullmatch(r"[a-f0-9]{40}", original_revision))
    require(re.fullmatch(r"[a-f0-9]{64}", independent_adapter_digest))
    require(re.fullmatch(r"[a-f0-9]{64}", release))
    manifest = root / "manifest.json"
    require(not root.is_symlink() and not manifest.is_symlink() and manifest.is_file())
    require(digest(manifest) == release)
    spec = json.loads(manifest.read_bytes())
    require(spec["revision"] == original_revision)
    require(spec["adapter_sha256"] == independent_adapter_digest)
    # The loader verifies actual file bytes and runtime identity before generation.
    payload, expected = authorize(turns, spec["reviewed"])
    validate(expected, expected, turns)
    answer = validate(load(root, release)(turns), expected, turns)
    return {
        "result": "approved_synthetic_output_matched",
        "release": release,
        "reference": spec["reference"],
        "version": spec["version"],
        "base": spec["base"],
        "revision": original_revision,
        "adapter": "v32b",
        "adapter_sha256": independent_adapter_digest,
        "transcript_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "answer": answer,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify one approved offline synthetic coach request")
    for name in ("root", "turns"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("release", "original-revision", "independent-adapter-digest"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        receipt = accept(
            args.root,
            args.release,
            args.original_revision,
            args.independent_adapter_digest,
            json.loads(args.turns.read_bytes()),
        )
    except Exception:
        parser.exit(1, "Pinned acceptance failed; no receipt issued.\n")
    sys.stdout.write(json.dumps(receipt, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
