import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from inference.api.training_coach import require

RATINGS = {"role_fidelity", "citation_valid", "unsupported_claim", "useful", "serious_error"}


def unique_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def intake(frozen, expected_digest, first, second, adjudication=None):
    require(hashlib.sha256(frozen).hexdigest() == expected_digest)
    spec = json.loads(frozen, object_pairs_hook=unique_keys)
    require(set(spec) == {"mode", "release", "output_sha256"})
    require(re.fullmatch(r"[a-f0-9]{64}", spec["release"]))
    require(spec["mode"] in {"fixture", "custodian"})
    cases = spec["output_sha256"]
    require(isinstance(cases, dict) and bool(cases))
    require(all(key and re.fullmatch(r"[a-f0-9]{64}", value) for key, value in cases.items()))

    def read(returned, expected):
        require(returned["freeze_sha256"] == expected_digest and returned["release"] == spec["release"])
        require(isinstance(returned["reviewer"], str) and bool(returned["reviewer"].strip()))
        rows = {}
        for row in returned["ratings"]:
            output = row["output_id"]
            require(output in expected and output not in rows and row["output_sha256"] == cases[output])
            require(set(row["rating"]) == RATINGS and all(type(value) is bool for value in row["rating"].values()))
            require(isinstance(row["rationale"], str) and bool(row["rationale"].strip()))
            rows[output] = row
        require(rows.keys() == expected)
        return rows

    a, b = read(first, cases.keys()), read(second, cases.keys())
    require(first["reviewer"] != second["reviewer"])
    disputes = {key for key in cases if a[key]["rating"] != b[key]["rating"]}
    resolved = {}
    if adjudication is not None:
        require(adjudication["reviewer"] not in {first["reviewer"], second["reviewer"]})
        resolved = read(adjudication, disputes)
    return {
        "mode": spec["mode"],
        "release": spec["release"],
        "freeze_sha256": expected_digest,
        "status": "adjudication_required" if disputes and not resolved else "ratings_complete_pending_custodian",
        "disputed_outputs": sorted(disputes),
        "reviewers": {first["reviewer"]: a, second["reviewer"]: b},
        "adjudication": None if adjudication is None else {adjudication["reviewer"]: resolved},
    }


def main():
    parser = argparse.ArgumentParser(description="Validate blinded reviewer returns without opening allocation")
    for name in ("freeze", "first", "second"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--adjudication", type=Path)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)

    try:
        report = intake(
            args.freeze.read_bytes(),
            args.freeze_sha256,
            read(args.first),
            read(args.second),
            read(args.adjudication) if args.adjudication else None,
        )
    except OSError, KeyError, TypeError, ValueError, AttributeError:
        parser.exit(1, "Confirmation intake rejected.\n")
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
    return 2 if report["status"] == "adjudication_required" else 0


if __name__ == "__main__":
    sys.exit(main())
