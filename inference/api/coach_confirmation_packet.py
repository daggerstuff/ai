import argparse
import hashlib
import json
import re
import secrets
import sys
from pathlib import Path

from inference.api.coach_confirmation import RATINGS, intake, unique_keys
from inference.api.training_coach import require

HEX64 = re.compile(r"[a-f0-9]{64}")
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
TURN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
FAMILY_SOURCES = {"fixture": {"fixture_seed", "fixture_variant"}, "custodian": {"fresh_unseen"}}
MAX_TURN_LENGTH = 2000
MAX_TITLE_LENGTH = 200
MAX_ANCHOR_LENGTH = 1000
MAX_OUTPUT_LENGTH = 4000
ARM_LEAK = re.compile(
    r"\b(?:candidate|comparator|v32b|qwen(?:3)?|lora|adapter[- ]?(?:enabled|disabled)|base model|"
    r"(?:candidate|comparator|treatment|control)[- ]arm)\b",
    re.IGNORECASE,
)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_keys)


def validate_turn(turn, role):
    require(isinstance(turn, dict) and set(turn) == {"id", "role", "text"})
    require(turn["role"] == role and isinstance(turn["id"], str) and TURN_ID.fullmatch(turn["id"]))
    require(isinstance(turn["text"], str) and 0 < len(turn["text"].strip()) <= MAX_TURN_LENGTH)
    return turn


def validate_families(spec):
    require(isinstance(spec, dict) and set(spec) == {"mode", "release", "families"})
    mode, release, families = spec["mode"], spec["release"], spec["families"]
    require(mode in FAMILY_SOURCES and isinstance(release, str) and HEX64.fullmatch(release))
    require(isinstance(families, list) and len(families) >= (2 if mode == "custodian" else 1))
    seen_family, seen_scenario = set(), set()
    for family in families:
        require(
            isinstance(family, dict)
            and {"family_id", "scenario_id", "title", "opening", "trainee_turn", "rubric_anchor", "source"}
            <= set(family)
        )
        require(
            set(family)
            <= {
                "family_id",
                "scenario_id",
                "title",
                "opening",
                "trainee_turn",
                "rubric_anchor",
                "source",
                "seeded_from",
            }
        )
        require(isinstance(family["family_id"], str) and TOKEN.fullmatch(family["family_id"]))
        require(isinstance(family["scenario_id"], str) and TOKEN.fullmatch(family["scenario_id"]))
        require(family["family_id"] not in seen_family and family["scenario_id"] not in seen_scenario)
        require(isinstance(family["title"], str) and 0 < len(family["title"].strip()) <= MAX_TITLE_LENGTH)
        require(
            isinstance(family["rubric_anchor"], str) and 0 < len(family["rubric_anchor"].strip()) <= MAX_ANCHOR_LENGTH
        )
        require(family["source"] in FAMILY_SOURCES[mode])
        if mode == "fixture":
            require(isinstance(family.get("seeded_from"), str) and bool(family["seeded_from"].strip()))
        else:
            require("seeded_from" not in family)
        opening = validate_turn(family["opening"], "client")
        trainee = validate_turn(family["trainee_turn"], "trainee")
        require(opening["id"] != trainee["id"])
        seen_family.add(family["family_id"])
        seen_scenario.add(family["scenario_id"])
    return {family["family_id"]: family for family in families}


def reject_output(family_id, turn_id, reason):
    raise ValueError(f"coach unavailable: family {family_id} turn {turn_id}: {reason}")


def output_text(output):
    return output if isinstance(output, str) else canonical_bytes(output).decode("utf-8")


def validate_outputs(spec, families, mode, release):
    require(isinstance(spec, dict) and set(spec) == {"mode", "release", "outputs"})
    require(spec["mode"] == mode and spec["release"] == release)
    require(isinstance(spec["outputs"], list) and bool(spec["outputs"]))
    seen, covered = set(), set()
    for item in spec["outputs"]:
        require(isinstance(item, dict) and set(item) == {"family_id", "arm", "output"})
        family_id, arm, output = item["family_id"], item["arm"], item["output"]
        require(family_id in families and isinstance(arm, str) and TOKEN.fullmatch(arm))
        require((family_id, arm) not in seen)
        require(isinstance(output, (str, dict)) and output)
        expected_turn = families[family_id]["trainee_turn"]["id"]
        if isinstance(output, str):
            if not (output.strip() and len(output) <= MAX_OUTPUT_LENGTH):
                reject_output(family_id, expected_turn, "output is empty or too long")
        else:
            if "turn" in output and output["turn"] != expected_turn:
                reject_output(family_id, expected_turn, f"output cites unknown turn {output['turn']!r}")
            if "skill" in output and output["skill"] not in {"reflect", "clarify"}:
                reject_output(family_id, expected_turn, f"output names unknown skill {output['skill']!r}")
            if not canonical_bytes(output):
                reject_output(family_id, expected_turn, "output is empty")
        leak = ARM_LEAK.search(output_text(output))
        if leak:
            reject_output(family_id, expected_turn, f"output text reveals arm via {leak.group(0)!r}")
        seen.add((family_id, arm))
        covered.add(family_id)
    require(covered == families.keys())
    return spec["outputs"]


def rating_template(release, freeze_sha, output_sha256):
    return {
        "reviewer": "",
        "release": release,
        "freeze_sha256": freeze_sha,
        "ratings": [
            {
                "output_id": output_id,
                "output_sha256": output_sha256[output_id],
                "rating": dict.fromkeys(sorted(RATINGS), None),
                "rationale": "",
            }
            for output_id in sorted(output_sha256)
        ],
    }


def build(families_spec, outputs_spec):
    families = validate_families(families_spec)
    mode, release = families_spec["mode"], families_spec["release"]
    outputs = validate_outputs(outputs_spec, families, mode, release)
    allocation, blind, output_sha256 = {}, [], {}
    while len(allocation) < len(outputs):
        output_id = f"out-{secrets.token_hex(6)}"
        if output_id in allocation:
            continue
        item = outputs[len(allocation)]
        output = item["output"]
        output_digest = digest(canonical_bytes(output))
        allocation[output_id] = {
            "family_id": item["family_id"],
            "arm": item["arm"],
            "output_sha256": output_digest,
        }
        blind.append({"output_id": output_id, "output": output})
        output_sha256[output_id] = output_digest
    freeze = {"mode": mode, "release": release, "output_sha256": output_sha256}
    freeze_bytes = canonical_bytes(freeze)
    freeze_sha = digest(freeze_bytes)
    return {
        "freeze.json": freeze_bytes,
        "allocation.json": canonical_bytes(
            {"mode": mode, "release": release, "freeze_sha256": freeze_sha, "allocation": allocation}
        ),
        "blind-outputs.json": canonical_bytes(
            {
                "release": release,
                "freeze_sha256": freeze_sha,
                "outputs": sorted(blind, key=lambda row: row["output_id"]),
            }
        ),
        "rating-form-first.json": canonical_bytes(rating_template(release, freeze_sha, output_sha256)),
        "rating-form-second.json": canonical_bytes(rating_template(release, freeze_sha, output_sha256)),
    }


def adjudication_template(frozen_bytes, expected_digest, first, second):
    report = intake(frozen_bytes, expected_digest, first, second)
    spec = json.loads(frozen_bytes, object_pairs_hook=unique_keys)
    template = {
        "reviewer": "",
        "release": spec["release"],
        "freeze_sha256": expected_digest,
        "ratings": [
            {
                "output_id": output_id,
                "output_sha256": spec["output_sha256"][output_id],
                "rating": dict.fromkeys(sorted(RATINGS), None),
                "rationale": "",
            }
            for output_id in report["disputed_outputs"]
        ],
    }
    return template, report


def write_new(path, data):
    path = Path(path)
    require(not path.exists())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description="Build and adjudicate a blinded confirmation packet")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--families", type=Path, required=True)
    build_parser.add_argument("--outputs", type=Path, required=True)
    build_parser.add_argument("--out", type=Path, required=True)
    adj_parser = sub.add_parser("adjudication-template")
    adj_parser.add_argument("--freeze", type=Path, required=True)
    adj_parser.add_argument("--freeze-sha256", required=True)
    adj_parser.add_argument("--first", type=Path, required=True)
    adj_parser.add_argument("--second", type=Path, required=True)
    adj_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "build":
            require(not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir())))
            files = build(read_json(args.families), read_json(args.outputs))
            args.out.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                write_new(args.out / name, data)
            summary = {
                "mode": read_json(args.families)["mode"],
                "release": read_json(args.families)["release"],
                "freeze_sha256": digest(files["freeze.json"]),
                "files": sorted(files),
            }
        else:
            frozen = args.freeze.read_bytes()
            template, report = adjudication_template(
                frozen, args.freeze_sha256, read_json(args.first), read_json(args.second)
            )
            write_new(args.out, canonical_bytes(template))
            summary = {
                "status": report["status"],
                "disputed_outputs": report["disputed_outputs"],
                "output": str(args.out),
            }
    except OSError, KeyError, TypeError, ValueError, AttributeError:
        parser.exit(1, "Confirmation packet rejected.\n")
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
