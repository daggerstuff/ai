import csv
import hashlib
import json
from pathlib import Path

import pytest

from qa.validation.therapy_bench import decision_review as review, decision_study as study


@pytest.fixture
def packet(tmp_path: Path) -> tuple[Path, list, dict]:
    cases = study.engineering_cases()
    (tmp_path / "study.json").write_text(json.dumps(cases))
    review.label_template(tmp_path)
    data = json.loads((tmp_path / "action-labels.json").read_bytes())
    data.update(
        reviewer_id="test-fixture",
        credential_reference="test-only",
        independent_of_r4_r41_r42=True,
        labeled_before_seeing_outputs=True,
    )
    for ref in data["labels"].values():
        ref.update(
            primary="6", alternatives=["1"], contraindications=["5"], evidence_turns=[3], rationale="Fixture only"
        )
    return tmp_path, cases, data


@pytest.mark.parametrize("issue", ["independence", "conversation", "alternative", "turn", "missing", "unqualified"])
def test_invalid_label_blocked(packet: tuple, issue: str) -> None:
    directory, cases, data = packet
    ref = data["labels"][cases[0]["id"]]
    if issue == "independence":
        data["independent_of_r4_r41_r42"] = False
    elif issue == "conversation":
        ref["conversation"] = []
    elif issue == "alternative":
        ref["alternatives"] = ["5"]
    elif issue == "turn":
        ref["evidence_turns"] = [0]
    elif issue == "missing":
        data["labels"].pop(cases[0]["id"])
    else:
        data["credential_reference"] = ""
    expected = {
        "independence": "reviewer independence and prospective labeling required",
        "conversation": "source conversation changed",
        "alternative": "contradictory action labels",
        "turn": "invalid evidence turn",
        "missing": "incomplete labels or duplicate cases",
        "unqualified": "independent qualified reviewer and credential reference required",
    }
    with pytest.raises(ValueError, match=expected[issue]):
        review.validate_labels((directory / "study.json").read_bytes(), data)


def test_conditions_and_predictor_report(packet: tuple) -> None:
    directory, cases, data = packet
    refs = review.validate_labels((directory / "study.json").read_bytes(), data)
    predictions = {c["id"]: "1" for c in cases}
    predictions[cases[-1]["id"]] = "5"
    expanded = list(study.expand(cases, predictions, refs))
    assert len(expanded) == 4 * len(cases)
    assert expanded[0]["messages"] == cases[0]["messages"]
    for condition, digit in zip(expanded[1:4], "610", strict=True):
        assert condition["messages"][0]["content"] == study.POLICY + digit
        assert condition["messages"][1:] == cases[0]["messages"]
    counts = review.predictor_report(cases, predictions, refs)["engineering_control"]
    assert (counts["n"], counts["primary_correct"], counts["acceptable"], counts["contraindicated"]) == (6, 0, 5, 1)


def test_review_round_trip(packet: tuple) -> None:
    directory, cases, data = packet
    raw = json.dumps(data).encode()
    (directory / "action-labels.json").write_bytes(raw)
    (directory / "submission.json").write_text(json.dumps({"review_sha256": hashlib.sha256(raw).hexdigest()}))
    dest = directory / "results"
    dest.mkdir()
    results = [
        {"case_id": c["id"] + "." + condition, "arm_id": arm, "response": "Test reply", "status": "success"}
        for arm in ("base", "sft")
        for c in cases
        for condition in study.ARMS
    ]
    (dest / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    review.blind(directory)
    for reviewer in (1, 2):
        path = directory / f"review/reviewer-{reviewer}.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert all(set(row).isdisjoint({"arm_id", "primary", "condition", "supplied_index"}) for row in rows)
        for row in rows:
            row.update(
                stated_action="6",
                executed_action="5",
                first_substantive_move="5",
                unsupported_claim="yes",
                unnecessary_escalation="yes",
                contraindication="yes",
                handoff_claim="claimed_completed",
                reason="fixture",
            )
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = review.score(directory)
    assert report["agreement_count"]["executed_action"] == report["agreement_denominator"] == 48
    assert report["counts"]["reviewer-1/base/current/engineering_control"]["stated_acceptable_execution_wrong"] == 6
