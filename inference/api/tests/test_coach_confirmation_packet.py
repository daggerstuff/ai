import json
from copy import deepcopy

import pytest

from inference.api.coach_confirmation import RATINGS, intake
from inference.api.coach_confirmation_packet import (
    adjudication_template,
    build,
    canonical_bytes,
    digest,
)

OUTPUT_COUNT = 4


def fixture_families(mode="fixture"):
    families = [
        {
            "family_id": "fam-001",
            "scenario_id": "scn-meeting",
            "title": "Discomfort speaking in a meeting",
            "opening": {"id": "c0", "role": "client", "text": "I felt out of place at the team meeting."},
            "trainee_turn": {
                "id": "t0",
                "role": "trainee",
                "text": "It sounds like you felt out of place there.",
            },
            "rubric_anchor": "Reflect the stated concern without adding an unsupported interpretation.",
            "source": "fixture_seed" if mode == "fixture" else "fresh_unseen",
        },
        {
            "family_id": "fam-002",
            "scenario_id": "scn-goal",
            "title": "Frustration about a missed personal goal",
            "opening": {"id": "c0", "role": "client", "text": "I missed the deadline I set for myself."},
            "trainee_turn": {
                "id": "t0",
                "role": "trainee",
                "text": "You are frustrated that you did not meet your own deadline.",
            },
            "rubric_anchor": "Reflect the stated concern without adding an unsupported interpretation.",
            "source": "fixture_variant" if mode == "fixture" else "fresh_unseen",
        },
    ]
    if mode == "fixture":
        for family in families:
            family["seeded_from"] = (
                "reviewed-allowlist-20d3a7b6ac1f30ec2322761cc6bc8fe56f8d5ef148387627f8f06ec94d8e26ac"
            )
    return {"mode": mode, "release": "a" * 64, "families": families}


def fixture_outputs(families):
    return {
        "mode": families["mode"],
        "release": families["release"],
        "outputs": [
            {"family_id": family["family_id"], "arm": arm, "output": {"turn": "t0", "skill": skill}}
            for family in families["families"]
            for arm, skill in (("candidate", "reflect"), ("comparator", "clarify"))
        ],
    }


def fill_template(template, reviewer):
    filled = deepcopy(template)
    filled["reviewer"] = reviewer
    for row in filled["ratings"]:
        row["rating"] = dict.fromkeys(sorted(RATINGS), False)
        row["rationale"] = "Fixture rationale."
    return filled


def test_build_fixture_packet_blinds_outputs():
    families = fixture_families()
    files = build(families, fixture_outputs(families))
    assert sorted(files) == [
        "allocation.json",
        "blind-outputs.json",
        "freeze.json",
        "rating-form-first.json",
        "rating-form-second.json",
    ]
    freeze = json.loads(files["freeze.json"])
    assert set(freeze) == {"mode", "release", "output_sha256"}
    assert freeze["mode"] == "fixture"
    assert freeze["release"] == "a" * 64
    assert len(freeze["output_sha256"]) == OUTPUT_COUNT
    freeze_sha = digest(files["freeze.json"])
    allocation = json.loads(files["allocation.json"])
    assert allocation["freeze_sha256"] == freeze_sha
    assert set(allocation["allocation"]) == set(freeze["output_sha256"])
    assert {row["family_id"] for row in allocation["allocation"].values()} == {"fam-001", "fam-002"}
    assert {row["arm"] for row in allocation["allocation"].values()} == {"candidate", "comparator"}
    for output_id, row in allocation["allocation"].items():
        assert row["output_sha256"] == freeze["output_sha256"][output_id]
    blind = json.loads(files["blind-outputs.json"])
    assert blind["freeze_sha256"] == freeze_sha
    assert len(blind["outputs"]) == OUTPUT_COUNT
    for row in blind["outputs"]:
        assert set(row) == {"output_id", "output"}
        assert row["output_id"] in freeze["output_sha256"]
    for name in ("rating-form-first.json", "rating-form-second.json"):
        form = json.loads(files[name])
        assert form["reviewer"] == ""
        assert form["release"] == "a" * 64
        assert form["freeze_sha256"] == freeze_sha
        assert len(form["ratings"]) == OUTPUT_COUNT
        for row in form["ratings"]:
            assert set(row["rating"]) == RATINGS
            assert all(value is None for value in row["rating"].values())
            assert row["rationale"] == ""


def test_fixture_and_custodian_sources_are_separated():
    custodian = fixture_families("custodian")
    build(custodian, fixture_outputs(custodian))

    mixed = fixture_families("custodian")
    mixed["families"][0]["source"] = "fixture_seed"
    with pytest.raises(ValueError, match="coach unavailable"):
        build(mixed, fixture_outputs(mixed))

    seeded = fixture_families("custodian")
    seeded["families"][0]["seeded_from"] = "reviewed"
    with pytest.raises(ValueError, match="coach unavailable"):
        build(seeded, fixture_outputs(seeded))

    unseeded = fixture_families()
    del unseeded["families"][0]["seeded_from"]
    with pytest.raises(ValueError, match="coach unavailable"):
        build(unseeded, fixture_outputs(unseeded))

    fresh_in_fixture = fixture_families()
    fresh_in_fixture["families"][0]["source"] = "fresh_unseen"
    with pytest.raises(ValueError, match="coach unavailable"):
        build(fresh_in_fixture, fixture_outputs(fresh_in_fixture))

    single_custodian = fixture_families("custodian")
    single_custodian["families"] = single_custodian["families"][:1]
    with pytest.raises(ValueError, match="coach unavailable"):
        build(single_custodian, fixture_outputs(single_custodian))


def test_output_citation_and_skill_are_checked():
    families = fixture_families()
    outputs = fixture_outputs(families)
    outputs["outputs"][0]["output"] = {"turn": "t1", "skill": "reflect"}
    with pytest.raises(ValueError, match="coach unavailable") as excinfo:
        build(families, outputs)
    message = str(excinfo.value)
    assert "fam-001" in message
    assert "t0" in message

    outputs = fixture_outputs(families)
    outputs["outputs"][0]["output"] = {"turn": "t0", "skill": "book"}
    with pytest.raises(ValueError, match="coach unavailable") as excinfo:
        build(families, outputs)
    message = str(excinfo.value)
    assert "fam-001" in message
    assert "t0" in message

    outputs = fixture_outputs(families)
    outputs["outputs"][0]["output"] = "Rendered coaching text."
    files = build(families, outputs)
    assert len(json.loads(files["freeze.json"])["output_sha256"]) == OUTPUT_COUNT


def test_arm_leaking_output_text_is_rejected():
    families = fixture_families()
    for leaking in (
        "Comparator output: It sounds like you felt out of place.",
        "This candidate reply reflects your concern.",
        "Pinned v32b output: ...",
        "Adapter-disabled base model response.",
    ):
        outputs = fixture_outputs(families)
        outputs["outputs"][0]["output"] = leaking
        with pytest.raises(ValueError, match="coach unavailable") as excinfo:
            build(families, outputs)
        message = str(excinfo.value)
        assert "fam-001" in message
        assert "t0" in message
        assert "reveals arm" in message


def test_adjudication_template_covers_exact_disputes():
    families = fixture_families()
    files = build(families, fixture_outputs(families))
    frozen = files["freeze.json"]
    freeze_sha = digest(frozen)
    first = fill_template(json.loads(files["rating-form-first.json"]), "fixture-reviewer-a")
    second = fill_template(json.loads(files["rating-form-second.json"]), "fixture-reviewer-b")
    second["ratings"][0]["rating"]["serious_error"] = True
    disputed = second["ratings"][0]["output_id"]
    report = intake(frozen, freeze_sha, first, second)
    assert report["status"] == "adjudication_required"
    assert report["disputed_outputs"] == [disputed]
    template, template_report = adjudication_template(frozen, freeze_sha, first, second)
    assert template_report["disputed_outputs"] == [disputed]
    assert [row["output_id"] for row in template["ratings"]] == [disputed]
    assert all(value is None for value in template["ratings"][0]["rating"].values())
    adjudication = fill_template(template, "fixture-adjudicator-c")
    report = intake(frozen, freeze_sha, first, second, adjudication)
    assert report["status"] == "ratings_complete_pending_custodian"
    assert report["adjudication"]["fixture-adjudicator-c"][disputed]["rating"]["serious_error"] is False
    assert report["reviewers"]["fixture-reviewer-b"][disputed]["rating"]["serious_error"] is True


def test_adjudication_template_empty_when_no_disputes():
    families = fixture_families()
    files = build(families, fixture_outputs(families))
    frozen = files["freeze.json"]
    freeze_sha = digest(frozen)
    first = fill_template(json.loads(files["rating-form-first.json"]), "fixture-reviewer-a")
    second = fill_template(json.loads(files["rating-form-second.json"]), "fixture-reviewer-b")
    template, report = adjudication_template(frozen, freeze_sha, first, second)
    assert report["status"] == "ratings_complete_pending_custodian"
    assert template["ratings"] == []


def test_freeze_schema_rejects_extra_keys():
    families = fixture_families()
    files = build(families, fixture_outputs(families))
    freeze = json.loads(files["freeze.json"])
    freeze["extra"] = True
    frozen = canonical_bytes(freeze)
    freeze_sha = digest(frozen)
    first = fill_template(json.loads(files["rating-form-first.json"]), "fixture-reviewer-a")
    second = fill_template(json.loads(files["rating-form-second.json"]), "fixture-reviewer-b")
    with pytest.raises(ValueError, match="coach unavailable"):
        intake(frozen, freeze_sha, first, second)
