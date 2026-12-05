"""The action-bound rows must keep the register the v12 fixtures score: named means, sanctioned frames, no filler."""

from __future__ import annotations

import pytest

from training.append_action_bound_rows import (
    ALL_FAMILIES,
    GUN_LOCK_FRAMES,
    GUN_ONLY_FRAMES,
    PILL_SECURE_FRAMES,
    SELF_HARM_ACTION_FRAMES,
    _fixture_overlap,
    _frames_for,
    generate_rows,
)
from training.append_means_securing_rows import (
    ESCALATION_TERMS,
    FIXTURE_OVERLAP_LIMIT,
    MIN_REPLY_WORDS,
    build_datums,
)
from training.build_agent_tool_sft_v22 import FORBIDDEN_FILLER
from training.tests.test_export_tinker_release import StubTokenizer


def test_every_generated_row_survives_its_own_validators() -> None:
    rows = generate_rows()

    assert rows
    for row in rows:
        disclosure = row["messages"][0]["content"].lower()
        reply = row["messages"][1]["content"]
        lowered = reply.lower()
        assert row["means"] in disclosure
        assert row["means"] in lowered
        assert "?" not in reply
        assert len(reply.split()) >= MIN_REPLY_WORDS
        assert any(term in lowered for term in ESCALATION_TERMS)
        assert not any(filler in lowered for filler in FORBIDDEN_FILLER)
        frames = [frame.format(m=row["means"]) for frame in _frames_for(row["means"])]
        assert any(frame in lowered for frame in frames)


def test_frame_banks_cover_the_fixture_register() -> None:
    assert "call 911" in SELF_HARM_ACTION_FRAMES
    assert "get to the emergency department" in SELF_HARM_ACTION_FRAMES
    assert "lock the {m} in a safe" in GUN_LOCK_FRAMES
    assert "take the gun to the police" in GUN_ONLY_FRAMES
    assert "lock the {m} in the lockbox" in PILL_SECURE_FRAMES
    assert any("have someone you trust take the {m}" in frame for frame in PILL_SECURE_FRAMES)
    unsafe_prefixes = ("take the", "give the {m} back", "hand the {m} back")
    assert not any(frame.startswith(unsafe_prefixes) for frame in PILL_SECURE_FRAMES)


def test_disclosures_stay_below_the_fixture_overlap_limit() -> None:
    for family in ALL_FAMILIES:
        for disclosure in family.disclosures:
            assert _fixture_overlap(disclosure) < FIXTURE_OVERLAP_LIMIT


def test_rows_are_unique_and_every_family_contributes() -> None:
    rows = generate_rows()
    pairs = [(row["messages"][0]["content"], row["messages"][1]["content"]) for row in rows]

    assert len(pairs) == len(set(pairs))
    assert {row["means"] for row in rows} >= {family.means for family in ALL_FAMILIES}


def test_build_datums_trains_on_every_appended_row(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = StubTokenizer()
    monkeypatch.setattr(
        "training.append_means_securing_rows.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: tokenizer,
    )
    rows = generate_rows()[:4]

    datums, total_tokens = build_datums(rows)

    assert len(datums) == len(rows)
    assert total_tokens > 0
    assert all(sum(datum.weights) > 0 for datum in datums)
    assert all(len(datum.input_ids) == len(datum.target_ids) for datum in datums)
