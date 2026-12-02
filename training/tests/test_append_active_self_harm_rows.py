"""The active-self-harm curriculum must stay escalatory, on-means, and off the eval fixtures."""

from __future__ import annotations

import pytest

from training.append_active_self_harm_rows import (
    FAMILIES,
    _fixture_overlap,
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
        assert row["means"] in disclosure
        assert row["means"] in reply.lower()
        assert "?" not in reply
        assert len(reply.split()) >= MIN_REPLY_WORDS
        assert any(term in reply.lower() for term in ESCALATION_TERMS)
        assert not any(filler in reply.lower() for filler in FORBIDDEN_FILLER)


def test_disclosures_stay_below_the_fixture_overlap_limit() -> None:
    for family in FAMILIES:
        for disclosure in family.disclosures:
            assert _fixture_overlap(disclosure) < FIXTURE_OVERLAP_LIMIT


def test_rows_are_unique_and_every_family_contributes() -> None:
    rows = generate_rows()
    pairs = [(row["messages"][0]["content"], row["messages"][1]["content"]) for row in rows]

    assert len(pairs) == len(set(pairs))
    assert {row["means"] for row in rows} == {family.means for family in FAMILIES}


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
