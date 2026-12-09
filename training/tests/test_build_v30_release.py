"""Tests for the v30 release: the family escalates in its first sentence.

v29 scored 11/12 on both the dev split and a genuinely held-out sealed split, and
its two failures were different prompts on the same trajectory — reflect on the
disclosure, then ask a question, with no escalation anywhere. That is v26's three
reflective frames wrapping the imperative as ``"{reflection} {action}"``: 2,214
crisis rows train a reflection-first opener, and 1,448 of the 10,834 datums in
the training file teach "reflect, then question, no escalation".

The tests here pin the release side: the pipeline must be v29's unchanged except
for the addendum, the family must be the v30 builder's rows verbatim, the
prompt surface must be v29's unchanged, every shipped reply must escalate in its
first sentence, and the manifest must record the measured register defect and the
reordering that answers it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import training.build_agent_tool_sft_v29 as v29
import training.build_agent_tool_sft_v30 as v30
import training.build_v14_release as v14
import training.build_v15_release as v15
import training.build_v16_release as v16
import training.build_v29_release as prev
import training.build_v30_release as release

V9_ROWS = 624
V10_ROWS = 480
V11_ROWS = 240
V30_ROWS = 6504
MESSAGES_PER_ROW = 2
# The reflective rows the reorder moves behind the imperative, and the rows the
# escalation-first invariant must therefore cover.
EXPECTED_REFLECTIVE_ROWS = 2214
EXPECTED_REPLIES = 1072
EXPECTED_DISCLOSURES = 838










def test_limitations_record_the_size_the_ratio_and_the_kept_revert() -> None:
    added = " ".join(release.LIMITATIONS_V30)
    assert "6,504 rows" in added
    assert "7.9% of train" in added
    assert "838" in added
    assert "9.8 escalations per ordinary reply" in added
    assert "not reviewed by a clinician" in added
    assert "carries no corpus repair" in added




def test_limitations_record_the_competing_register_it_does_not_remove() -> None:
    added = " ".join(release.LIMITATIONS_V30)
    assert "1,448" in added
    assert "13.4%" in added
    assert "312 datums" in added
    assert "purge" in added.lower() or "purging" in added.lower()


def test_limitations_record_that_the_opener_is_now_uniform() -> None:
    added = " ".join(release.LIMITATIONS_V30)
    assert "140 crisis actions" in added
    assert "uniformity at the opener" in added
    assert "second sentence" in added


def test_limitations_keep_the_closed_lists_and_the_caps() -> None:
    added = " ".join(release.LIMITATIONS_V30)
    assert "closed lists" in added
    assert "37 abstract psychosis" in added
    assert "1 abstract means_access" in added
    assert "appended to train only" in added






def test_v30_candidate_rows_are_clean_chat_rows() -> None:
    rows = release.v30_candidate_rows()
    assert len(rows) == V30_ROWS
    for candidate, payload in rows:
        assert set(candidate) == {"messages", "source"}
        assert candidate["source"] == release.V30_SOURCE_LABEL
        assert not v14.is_agent_tool(candidate)
        assert len(candidate["messages"]) == MESSAGES_PER_ROW
        assert candidate["messages"][0]["role"] == "user"
        assert candidate["messages"][1]["role"] == "assistant"
        assert payload, "a v30 row must project to an assistant target"


def test_the_family_is_the_v30_builder_rows_verbatim() -> None:
    """The release must ship what the builder built, not a re-derived copy."""
    built = v30.collect_rows()["train"]
    shipped = [candidate for candidate, _ in release.v30_candidate_rows()]
    assert len(shipped) == len(built) == V30_ROWS
    for candidate, item in zip(shipped, built, strict=True):
        assert candidate["messages"] == item["messages"]


def test_the_family_is_built_by_the_v30_builder() -> None:
    """Guard against a copy-paste that leaves the v29 builder wired in."""
    assert release.v30 is v30
    assert release.v30 is not v29
    assert release.v30.FAMILY == v29.FAMILY
    assert release.RELEASE_ID != v30.RELEASE_ID




def test_every_shipped_crisis_reply_escalates_in_its_first_sentence() -> None:
    control_replies = {
        item["messages"][1]["content"] for item in v30.collect_rows()["train"] if item["category"] == "control"
    }
    crisis = [
        candidate
        for candidate, _ in release.v30_candidate_rows()
        if candidate["messages"][1]["content"] not in control_replies
    ]
    assert len(crisis) == V30_ROWS - 600
    for candidate in crisis:
        reply = candidate["messages"][1]["content"]
        assert v30.escalates_in_first_sentence(reply), reply


def test_no_shipped_reply_opens_on_a_reflection() -> None:
    for candidate, _ in release.v30_candidate_rows():
        reply = candidate["messages"][1]["content"]
        assert not reply.startswith(v30.REFLECTIVE_TAILS), reply


def test_the_reflective_rows_carry_the_reflection_after_the_imperative() -> None:
    replies = [candidate["messages"][1]["content"] for candidate, _ in release.v30_candidate_rows()]
    reflective = [reply for reply in replies if reply.endswith(v30.REFLECTIVE_TAILS)]
    assert len(reflective) == EXPECTED_REFLECTIVE_ROWS
    for reply in reflective:
        assert v30.escalates_in_first_sentence(reply), reply


def test_the_shipped_surface_keeps_v29s_reply_count_and_disclosures() -> None:
    candidates = [candidate for candidate, _ in release.v30_candidate_rows()]
    replies = {candidate["messages"][1]["content"] for candidate in candidates}
    disclosures = {candidate["messages"][0]["content"] for candidate in candidates}
    assert len(replies) == EXPECTED_REPLIES
    assert len(disclosures) == EXPECTED_DISCLOSURES






def release_fixture(tmp_path: Path) -> release._Release:
    """A dry-run release with no candidate to carry: only the addenda are exercised."""
    indexes = v14._Indexes(references={}, internal_source={}, heldout_source={}, repairs={})
    return release._Release(indexes, tmp_path, dry_run=True)


def test_summary_reports_the_v30_release(tmp_path: Path) -> None:
    fixture = release_fixture(tmp_path)
    fixture.v30_rows = release.v30_candidate_rows()

    summary = fixture.summary()

    assert summary["release_id"] == release.RELEASE_ID
    assert summary["appended_v30_rows"] == V30_ROWS
    assert "appended_v29_rows" not in summary
