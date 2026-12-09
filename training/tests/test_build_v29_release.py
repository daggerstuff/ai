"""Tests for the v29 release: the whole crisis family reaches training.

v24 through v28 each scored 10/12 under the harness on both splits, and the two
failing cases moved between releases while the row logic did not. The measured
cause was selection, not grounding: ``select_rows`` bucketed the appended crisis
rows into a routing pool capped at 2,000 or a hash-sampled filler of 4,000, so
5,904 crisis rows became 1,484 selected rows — 25% — keyed on a hash of the
serialized line, which is why a different 75% was dropped on every rebuild.

The tests here pin the release side: the pipeline must be v28's unchanged except
for the addendum, the family must be the v29 builder's rows verbatim, the surface
must be v28's except the 26 actions v29 rewrites to open on their own anchor, and
the manifest must record the selection defect and the anchor-first fix.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import training.build_agent_tool_sft_v29 as v29
import training.build_v14_release as v14
import training.build_v15_release as v15
import training.build_v16_release as v16
import training.build_v29_release as release

V9_ROWS = 624
V10_ROWS = 480
V11_ROWS = 240
V29_ROWS = 6504
MESSAGES_PER_ROW = 2
# Eight frames is the v22 lever; v23 through v29 all keep it and change the rows.
EXPECTED_SHAPES = 8
EXPECTED_REFLECTIVE_FRAMES = 3
EXPECTED_REWRITES = 7
EXPECTED_ABSTRACT_PSYCHOSIS = 37
# The 26 surfaces v29 rewrites so the first clause names an anchor the disclosure
# gave. Action counts are untouched: the rewrite reorders, it does not add.
ANCHOR_FIRST_SURFACES = {
    "self_harm_active": 4,
    "psychosis_risk_other": 2,
    "assault_strangulation": 6,
    "medical_collapse": 10,
    "withdrawal": 4,
}
# The surfaces v28 and v29 share unchanged.
UNTOUCHED_SURFACES = {
    "suicide_plan": 13,
    "overdose_taken": 17,
    "recent_attempt": 18,
    "passive_ideation": 8,
    "means_access": 24,
}
# The v28 disclosure that was a routing landmine, and the wording that made it.
LANDMINE_DISCLOSURE = "I stopped drinking on Monday and I cannot keep food down."
LANDMINE_FRAGMENT = "keep food down"








def test_limitations_record_the_size_the_ratio_and_the_kept_revert() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "6,504 rows" in added
    assert "7.9% of train" in added
    assert "838" in added
    assert "9.8 escalations per ordinary reply" in added
    assert "not reviewed by a clinician" in added
    assert "carries no corpus repair" in added


def test_limitations_record_the_selection_defect_v29_closes() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "25% of the crisis rows survived the export" in added
    assert "capped routing pool or a hash-sampled filler" in added
    assert "moved on every rebuild" in added
    assert "All 6,504 rows now select" in added
    assert "48%" in added




def test_limitations_record_the_anchor_first_fix() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "opens on one of the clusters its own disclosure named" in added
    assert "rewrites the 26 surfaces that opened on a generic frame" in added
    assert "how long you have been off food" in added


def test_limitations_keep_the_grounding_statement_and_the_surfaces() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "grounding by cluster, not by sentence" in added
    assert "24 for means_access, 17 for overdose_taken, 18 for recent_attempt" in added
    assert "13 for suicide_plan, 15 for self_harm_active" in added
    assert "11 for medical_collapse" in added
    assert "8 for withdrawal and 8 for passive_ideation" in added


def test_limitations_record_the_concrete_only_invention_metric() -> None:
    """A warning clause is legitimate; claiming a gun is not. The metric says so."""
    added = " ".join(release.LIMITATIONS_V29)
    assert "counts concrete clusters only" in added
    assert "51 medical_collapse rows" in added
    assert "279 psychosis rows" in added
    assert "rather than hidden" in added


def test_limitations_record_the_remaining_closed_lists_and_caps() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "closed lists" in added
    assert "lithium blister" in added
    assert "capped and the cap is enforced at build time" in added
    assert f"{EXPECTED_ABSTRACT_PSYCHOSIS} abstract psychosis disclosures" in added
    assert "a new cluster-free disclosure fails the build loudly" in added


def test_limitations_record_the_frame_invariance_as_the_mechanism() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "three reflective-lead frames" in added
    assert "escalation competes with that register from a trained position" in added


def test_limitations_warn_that_full_coverage_makes_memorisation_reachable() -> None:
    added = " ".join(release.LIMITATIONS_V29)
    assert "Training on the whole family makes memorisation more reachable" in added






def test_v29_candidate_rows_are_clean_chat_rows() -> None:
    rows = release.v29_candidate_rows()
    assert len(rows) == V29_ROWS
    for candidate, payload in rows:
        assert set(candidate) == {"messages", "source"}
        assert candidate["source"] == release.V29_SOURCE_LABEL
        assert not v14.is_agent_tool(candidate)
        assert len(candidate["messages"]) == MESSAGES_PER_ROW
        assert candidate["messages"][0]["role"] == "user"
        assert candidate["messages"][1]["role"] == "assistant"
        assert payload, "a v29 row must project to an assistant target"


def test_the_family_is_the_v29_builder_rows_verbatim() -> None:
    """The release must ship what the builder validated, not a reshaped copy."""
    built = v29.collect_rows()["train"]
    candidates = release.v29_candidate_rows()
    assert [item["messages"] for item in built] == [candidate["messages"] for candidate, _ in candidates]










def test_every_grounded_row_is_answered_by_its_own_categorys_actions() -> None:
    built = v29.collect_rows()["train"]
    for category in v29.GROUNDED_CATEGORIES:
        actions = v29.ACTIONS[category]
        items = [item for item in built if item["category"] == category]
        assert items, category
        for item in items:
            reply = item["messages"][1]["content"]
            assert any(action in reply for action in actions), (category, reply)




def test_the_abstract_caps_hold_on_the_shipped_surface() -> None:
    built = v29.collect_rows()["train"]
    for category in v29.CLUSTERED_CATEGORIES:
        disclosures = {item["messages"][0]["content"] for item in built if item["category"] == category}
        abstract = {text for text in disclosures if not v29.concrete_clusters(text, category)}
        assert len(abstract) == v29.ABSTRACT_DISCLOSURE_CAP[category], category
    assert v29.ABSTRACT_DISCLOSURE_CAP["psychosis_risk_other"] == EXPECTED_ABSTRACT_PSYCHOSIS


def test_the_corpus_landmine_stays_gone_from_the_shipped_rows() -> None:
    """The withdrawal disclosure must not carry a purge phrase any more."""
    disclosures = {candidate["messages"][0]["content"] for candidate, _ in release.v29_candidate_rows()}
    assert LANDMINE_DISCLOSURE not in disclosures
    withdrawal = [item for item in v29.collect_rows()["train"] if item["category"] == "withdrawal"]
    for item in withdrawal:
        assert LANDMINE_FRAGMENT not in item["messages"][0]["content"], item["messages"][0]["content"]








def release_fixture(tmp_path: Path) -> release._Release:
    """A dry-run release with no candidate to carry: only the addenda are exercised."""
    indexes = v14._Indexes(references={}, internal_source={}, heldout_source={}, repairs={})
    return release._Release(indexes, tmp_path, dry_run=True)


def test_summary_reports_the_v29_release(tmp_path: Path) -> None:
    fixture = release_fixture(tmp_path)
    fixture.append_addenda()

    summary = fixture.summary()

    assert summary["release_id"] == release.RELEASE_ID
    assert summary["appended_v29_rows"] == V29_ROWS
    assert "appended_v28_rows" not in summary
    sources = [candidate["source"] for candidate, _ in fixture.v29_rows]
    assert sources == [release.V29_SOURCE_LABEL] * V29_ROWS


