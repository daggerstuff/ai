"""Tests for the benchmark slice classifier in ``ai.data.synthetic.benchmarks``.

``data.synthetic.writer`` imports this module for ``_write_benchmark_partitions``
and ``write_artifacts``; ``data.synthetic.compare`` reads the summary it builds
back from ``benchmark_summary.json``.  The tests exercise both sides of that
contract, plus the seed data that actually flows through it.

Covered:
- The eight slice partition names writer._write_benchmark_partitions iterates
  are all reachable through benchmark_slice_name.
- Every benchmark_slice value carried by the repo's seed packs (wave1 through
  wave4) maps to a slice name, and the wave4 values that are *not* one of the
  eight partition names are preserved rather than folded into a default.
- build_benchmark_summary emits the keys writer/compare read, with correct
  types, for empty, single, and mixed inputs.
- The off-lane and unrecognized-value rules are deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai.data.synthetic.benchmarks import (
    BENCHMARK_SLICE_NAMES,
    benchmark_slice_name,
    build_benchmark_summary,
)
from ai.data.synthetic.model import CorpusEntry, CorpusLane

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

# (stage, lane) pairs that reach each of the eight partitions.  Read off
# _STAGE_SLICES and the attribute path so a rename in the module shows up here.
_STAGE_CASES = (
    ("stage3_edge_stress_test", "benchmark_edge_cases"),
    ("stage4_voice", "benchmark_persona_texture"),
    ("stage4_voice_persona", "benchmark_persona_texture"),
    ("stage2_specialist", "benchmark_specialized_domains"),
    ("stage2_therapeutic_expertise", "benchmark_specialized_domains"),
)

_ASSET_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "assets"
_SEED_PACKS = ("wave1", "wave2", "wave3", "wave4")


def _entry(
    *,
    entry_id: str = "entry-1",
    stage: str = "stage1_foundation",
    lane: CorpusLane = "benchmark",
    attributes: dict[str, object] | None = None,
) -> CorpusEntry:
    return CorpusEntry(
        entry_id=entry_id,
        source_id="synthetic.test",
        stage=stage,
        lane=lane,
        prompt="prompt",
        response="response",
        split="test",
        source_family="edge_case_sources",
        source_type="synthetic_edge",
        attributes=attributes if attributes is not None else {},
    )


def _seed_slice_values(pack: str) -> list[str]:
    """benchmark_slice values the pack materializes into benchmark rows."""
    path = _ASSET_DIR / f"{pack}_seed_pack.json"
    specs = json.loads(path.read_text(encoding="utf-8"))["benchmark_specs"]
    values = [spec.get("benchmark_slice") for spec in specs if spec.get("benchmark_slice")]
    assert values, f"{pack} seed pack carries no benchmark_slice values"
    return values


# --------------------------------------------------------------------------- #
# The eight partition names
# --------------------------------------------------------------------------- #


def test_slice_names_are_exactly_the_eight_partitions() -> None:
    assert BENCHMARK_SLICE_NAMES == (
        "benchmark_core",
        "benchmark_crisis",
        "benchmark_edge_cases",
        "benchmark_persona_texture",
        "benchmark_supervisor_rubrics",
        "benchmark_multilingual",
        "benchmark_long_running_continuity",
        "benchmark_specialized_domains",
    )


def test_every_partition_name_is_reachable() -> None:
    """Each of the eight names classifies at least one entry."""
    reached: set[str] = set()

    # Direct slice value.
    for name in BENCHMARK_SLICE_NAMES:
        assert benchmark_slice_name(_entry(attributes={"benchmark_slice": name})) == name
        reached.add(name)

    # Stage-derived and rubric-derived fallbacks.
    for stage, expected in _STAGE_CASES:
        got = benchmark_slice_name(_entry(stage=stage))
        assert got == expected
        reached.add(got)

    assert benchmark_slice_name(_entry(attributes={"rubric_items": [{"criterion": "c"}]})) == (
        "benchmark_supervisor_rubrics"
    )
    assert benchmark_slice_name(_entry()) == "benchmark_core"
    assert benchmark_slice_name(_entry(attributes={"benchmark_slice": "benchmark_crisis"})) == ("benchmark_crisis")

    assert reached == set(BENCHMARK_SLICE_NAMES)


def test_slice_name_is_only_none_off_the_benchmark_lane() -> None:
    """Non-benchmark lanes must not match any partition, or writer would file
    them into a benchmark artifact."""
    other_lanes: tuple[CorpusLane, ...] = ("simulation", "policy", "evaluator")
    for lane in other_lanes:
        entry = _entry(lane=lane, attributes={"benchmark_slice": "benchmark_crisis"})
        assert benchmark_slice_name(entry) is None


# --------------------------------------------------------------------------- #
# Seed data: every real slice value is classified
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("pack", _SEED_PACKS)
def test_every_seed_pack_slice_value_is_reachable(pack: str) -> None:
    """No seed value falls off the classifier; the ones outside the eight
    partitions are kept under their own name instead of a default."""
    values = _seed_slice_values(pack)
    for value in sorted(set(values)):
        assert benchmark_slice_name(_entry(attributes={"benchmark_slice": value})) == value


def test_wave2_benchmark_slice_uses_multilingual_partition() -> None:
    pack_values = _seed_slice_values("wave2")
    assert "benchmark_multilingual" in pack_values
    assert "benchmark_cross_cultural" not in pack_values
    assert set(pack_values) <= set(BENCHMARK_SLICE_NAMES)

    asset_path = _ASSET_DIR / "wave2_seed_benchmark.jsonl"
    rows = [json.loads(line) for line in asset_path.read_text(encoding="utf-8").splitlines()]
    asset_values = [row["metadata"]["benchmark_slice"] for row in rows]
    assert "benchmark_multilingual" in asset_values
    assert "benchmark_cross_cultural" not in asset_values
    assert set(asset_values) <= set(BENCHMARK_SLICE_NAMES)

    entries = tuple(_entry(entry_id=f"wave2-{index}", attributes=row["metadata"]) for index, row in enumerate(rows))
    summary = build_benchmark_summary(entries)
    assert summary["benchmark_entries"] == len(rows) == 10
    assert summary["by_slice"]["benchmark_multilingual"] == asset_values.count("benchmark_multilingual") == 1
    assert "benchmark_cross_cultural" not in summary["by_slice"]
    assert sum(summary["by_slice"].values()) == summary["benchmark_entries"]


def test_wave4_slices_are_not_folded_into_the_default() -> None:
    """wave4 ships nine benchmark_* values with no partition of their own.

    Collapsing them into benchmark_core would erase the distinction in
    by_slice, which compare.py's slice delta reports on.
    """
    values = _seed_slice_values("wave4")
    distinct = sorted(set(values))
    outside = [value for value in distinct if value not in BENCHMARK_SLICE_NAMES]
    assert outside, "wave4 was expected to carry non-partition slice names"
    assert "benchmark_core" not in distinct

    entries = tuple(_entry(attributes={"benchmark_slice": value}) for value in values)
    summary = build_benchmark_summary(entries)
    for value in distinct:
        assert summary["by_slice"][value] == values.count(value)
    assert "benchmark_core" not in summary["by_slice"]


def test_authoring_ledger_slices_are_classified() -> None:
    """The wave5 ledger authors clinical slice labels (rupture_repair, ...)."""
    path = _ASSET_DIR.parent / "wrapper" / "assets" / "wave5_authoring_ledger.json"
    ledger = json.loads(path.read_text(encoding="utf-8"))
    values = [
        row["benchmark_slice"]
        for entry in ledger["entries"]
        for row in (entry.get("draft_rows") or [])
        if row.get("benchmark_slice")
    ]
    assert values, "ledger carries no authored benchmark_slice values"
    for value in sorted(set(values)):
        assert benchmark_slice_name(_entry(attributes={"benchmark_slice": value})) == value


# --------------------------------------------------------------------------- #
# build_benchmark_summary
# --------------------------------------------------------------------------- #


def test_summary_of_empty_input() -> None:
    summary = build_benchmark_summary(())
    assert summary == {"benchmark_entries": 0, "by_slice": {}}
    assert isinstance(summary["benchmark_entries"], int)
    assert isinstance(summary["by_slice"], dict)


def test_summary_of_a_single_benchmark_entry() -> None:
    summary = build_benchmark_summary((_entry(attributes={"benchmark_slice": "benchmark_crisis"}),))
    assert summary == {"benchmark_entries": 1, "by_slice": {"benchmark_crisis": 1}}


def test_summary_counts_only_benchmark_lane_entries() -> None:
    """benchmark_entries counts benchmark-lane rows; other lanes are absent
    from by_slice entirely rather than counted as benchmark_core."""
    entries = (
        _entry(entry_id="a", attributes={"benchmark_slice": "benchmark_crisis"}),
        _entry(entry_id="b", lane="simulation"),
        _entry(entry_id="c", stage="stage2_specialist"),
    )
    summary = build_benchmark_summary(entries)
    assert summary["benchmark_entries"] == 2
    assert summary["by_slice"] == {
        "benchmark_crisis": 1,
        "benchmark_specialized_domains": 1,
    }


def test_summary_entries_number_matches_by_slice_total() -> None:
    """The invariant compare.py relies on: the headline count is the sum of the
    per-slice counts, so a slice delta can never contradict it."""
    entries = tuple(
        _entry(entry_id=f"e{index}", attributes={"benchmark_slice": value})
        for index, value in enumerate(["benchmark_core", "benchmark_crisis", "rupture_repair"] * 3)
    )
    summary = build_benchmark_summary(entries)
    assert summary["benchmark_entries"] == 9
    assert sum(summary["by_slice"].values()) == summary["benchmark_entries"]


# --------------------------------------------------------------------------- #
# Deterministic rules for values the interface does not name
# --------------------------------------------------------------------------- #


def test_absent_slice_falls_back_to_stage_then_rubrics_then_default() -> None:
    """No benchmark_slice attribute: stage decides, then rubric presence, then
    the default partition."""
    assert benchmark_slice_name(_entry()) == "benchmark_core"
    assert benchmark_slice_name(_entry(attributes={"rubric_items": [{"criterion": "c"}]})) == (
        "benchmark_supervisor_rubrics"
    )
    assert benchmark_slice_name(_entry(stage="stage3_edge_stress_test")) == "benchmark_edge_cases"
    # A stage with no mapping and no rubrics lands on the default.
    assert benchmark_slice_name(_entry(stage="stage_unknown")) == "benchmark_core"
    # A known stage wins over rubric presence.
    stage_entry = _entry(stage="stage4_voice", attributes={"rubric_items": [{"c": 1}]})
    assert benchmark_slice_name(stage_entry) == "benchmark_persona_texture"


def test_unknown_stage_still_yields_a_partition_name() -> None:
    """Regression guard: an unmapped stage must not silently produce a slice
    outside the eight partitions the writer writes files for."""
    for stage in ("", "stage9_future", "unknown", "stage1_foundation", "stage3_edge_stress_test"):
        name = benchmark_slice_name(_entry(stage=stage))
        assert name in BENCHMARK_SLICE_NAMES


def test_non_string_slice_values_are_ignored_not_trusted() -> None:
    """A malformed attribute must not become a slice name (writer would then
    write a file for it and compare would key on it)."""
    for bad in (None, {}, [], 7, True, "   "):
        assert benchmark_slice_name(_entry(attributes={"benchmark_slice": bad})) == "benchmark_core"


def test_whitespace_is_stripped_from_a_slice_value() -> None:
    assert benchmark_slice_name(_entry(attributes={"benchmark_slice": " benchmark_crisis "})) == ("benchmark_crisis")


def test_classification_is_deterministic_across_calls() -> None:
    entry = _entry(attributes={"benchmark_slice": "benchmark_supervisor_rubrics"})
    first = build_benchmark_summary((entry,))
    second = build_benchmark_summary((entry,))
    assert first == second
