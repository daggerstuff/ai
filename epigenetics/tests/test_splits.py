"""Tests for leakage-safe split generators (PIX-5235)."""

from __future__ import annotations

import pandas as pd
import pytest

from epigenetics.benchmark.splits import (
    EXCLUDED,
    TEST,
    TRAIN,
    FeatureColumns,
    SplitError,
    SplitManifest,
    assert_no_leakage,
    leave_chromosome_out,
    leave_donor_out,
    leave_group_out,
    manifest_table,
)


def _features() -> pd.DataFrame:
    rows = []
    for chrom, n in [("chr1", 30), ("chr2", 30), ("chr3", 30)]:
        for i in range(n):
            rows.append(
                {
                    "chromosome": chrom,
                    "start": 1000 + i * 100,
                    "end": 1100 + i * 100,
                }
            )
    return pd.DataFrame(rows)


def _samples() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(12)],
            "cell_type": ["neuron"] * 4 + ["glia"] * 4 + ["opc"] * 4,
            "tissue": ["brain"] * 6 + ["liver"] * 6,
            "stage": (["e8.5"] * 4 + ["e10.5"] * 4 + ["e12.5"] * 4),
            "donor": [f"d{i // 2}" for i in range(12)],
            "cohort": ["cohortA"] * 6 + ["cohortB"] * 6,
        }
    )


def test_chromosome_split_manifest_and_buffer():
    feats = _features()
    cols = FeatureColumns(start_col="start", end_col="end")
    manifests = leave_chromosome_out(feats, columns=cols, buffer_bp=500, seed=0)
    assert len(manifests) == 3
    m = manifests[0]
    assert m.split_type == "chromosome"
    assert m.split_id
    counts = m.to_dict()["counts"]
    # held-out chrom has 30 features; edge-buffered ones excluded
    assert counts[TEST] + counts[EXCLUDED] == 30
    assert counts[EXCLUDED] > 0  # buffer bites at chromosome ends
    assert counts[TRAIN] == 60
    # every feature assigned exactly once
    assert len(m.assignments) == 90


def test_chromosome_split_default_point_features():
    # default FeatureColumns: end defaults to start, so the coordinate
    # selection must not repeat the column
    feats = pd.DataFrame(
        {
            "chromosome": ["chr1"] * 5 + ["chr2"] * 5,
            "position": [1000 + i * 100 for i in range(5)] * 2,
        }
    )
    manifests = leave_chromosome_out(feats, buffer_bp=50)
    assert len(manifests) == 2
    for m in manifests:
        counts = m.to_dict()["counts"]
        assert counts[TEST] + counts[EXCLUDED] == 5
        assert counts[TRAIN] == 5
        assert len(m.assignments) == 10


def test_chromosome_split_deterministic():
    feats = _features()
    a = leave_chromosome_out(feats, columns=FeatureColumns(start_col="start", end_col="end"), seed=3)
    b = leave_chromosome_out(feats, columns=FeatureColumns(start_col="start", end_col="end"), seed=3)
    assert [m.split_id for m in a] == [m.split_id for m in b]
    c = leave_chromosome_out(feats, columns=FeatureColumns(start_col="start", end_col="end"), seed=4)
    assert sorted(m.held_out[0] for m in a) == sorted(m.held_out[0] for m in c)  # same folds, different order is fine


def test_group_splits_cover_all_axes():
    samples = _samples()
    for axis in ("cell_type", "tissue", "stage", "donor"):
        manifests = leave_group_out(samples, axis=axis, seed=0)
        n_groups = samples[axis].nunique()
        assert len(manifests) == n_groups
        for m in manifests:
            assert m.axis == axis
            labels = {samples.set_index("sample_id").loc[sid, axis] for sid, a in m.assignments.items() if a == TEST}
            assert labels == set(m.held_out)


def test_stage_split_respects_ordered_values():
    samples = _samples()
    order = ["e12.5", "e8.5", "e10.5"]  # deliberately non-developmental
    manifests = leave_group_out(samples, axis="stage", ordered_values=order, seed=0)
    # fold order follows provided order, not seed shuffle
    assert [m.held_out[0] for m in manifests] == order


def test_donor_out_and_cohort_out():
    samples = _samples()
    donors = leave_donor_out(samples, donor_col="donor", seed=0)
    assert len(donors) == samples["donor"].nunique()
    for m in donors:
        assert_no_leakage(
            m,
            group_labels=dict(zip(samples["sample_id"], samples["donor"], strict=True)),
        )
    cohorts = leave_donor_out(samples, donor_col="donor", cohort_col="cohort", seed=0)
    assert len(cohorts) == 2
    for m in cohorts:
        test_cohorts = {
            samples.set_index("sample_id").loc[sid, "cohort"] for sid, a in m.assignments.items() if a == TEST
        }
        assert test_cohorts == set(m.held_out)


def test_assert_no_leakage_catches_overlap():
    # group 'e8.5' appears in both train and test -> leakage
    bad = SplitManifest(
        split_type="stage",
        axis="stage",
        seed=0,
        held_out=["e8.5"],
        assignments={"a": TRAIN, "b": TEST, "c": TEST},
    )
    with pytest.raises(SplitError, match="leakage"):
        assert_no_leakage(bad, group_labels={"a": "e8.5", "b": "e8.5", "c": "e10.5"})
    # clean manifest passes
    good = leave_group_out(_samples(), axis="stage", seed=0)[0]
    labels = dict(zip(_samples()["sample_id"], _samples()["stage"], strict=True))
    assert_no_leakage(good, group_labels=labels)


def test_unknown_axis_rejected():
    with pytest.raises(SplitError, match="unknown split axis"):
        leave_group_out(_samples(), axis="batch")


def test_manifest_table_renders():
    manifests = leave_group_out(_samples(), axis="tissue", seed=0)
    table = manifest_table(manifests)
    assert list(table["split_id"]) == [m.split_id for m in manifests]
    assert "assignments" not in table.columns or table["assignments"].isna().all()
