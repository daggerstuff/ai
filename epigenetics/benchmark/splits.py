"""Leakage-safe split generators for the epigenetics benchmark (PIX-5235).

Every generator returns ``list[SplitManifest]`` — one manifest per fold —
each deterministic from its seed and self-describing (split_id is a hash
of the canonical manifest, so the leaderboard can record exactly which
split produced a number).

Leakage axes covered:
- chromosome: leave-one-chromosome-out with a boundary buffer that
  excludes features within ``buffer_bp`` of chromosome ends;
- cell_type / tissue / stage / donor / cohort: leave-one-group-out on a
  metadata column, optionally respecting a provided ordering (stage).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SPLIT_TYPES = ("chromosome", "cell_type", "tissue", "stage", "donor", "cohort")
TRAIN = "train"
TEST = "test"
EXCLUDED = "excluded"


class SplitError(ValueError):
    pass


@dataclass
class SplitManifest:
    """Self-describing record of one train/test fold."""

    split_type: str
    axis: str
    seed: int
    held_out: list[str]
    assignments: dict[str, str]  # item_id -> train|test|excluded
    buffer_bp: int = 0
    params: dict = field(default_factory=dict)
    split_id: str = ""

    def __post_init__(self):
        if not self.split_id:
            self.split_id = self._compute_id()

    def _canonical(self) -> str:
        return json.dumps(
            {
                "split_type": self.split_type,
                "axis": self.axis,
                "seed": self.seed,
                "held_out": sorted(self.held_out),
                "assignments": self.assignments,
                "buffer_bp": self.buffer_bp,
                "params": self.params,
            },
            sort_keys=True,
        )

    def _compute_id(self) -> str:
        return hashlib.sha256(self._canonical().encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "split_id": self.split_id,
            "split_type": self.split_type,
            "axis": self.axis,
            "seed": self.seed,
            "held_out": self.held_out,
            "buffer_bp": self.buffer_bp,
            "params": self.params,
            "counts": {k: sum(1 for v in self.assignments.values() if v == k) for k in (TRAIN, TEST, EXCLUDED)},
        }


def _fold_order(values: list[str], seed: int) -> list[str]:
    """Deterministic fold order: seeded shuffle, stable for a given seed."""
    rng = np.random.default_rng(seed)
    order = list(values)
    rng.shuffle(order)
    return order


@dataclass(frozen=True)
class FeatureColumns:
    """Column names of the feature table to split."""

    chrom_col: str = "chromosome"
    start_col: str = "position"
    end_col: str | None = None  # point features: end defaults to start


DEFAULT_FEATURE_COLUMNS = FeatureColumns()


def leave_chromosome_out(
    features: pd.DataFrame,
    *,
    columns: FeatureColumns = DEFAULT_FEATURE_COLUMNS,
    buffer_bp: int = 0,
    chromosomes: list[str] | None = None,
    seed: int = 0,
) -> list[SplitManifest]:
    """Leave-one-chromosome-out over a feature table.

    ``features`` needs chromosome + coordinates (0- or 1-based — the
    buffer is symmetric so the convention cancels). Features within
    ``buffer_bp`` of a chromosome's min/max coordinate are marked
    ``excluded`` so windowed models cannot straddle train/test
    boundaries. Returns one manifest per held-out chromosome.
    """
    chrom_col = columns.chrom_col
    start_col = columns.start_col
    end_col = columns.end_col or columns.start_col
    chroms = features[chrom_col].astype(str)
    unique = sorted(chroms.unique())
    if chromosomes is not None:
        unknown = set(chromosomes) - set(unique)
        if unknown:
            raise SplitError(f"unknown chromosomes: {sorted(unknown)}")
        unique = [c for c in unique if c in set(chromosomes)]
    order = _fold_order(unique, seed)

    bounds = (
        features.assign(_c=chroms)
        .groupby("_c")[list(dict.fromkeys([start_col, end_col]))]
        .agg(["min", "max"])
    )
    manifests = []
    for held in order:
        assignments: dict[str, str] = {}
        lo, hi = (
            bounds.loc[held, (start_col, "min")],
            bounds.loc[held, (end_col, "max")],
        )
        for idx, row in features.iterrows():
            c = str(row[chrom_col])
            item = str(idx)
            if c == held:
                near_edge = int(row[start_col]) <= lo + buffer_bp or int(row[end_col]) >= hi - buffer_bp
                assignments[item] = EXCLUDED if near_edge else TEST
            else:
                assignments[item] = TRAIN
        manifests.append(
            SplitManifest(
                split_type="chromosome",
                axis="chromosome",
                seed=seed,
                held_out=[held],
                assignments=assignments,
                buffer_bp=buffer_bp,
                params={"n_chromosomes": len(order)},
            )
        )
    return manifests


def leave_group_out(
    sample_table: pd.DataFrame,
    *,
    axis: str,
    id_col: str = "sample_id",
    ordered_values: list[str] | None = None,
    seed: int = 0,
) -> list[SplitManifest]:
    """Leave-one-group-out on a metadata column (cell_type, tissue,
    stage, donor, cohort).

    ``ordered_values`` (e.g. developmental stage order) fixes fold
    order instead of the seeded shuffle — stage splits must respect
    developmental ordering, so callers should pass it for ``stage``.
    Every group becomes one held-out fold; groups are never split
    across train/test, which is the leakage guarantee.
    """
    if axis not in SPLIT_TYPES:
        raise SplitError(f"unknown split axis {axis!r}; expected one of {SPLIT_TYPES}")
    if axis not in sample_table.columns:
        raise SplitError(f"sample_table missing axis column {axis!r}")
    groups = sorted(sample_table[axis].astype(str).unique())
    if ordered_values is not None:
        order = [g for g in ordered_values if g in set(groups)]
        order += [g for g in groups if g not in set(order)]
    else:
        order = _fold_order(groups, seed)
    manifests = []
    ids = sample_table[id_col].astype(str)
    group_of = dict(zip(ids, sample_table[axis].astype(str), strict=True))
    for held in order:
        assignments = {sid: (TEST if g == held else TRAIN) for sid, g in group_of.items()}
        manifests.append(
            SplitManifest(
                split_type=axis,
                axis=axis,
                seed=seed,
                held_out=[held],
                assignments=assignments,
                params={"ordered": ordered_values is not None},
            )
        )
    return manifests


def leave_donor_out(
    sample_table: pd.DataFrame,
    *,
    donor_col: str = "donor",
    cohort_col: str | None = None,
    id_col: str = "sample_id",
    seed: int = 0,
) -> list[SplitManifest]:
    """Leave-one-donor-out. If ``cohort_col`` is given, the held-out unit
    is the cohort (all its donors) so cohort-level batch never leaks;
    otherwise each donor is its own fold."""
    if cohort_col is None:
        tbl = sample_table.rename(columns={donor_col: "donor"})
        return leave_group_out(tbl, axis="donor", id_col=id_col, seed=seed)
    manifests = []
    ids = sample_table[id_col].astype(str)
    donor_of = dict(zip(ids, sample_table[donor_col].astype(str), strict=True))
    cohort_of = dict(zip(ids, sample_table[cohort_col].astype(str), strict=True))
    cohorts = sorted(set(cohort_of.values()))
    order = _fold_order(cohorts, seed)
    for held in order:
        # test = samples in the held-out cohort; additionally any sample
        # whose donor also appears in the held-out cohort is excluded so
        # donor identity cannot leak through a shared cohort boundary
        held_donors = {d for s, c in cohort_of.items() if c == held for d in [donor_of[s]]}
        assignments = {}
        for sid in ids:
            if cohort_of[sid] == held:
                assignments[sid] = TEST
            elif donor_of[sid] in held_donors:
                assignments[sid] = EXCLUDED
            else:
                assignments[sid] = TRAIN
        manifests.append(
            SplitManifest(
                split_type="donor",
                axis="cohort",
                seed=seed,
                held_out=[held],
                assignments=assignments,
                params={
                    "donor_col": donor_col,
                    "cohort_col": cohort_col,
                    "n_cohorts": len(cohorts),
                },
            )
        )
    return manifests


def assert_no_leakage(
    manifest: SplitManifest,
    *,
    group_labels: dict[str, str] | None = None,
    item_axis: dict[str, str] | None = None,
) -> None:
    """Verify zero overlap between train and test on every recorded axis.

    ``group_labels`` maps item_id -> group value for the split axis;
    ``item_axis`` maps item_id -> secondary axis value (e.g. donor when
    splitting on stage). Raises SplitError on any overlap.
    """
    train = {i for i, a in manifest.assignments.items() if a == TRAIN}
    test = {i for i, a in manifest.assignments.items() if a == TEST}
    if train & test:
        raise SplitError("item appears in both train and test")
    for name, labels in (("primary", group_labels), ("secondary", item_axis)):
        if labels is None:
            continue
        train_groups = {labels[i] for i in train if i in labels}
        test_groups = {labels[i] for i in test if i in labels}
        overlap = train_groups & test_groups
        if overlap:
            raise SplitError(f"{name}-axis leakage: groups {sorted(overlap)[:5]} appear in both train and test")


def manifest_table(manifests: list[SplitManifest]) -> pd.DataFrame:
    """Render manifests as a table for reports/leaderboard provenance."""
    return pd.DataFrame([m.to_dict() | {"assignments": None} for m in manifests])
