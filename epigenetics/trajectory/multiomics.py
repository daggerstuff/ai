"""Transition-point detection and ordering along pseudotime (PIX-5247).

For each measured feature, cells are binned along pseudotime and a
single binary split is fitted (max between-segment variance). The
transition position is the split point; the effect size is the
standardized difference between segment means. Marks (e.g. an
accessibility peak set, a methylation region set, a gene programme) are
summarized by the median transition position of their features.

Ordering uncertainty comes from cell-level bootstrap resampling of the
transition fits — pseudotime itself is held fixed per replicate,
which is stated in the report rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BINS = 40
MIN_SEGMENT_FRACTION = 0.1
FLAT_SD = 1e-8
MIN_BINS = 4
EFFECT_THRESHOLD = 0.5
SD_EPSILON = 1e-12


@dataclass(frozen=True)
class FeatureTransition:
    """Single-split transition fit for one feature along pseudotime."""

    feature: str
    transition_pt: float  # pseudotime position in [0, 1]
    effect_size: float  # |mean_hi - mean_lo| / pooled sd
    direction: str  # "up" | "down"


def _bin_means(pt: np.ndarray, values: np.ndarray, n_bins: int = N_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Mean value per pseudotime quantile bin."""
    edges = np.quantile(pt, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    idx = np.clip(np.searchsorted(edges, pt) - 1, 0, n_bins - 1)
    sums = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    np.add.at(sums, idx, values)
    np.add.at(counts, idx, 1)
    counts[counts == 0] = 1
    centers = np.array([pt[idx == b].mean() if np.any(idx == b) else np.nan for b in range(n_bins)])
    return centers, sums / counts


def detect_transition(
    pt: np.ndarray,
    values: np.ndarray,
    feature: str,
    n_bins: int = N_BINS,
) -> FeatureTransition | None:
    """Fit the best single transition along pseudotime for one feature.

    Returns None when the feature is flat (no split improves fit) or
    has too little variance to score.
    """
    if values.std() < FLAT_SD:
        return None
    centers, binned = _bin_means(pt, values, n_bins)
    valid = ~np.isnan(binned)
    centers, binned = centers[valid], binned[valid]
    if len(binned) < MIN_BINS:
        return None

    best_gain, best_k = -np.inf, -1
    total_mean = binned.mean()
    total_ss = float(((binned - total_mean) ** 2).sum())
    csum = np.cumsum(binned)
    csum2 = np.cumsum(binned**2)
    n = len(binned)
    for k in range(1, n):
        if k / n < MIN_SEGMENT_FRACTION or (n - k) / n < MIN_SEGMENT_FRACTION:
            continue
        n1, n2 = k, n - k
        mean1 = csum[k - 1] / n1
        mean2 = (csum[-1] - csum[k - 1]) / n2
        ss1 = csum2[k - 1] - n1 * mean1**2
        ss2 = (csum2[-1] - csum2[k - 1]) - n2 * mean2**2
        gain = total_ss - (ss1 + ss2)
        if gain > best_gain:
            best_gain, best_k = gain, k
    if best_k < 0 or best_gain <= 0:
        return None

    transition_pt = float(centers[best_k - 1] + (centers[best_k] - centers[best_k - 1]) / 2)
    lo = binned[:best_k].mean()
    hi = binned[best_k:].mean()
    pooled_sd = float(np.sqrt(binned.var() + SD_EPSILON))
    effect = abs(hi - lo) / pooled_sd
    return FeatureTransition(
        feature=feature,
        transition_pt=transition_pt,
        effect_size=float(effect),
        direction="up" if hi > lo else "down",
    )


def detect_all_transitions(
    pt: np.ndarray,
    matrix: np.ndarray,
    feature_names: list[str],
) -> list[FeatureTransition]:
    out = []
    for j, name in enumerate(feature_names):
        t = detect_transition(pt, matrix[:, j], name)
        if t is not None and t.effect_size >= EFFECT_THRESHOLD:
            out.append(t)
    return out


@dataclass(frozen=True)
class MarkOrdering:
    """Bootstrap ordering summary for one mark (feature group)."""

    mark: str
    n_features: int
    median_pt: float
    ci_low: float
    ci_high: float
    n_detected: int  # bootstrap replicates where the mark had a transition


def mark_transition_positions(
    pt: np.ndarray,
    matrix: np.ndarray,
    feature_names: list[str],
    mark_of: dict[str, str],
) -> dict[str, list[float]]:
    """Per-mark transition positions from one pass over features."""
    positions: dict[str, list[float]] = {}
    for j, name in enumerate(feature_names):
        mark = mark_of.get(name)
        if mark is None:
            continue
        t = detect_transition(pt, matrix[:, j], name)
        if t is not None and t.effect_size >= EFFECT_THRESHOLD:
            positions.setdefault(mark, []).append(t.transition_pt)
    return positions


@dataclass(frozen=True)
class OrderingSpec:
    """Inputs for transition-ordering analysis."""

    pt: np.ndarray
    matrix: np.ndarray
    feature_names: list[str]
    mark_of: dict[str, str]
    marks: list[str]


@dataclass(frozen=True)
class BootstrapConfig:
    n_boot: int = 50
    seed: int = 0


def _mark_medians(positions: dict[str, list[float]], marks: list[str]) -> dict[str, float]:
    return {m: float(np.median(positions[m])) for m in marks if positions.get(m)}


def _accumulate_pairs(
    med: dict[str, float],
    marks: list[str],
    pair_counts: np.ndarray,
    pair_totals: np.ndarray,
) -> None:
    for i, mi in enumerate(marks):
        if mi not in med:
            continue
        for j, mj in enumerate(marks):
            if mj in med:
                pair_totals[i, j] += 1
                if med[mi] < med[mj]:
                    pair_counts[i, j] += 1


def bootstrap_ordering(
    spec: OrderingSpec,
    config: BootstrapConfig | None = None,
) -> tuple[list[MarkOrdering], np.ndarray]:
    """Bootstrap cell resamples -> per-mark transition position CIs.

    Returns (orderings, prob_before) where prob_before[i, j] is the
    fraction of replicates where mark i's transition precedes mark j's.
    """
    cfg = config or BootstrapConfig()
    rng = np.random.default_rng(cfg.seed)
    n = len(spec.pt)
    marks = spec.marks
    per_mark_samples: dict[str, list[float]] = {m: [] for m in marks}
    pair_counts = np.zeros((len(marks), len(marks)))
    pair_totals = np.zeros((len(marks), len(marks)))

    base_positions = mark_transition_positions(spec.pt, spec.matrix, spec.feature_names, spec.mark_of)
    for m in marks:
        per_mark_samples[m] = list(base_positions.get(m, []))

    for _ in range(cfg.n_boot):
        idx = rng.integers(0, n, n)
        positions = mark_transition_positions(spec.pt[idx], spec.matrix[idx], spec.feature_names, spec.mark_of)
        med = _mark_medians(positions, marks)
        _accumulate_pairs(med, marks, pair_counts, pair_totals)
        for m, vals in positions.items():
            if m in per_mark_samples and vals:
                per_mark_samples[m].append(float(np.median(vals)))

    orderings = [_mark_ordering(m, per_mark_samples[m], base_positions.get(m, [])) for m in marks]
    prob_before = np.divide(
        pair_counts,
        pair_totals,
        out=np.full_like(pair_counts, np.nan, dtype=float),
        where=pair_totals > 0,
    )
    return orderings, prob_before


def _mark_ordering(mark: str, vals: list[float], base_vals: list[float]) -> MarkOrdering:
    arr = np.array(vals)
    if len(arr) == 0:
        return MarkOrdering(mark, 0, float("nan"), float("nan"), float("nan"), 0)
    return MarkOrdering(
        mark=mark,
        n_features=len(base_vals),
        median_pt=float(np.median(arr)),
        ci_low=float(np.quantile(arr, 0.025)),
        ci_high=float(np.quantile(arr, 0.975)),
        n_detected=len(arr) - 1,  # minus base pass
    )
