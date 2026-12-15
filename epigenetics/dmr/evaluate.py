"""DMR caller evaluation against curated truth sets (PIX-5238)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epigenetics.benchmark.metrics import auprc, fdr_calibration, roc_auc
from epigenetics.dmr.callers import CallerResult
from epigenetics.dmr.truth import TruthRegion, TruthSet


def label_sites(
    features: pd.DataFrame,
    truth: TruthSet,
    *,
    pos_col: str = "pos",
    chrom_col: str = "chrom",
) -> pd.Series:
    """Binary per-site truth labels: site inside any truth region -> 1."""
    labels = pd.Series(0, index=features.index, dtype=int)
    chroms = features[chrom_col].astype(str)
    poss = features[pos_col].astype(float)
    for region in truth.regions:
        mask = (chroms == region.chrom) & (poss >= region.start) & (poss <= region.end)
        labels[mask.to_numpy()] = 1
    return labels


def _region_hits_truth(
    chrom: str, start: int, end: int, truth_regions: list[TruthRegion], min_overlap_frac: float = 0.0
) -> bool:
    """A called region counts as a hit when it overlaps a truth region.

    ``min_overlap_frac`` > 0 requires the overlap to cover that fraction
    of the *called* region's length (guards against huge calls swallowing
    small truths).
    """
    call_len = max(end - start, 1)
    for t in truth_regions:
        if t.chrom != chrom:
            continue
        ov = min(end, t.end) - max(start, t.start)
        if ov <= 0:
            continue
        if min_overlap_frac > 0 and ov / call_len < min_overlap_frac:
            continue
        return True
    return False


def evaluate_result(
    result: CallerResult,
    features: pd.DataFrame,
    truth: TruthSet,
    *,
    pos_col: str = "pos",
    chrom_col: str = "chrom",
) -> dict:
    """Score one caller result against a truth set.

    Returns site-level AUPRC/AUC (per-site scores vs truth labels),
    region-level recall/precision/F1, and empirical-vs-nominal FDR
    calibration on the 1-p confidence scale.
    """
    sites = result.site_scores.index
    feat = features.set_index("probe_id") if "probe_id" in features.columns else features
    feat = feat.loc[sites] if sites.isin(feat.index).all() else feat
    labels = label_sites(feat, truth, pos_col=pos_col, chrom_col=chrom_col).reindex(sites).fillna(0).astype(int)
    scores = result.site_scores["score"].reindex(sites)

    y = labels.to_numpy(dtype=int)
    s = scores.to_numpy(dtype=float)
    valid = np.isfinite(s)

    site_metrics = {}
    if y.sum() > 0 and y.sum() < len(y) and valid.any():
        site_metrics["auprc"] = auprc(y[valid], s[valid])
        site_metrics["roc_auc"] = roc_auc(y[valid], s[valid])
    else:
        site_metrics["auprc"] = float("nan")
        site_metrics["roc_auc"] = float("nan")

    # region-level scoring
    called = result.regions
    truth_by_chrom: dict[str, list[TruthRegion]] = {}
    for t in truth.regions:
        truth_by_chrom.setdefault(t.chrom, []).append(t)

    n_tp = n_fp = 0
    for _, row in called.iterrows():
        hit = _region_hits_truth(
            str(row["chrom"]),
            int(row["start"]),
            int(row["end"]),
            truth_by_chrom.get(str(row["chrom"]), []),
        )
        if hit:
            n_tp += 1
        else:
            n_fp += 1

    covered_truth = set()
    for _, row in called.iterrows():
        for t in truth.regions:
            if t.chrom == row["chrom"] and min(int(row["end"]), t.end) - max(int(row["start"]), t.start) > 0:
                covered_truth.add((t.chrom, t.start, t.end))
    n_truth = len(truth.regions)
    recall = len(covered_truth) / n_truth if n_truth else float("nan")
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # empirical FDR calibration: treat per-site score as confidence c=1-p.
    # Our reference caller's "score" is -log10(p); convert to confidence.
    confidence = 1.0 - 10.0 ** (-s)
    if valid.any():
        fdr = fdr_calibration(y[valid], confidence[valid])
    else:
        fdr = {"nominal_fdr": [], "empirical_fdr": [], "n_calls": []}

    return {
        "caller": result.caller,
        "n_sites": len(sites),
        "n_truth_regions": n_truth,
        "n_called_regions": len(called),
        "region_tp": n_tp,
        "region_fp": n_fp,
        "region_recall": float(recall),
        "region_precision": float(precision),
        "region_f1": float(f1),
        "auprc": float(site_metrics["auprc"]),
        "roc_auc": float(site_metrics["roc_auc"]),
        "fdr_calibration": fdr,
    }
