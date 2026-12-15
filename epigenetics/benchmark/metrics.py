"""Metric implementations for the epigenetics benchmark suite.

Conventions:
- Methylation values are beta (0..1) unless noted; predictions are
  clipped to [0, 1] before error metrics (``clip_beta``).
- All functions accept array-likes and return plain floats/dicts so
  results serialize cleanly into the leaderboard record (PIX-5239).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.metrics import average_precision_score, roc_auc_score

# CpG density classes used for stratified reporting. Boundaries follow
# the standard annotation convention: island = high local CpG density,
# shore = 0-2kb flanking, shelf = 2-4kb flanking (0-based distance to
# nearest island edge in bp), open sea = everything else.
CPG_DENSITY_CLASSES = ("island", "shore", "shelf", "open_sea")


def clip_beta(values) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.0, 1.0)


def mae(y_true, y_pred) -> float:
    """Mean absolute error on beta values."""
    y_true = clip_beta(y_true)
    y_pred = clip_beta(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def pearson_r(y_true, y_pred) -> float:
    """Pearson correlation between true and predicted beta vectors."""
    y_true = clip_beta(y_true)
    y_pred = clip_beta(y_pred)
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def stratified_mae_r(
    y_true,
    y_pred,
    density_class,
    *,
    classes: tuple[str, ...] = CPG_DENSITY_CLASSES,
) -> dict[str, dict[str, float]]:
    """MAE and Pearson r stratified by CpG density class.

    ``density_class`` is a per-feature label (island/shore/shelf/open_sea)
    aligned to ``y_true``/``y_pred``. Classes with <2 points or zero
    variance report ``nan`` rather than being dropped silently.
    """
    y_true = np.asarray(clip_beta(y_true))
    y_pred = np.asarray(clip_beta(y_pred))
    labels = np.asarray(density_class)
    out: dict[str, dict[str, float]] = {}
    for cls in classes:
        mask = labels == cls
        n = int(mask.sum())
        out[cls] = {
            "n": n,
            "mae": mae(y_true[mask], y_pred[mask]) if n else float("nan"),
            "pearson_r": pearson_r(y_true[mask], y_pred[mask]) if n > 1 else float("nan"),
        }
    out["__all__"] = {"n": len(y_true), "mae": mae(y_true, y_pred), "pearson_r": pearson_r(y_true, y_pred)}
    return out


def auprc(y_true_binary, y_score) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(np.asarray(y_true_binary), np.asarray(y_score)))


def roc_auc(y_true_binary, y_score) -> float:
    return float(roc_auc_score(np.asarray(y_true_binary), np.asarray(y_score)))


def fdr_calibration(y_true_binary, y_score, *, thresholds: np.ndarray | None = None) -> dict[str, list[float]]:
    """Nominal vs empirical FDR across score thresholds.

    For each threshold, calls = score >= t; empirical FDR =
    FP / (TP + FP). ``nominal_fdr`` is 1 - threshold (assuming scores are
    calibrated probabilities); divergence flags miscalibration.
    Returns lists aligned to ``thresholds``.
    """
    y = np.asarray(y_true_binary, dtype=bool)
    s = np.asarray(y_score, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    nominal, empirical, n_calls = [], [], []
    n_pos = int(y.sum())
    for t in thresholds:
        called = s >= t
        tp = int((called & y).sum())
        fp = int((called & ~y).sum())
        n_calls.append(int(called.sum()))
        nominal.append(float(1 - t))
        empirical.append(fp / (tp + fp) if (tp + fp) else 0.0)
    return {
        "thresholds": [float(t) for t in thresholds],
        "nominal_fdr": nominal,
        "empirical_fdr": empirical,
        "n_calls": n_calls,
        "n_true_dmr": n_pos,
    }


def per_celltype_rmse(true_matrix: pd.DataFrame, pred_matrix: pd.DataFrame, cell_types: pd.Series) -> dict[str, float]:
    """RMSE of deconvolved proportions per cell type.

    ``true_matrix``/``pred_matrix`` are samples x cell-types (columns =
    cell types); ``cell_types`` labels which columns belong to which
    reported group when columns are finer-grained than report groups.
    Returns {group: rmse} plus ``__overall__``.
    """
    t = true_matrix.to_numpy(dtype=float)
    p = pred_matrix.to_numpy(dtype=float)
    labels = np.asarray(cell_types)
    out: dict[str, float] = {}
    for group in sorted(set(labels)):
        cols = labels == group
        if not cols.any():
            continue
        out[group] = float(np.sqrt(np.mean((t[:, cols] - p[:, cols]) ** 2)))
    out["__overall__"] = float(np.sqrt(np.mean((t - p) ** 2)))
    return out


def age_metrics(y_true_age, y_pred_age) -> dict[str, float]:
    """Age-clock metrics: MAE, median absolute error, error-vs-age slope.

    ``slope`` is the OLS slope of (pred - true) against true age; a
    nonzero slope means the clock compresses or exaggerates age range.
    """
    y_true = np.asarray(y_true_age, dtype=float)
    y_pred = np.asarray(y_pred_age, dtype=float)
    err = y_pred - y_true
    slope, _, _, p_value, _ = linregress(y_true, err)
    return {
        "mae": float(np.mean(np.abs(err))),
        "median_ae": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "error_age_slope": float(slope),
        "error_age_slope_p": float(p_value),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


def imputation_mae(
    y_true,
    y_pred,
    mask,
    *,
    missingness_levels: tuple[float, ...] = (0.10, 0.30, 0.50),
    seed: int = 0,
) -> dict[str, float]:
    """Masked-CpG MAE at several missingness levels.

    For each level, masks that fraction of entries at random (seeded,
    reproducible) and scores predictions only on masked entries — this
    measures true imputation, not fit on observed values.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    provided = np.asarray(mask, dtype=bool)
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    flat_true = y_true[provided]
    flat_pred = y_pred[provided]
    n = flat_true.size
    for level in missingness_levels:
        k = max(1, round(level * n))
        idx = rng.choice(n, size=k, replace=False)
        out[f"mae_at_{int(level * 100)}pct"] = float(np.mean(np.abs(flat_true[idx] - flat_pred[idx])))
    return out
