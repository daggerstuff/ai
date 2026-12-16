"""Metric implementations for the epigenetics benchmark suite.

Conventions:
- Methylation values are beta (0..1) unless noted; predictions are
  clipped to [0, 1] before error metrics (``clip_beta``).
- All functions accept array-likes and return plain floats/dicts so
  results serialize cleanly into the leaderboard record (PIX-5239).
"""

from __future__ import annotations

from collections.abc import Mapping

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


def delta_mae(y_true, y_pred) -> float:
    """Mean absolute error for signed deltas, without the beta clip.

    Methylation deltas are negative as often as positive, so the [0, 1]
    clip in ``mae`` would score a -0.2 response predicted as 0 as zero
    error. Absolute methylation tasks keep ``mae``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def sign_accuracy(y_true, y_pred, *, min_abs: float = 0.02) -> float:
    """Fraction of entries whose predicted sign matches the truth.

    Scores the direction of a predicted change rather than its magnitude.
    Targets with ``abs(true) <= min_abs`` are excluded: a response
    indistinguishable from zero has no direction to get right. The
    threshold is the one ``perturb.lro._sign_acc`` applies, so the task
    suite reproduces the published records.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > min_abs
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))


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
    # A group whose samples share one chronological age (or one prediction)
    # has no defined regression or correlation: keep the error metrics and
    # report the undefined ones as NaN instead of leaning on scipy's warning.
    if np.ptp(y_true) == 0:
        slope, p_value = float("nan"), float("nan")
    else:
        slope, _, _, p_value, _ = linregress(y_true, err)
    pearson = (
        float(np.corrcoef(y_true, y_pred)[0, 1])
        if np.ptp(y_true) and np.ptp(y_pred)
        else float("nan")
    )
    return {
        "mae": float(np.mean(np.abs(err))),
        "median_ae": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "error_age_slope": float(slope),
        "error_age_slope_p": float(p_value),
        "pearson_r": pearson,
    }


def imputation_mae(
    y_true,
    predictions_by_level: Mapping[float, tuple],
    *,
    levels: tuple[float, ...] | None = None,
) -> dict[str, float]:
    """Masked-CpG MAE at each missingness level, on that level's predictions.

    ``predictions_by_level[level]`` is ``(y_pred, mask)`` from a run that
    masked ``level`` of the entries: ``y_pred`` carries the imputed values
    and ``mask`` is True where the imputer had to fill a value. MAE is
    scored on those masked entries only, so it measures true imputation
    rather than fit on observed values.

    Every level names its own predictions and mask because one prediction
    vector cannot be scored at several levels: that would label a single
    masking experiment with another level's missingness and compare it
    against that level's pass bar.
    """
    y_true = np.asarray(y_true, dtype=float)
    out: dict[str, float] = {}
    for level in levels if levels is not None else sorted(predictions_by_level):
        y_pred, mask = predictions_by_level[level]
        filled = np.asarray(mask, dtype=bool)
        errors = np.abs(y_true[filled] - np.asarray(y_pred, dtype=float)[filled])
        out[f"mae_at_{round(level * 100)}pct"] = float(np.mean(errors))
    return out
