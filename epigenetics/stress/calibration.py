"""Calibration and error-by-age diagnostics for clock stress tests.

``calibration_table`` bins predictions by predicted age and reports the
mean prediction against the mean chronological age per bin — the curve
that shows whether a clock is calibrated or merely correlated.
``error_by_age_bins`` bins by chronological age instead and reports MAE
per bin, which exposes the failure mode where clocks compress the age
range (good MAE, bad slope) or blow up at the extremes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_COVERAGE_WINDOW_YEARS = 10.0


def calibration_table(
    pred: pd.Series,
    age: pd.Series,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Decile calibration: mean predicted vs mean chronological age.

    Bins are quantiles of the *predicted* values so every bin is
    populated; ``coverage_10y`` is the fraction of samples within 10
    years. Rows are sorted by mean predicted age.
    """
    mask = pred.notna() & age.notna()
    p = pred[mask].astype(float)
    a = age[mask].astype(float)
    if len(p) < n_bins:
        return pd.DataFrame(columns=["bin", "n", "mean_pred", "mean_age", "mae", "coverage_10y"])
    bins = pd.qcut(p, n_bins, duplicates="drop")
    rows = []
    for label, idx in bins.groupby(bins, observed=True):
        err = (p.loc[idx.index] - a.loc[idx.index]).abs()
        rows.append(
            {
                "bin": str(label),
                "n": len(idx),
                "mean_pred": float(p.loc[idx.index].mean()),
                "mean_age": float(a.loc[idx.index].mean()),
                "mae": float(err.mean()),
                "coverage_10y": float((err <= _COVERAGE_WINDOW_YEARS).mean()),
            }
        )
    return pd.DataFrame(rows)


def error_by_age_bins(
    pred: pd.Series,
    age: pd.Series,
    *,
    n_bins: int = 8,
) -> pd.DataFrame:
    """MAE and bias per chronological-age decile.

    ``bias`` is mean(pred - age): positive means over-prediction in that
    age band. This is where range compression shows up — young samples
    over-predicted, old under-predicted.
    """
    mask = pred.notna() & age.notna()
    p = pred[mask].astype(float)
    a = age[mask].astype(float)
    if len(p) < n_bins:
        return pd.DataFrame(columns=["bin", "n", "mean_age", "mae", "bias"])
    bins = pd.qcut(a, n_bins, duplicates="drop")
    rows = []
    for label, idx in bins.groupby(bins, observed=True):
        err = p.loc[idx.index] - a.loc[idx.index]
        rows.append(
            {
                "bin": str(label),
                "n": len(idx),
                "mean_age": float(a.loc[idx.index].mean()),
                "mae": float(err.abs().mean()),
                "bias": float(err.mean()),
            }
        )
    return pd.DataFrame(rows)


def error_by_group(
    pred: pd.Series,
    age: pd.Series,
    groups: pd.Series,
    *,
    n_bins: int = 8,
) -> dict[str, pd.DataFrame]:
    """``error_by_age_bins`` per group (e.g. tissue)."""
    out: dict[str, pd.DataFrame] = {}
    for g in sorted(groups.dropna().unique()):
        held = groups == g
        out[str(g)] = error_by_age_bins(pred[held], age[held], n_bins=n_bins)
    return out


def verdict_rows(
    clock_metrics: dict[str, dict],
    control_metrics: dict,
    *,
    mae_key: str = "mae",
) -> pd.DataFrame:
    """Clock-vs-control verdict table.

    ``clock_metrics``: ``{clock_name: metrics_dict}`` (from
    ``evaluate_clock`` or ``stratified_evaluation[...]["overall"]``).
    A clock "beats control" when its MAE is strictly below the
    composition-only control's MAE; ties and losses are labelled, not
    dropped — that labelling is the point of the stress test.
    """
    control_mae = control_metrics.get(mae_key, float("nan"))
    rows = []
    for name, metrics in clock_metrics.items():
        mae = metrics.get(mae_key, float("nan"))
        delta = mae - control_mae if np.isfinite(mae) and np.isfinite(control_mae) else float("nan")
        rows.append(
            {
                "clock": name,
                "mae": mae,
                "control_mae": control_mae,
                "delta_vs_control": delta,
                "beats_control": bool(np.isfinite(delta) and delta < 0),
            }
        )
    return pd.DataFrame(rows).sort_values("delta_vs_control")
