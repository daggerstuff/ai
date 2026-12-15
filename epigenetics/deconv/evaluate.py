"""Deconvolution evaluation metrics.

``per_celltype_rmse`` matches the task-suite metric name; correlations
are reported per cell type as the secondary readout.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from epigenetics.deconv.panel import ReferencePanel


def _aligned(pred: pd.DataFrame, truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = pred.index.intersection(truth.index)
    types = pred.columns.intersection(truth.columns)
    return pred.loc[samples, types], truth.loc[samples, types]


def per_celltype_rmse(pred: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """RMSE of predicted vs true proportion per cell type."""
    p, t = _aligned(pred, truth)
    err = (p - t).to_numpy()
    return {ct: float(np.sqrt(np.mean(err[:, j] ** 2))) for j, ct in enumerate(p.columns)}


def per_celltype_correlation(pred: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """Pearson correlation of predicted vs true proportion per cell type."""
    p, t = _aligned(pred, truth)
    out = {}
    for ct in p.columns:
        pv, tv = p[ct].to_numpy(), t[ct].to_numpy()
        if np.ptp(tv) == 0 or np.ptp(pv) == 0:
            out[ct] = float("nan")
        else:
            out[ct] = float(np.corrcoef(pv, tv)[0, 1])
    return out


def evaluate(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Full evaluation dict: per-type RMSE/correlation + summary."""
    rmse = per_celltype_rmse(pred, truth)
    corr = per_celltype_correlation(pred, truth)
    return {
        "per_celltype_rmse": rmse,
        "mean_rmse": float(np.mean(list(rmse.values()))),
        "per_celltype_correlation": corr,
        "mean_correlation": float(np.nanmean(list(corr.values()))),
        "n_samples": len(pred.index.intersection(truth.index)),
    }


_AFFECTED_THRESHOLD = 0.05


def reference_dropout_stress(
    panel: ReferencePanel,
    bulk: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    deconvolver: Callable[[pd.DataFrame, ReferencePanel], pd.DataFrame],
    drop_types: list[str] | None = None,
) -> pd.DataFrame:
    """Drop each cell type (or the given list) from the panel and measure
    degradation. Mixtures containing the dropped type are the stress
    case; their true proportion is reported alongside the error.

    ``deconvolver`` is a callable ``(bulk_df, panel) -> proportions_df``.
    Returns one row per dropped type with mean RMSE on the reduced panel.
    """
    types = drop_types if drop_types is not None else panel.cell_types
    rows = []
    for ct in types:
        reduced = panel.drop_cell_types([ct])
        pred = deconvolver(bulk, reduced)
        # score only on types still in the reduced panel
        common = [c for c in pred.columns if c in truth.columns]
        ev = evaluate(pred[common], truth[common])
        affected = truth[ct] > _AFFECTED_THRESHOLD
        rows.append(
            {
                "dropped": ct,
                "n_affected": int(affected.sum()),
                "mean_rmse_reduced_panel": ev["mean_rmse"],
                "mean_correlation_reduced_panel": ev["mean_correlation"],
            }
        )
    return pd.DataFrame(rows).set_index("dropped")
