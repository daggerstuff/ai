"""Clock evaluation harness: per-cohort metrics, tissue transfer,
batch-shift sensitivity (PIX-5237).

All clocks are fixed published coefficients — there is nothing to train,
so "leave-cohort-out" evaluation is stratified scoring: metrics are
computed per cohort and the worst cohort is reported alongside the
pooled value. That is exactly where batch/cohort memorization shows up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from epigenetics.benchmark.metrics import age_metrics
from epigenetics.clocks.models import ClockModel


@dataclass(frozen=True)
class ClockEvalOptions:
    """Column-name configuration shared by the evaluation helpers."""

    age_col: str = "age"
    sex_col: str = "sex"
    sample_col: str = "sample_id"
    group_col: str = "cohort"
    batch_col: str = "batch"
    shift: float = 0.05


DEFAULT_EVAL_OPTIONS = ClockEvalOptions()


def _aligned_metadata(metadata: pd.DataFrame, index: pd.Index, options: ClockEvalOptions) -> pd.DataFrame:
    meta = metadata.set_index(options.sample_col) if options.sample_col in metadata.columns else metadata
    return meta.reindex(index)


def _covariates_frame(meta: pd.DataFrame, options: ClockEvalOptions) -> pd.DataFrame:
    covariates = pd.DataFrame(index=meta.index)
    if options.age_col in meta.columns:
        covariates["age"] = meta[options.age_col].astype(float)
    if options.sex_col in meta.columns:
        covariates["female"] = meta[options.sex_col].map(_female_indicator).astype(float)
    return covariates


def _female_indicator(value) -> float:
    if pd.isna(value):
        return float("nan")
    s = str(value).strip().lower()
    if not s:
        return float("nan")
    return 1.0 if s in {"f", "female", "1"} else 0.0


def score_all(
    beta: pd.DataFrame,
    metadata: pd.DataFrame,
    clocks: list[ClockModel],
    *,
    options: ClockEvalOptions = DEFAULT_EVAL_OPTIONS,
) -> pd.DataFrame:
    """Score every clock on every sample.

    ``beta``: probes x samples. ``metadata``: one row per sample with at
    least ``options.age_col``; ``options.sex_col`` feeds grimage's
    ``female`` covariate (``"F"``/``"female"``/``1`` -> 1.0, else 0.0,
    and a missing value stays missing so the clock drops the sample).

    Returns samples x clocks DataFrame of predicted ages/scores.
    """
    meta = _aligned_metadata(metadata, beta.columns, options)
    covariates = _covariates_frame(meta, options)

    out = pd.DataFrame(index=beta.columns)
    for clock in clocks:
        out[clock.name] = clock.predict(beta, covariates if not covariates.empty else None)
    return out


def evaluate_clock(
    predictions: pd.Series,
    chronological_age: pd.Series,
) -> dict:
    """MAE / median AE / error-age slope via benchmark age_metrics."""
    mask = predictions.notna() & chronological_age.notna()
    pred = predictions[mask].to_numpy()
    true = chronological_age[mask].to_numpy()
    if len(pred) == 0:
        return {"n": 0, "mae": float("nan"), "median_ae": float("nan"), "error_age_slope": float("nan")}
    m = age_metrics(true, pred)
    return {"n": len(pred), **m}


def stratified_evaluation(
    predictions: pd.DataFrame,
    metadata: pd.DataFrame,
    clocks: list[ClockModel],
    *,
    options: ClockEvalOptions = DEFAULT_EVAL_OPTIONS,
) -> dict[str, dict]:
    """Per-clock metrics overall and per held-out group (cohort or tissue).

    Returns ``{clock_name: {"overall": {...}, "by_group": {group: {...}},
    "worst_group": name, "worst_group_mae": float}}``.
    """
    meta = _aligned_metadata(metadata, predictions.index, options)
    age = meta[options.age_col].astype(float)
    if options.group_col in meta.columns:
        groups = meta[options.group_col].astype(str)
    else:
        groups = pd.Series("all", index=meta.index)

    results: dict[str, dict] = {}
    for clock in clocks:
        pred = predictions[clock.name]
        overall = evaluate_clock(pred, age)
        by_group = {}
        for g in sorted(groups.dropna().unique()):
            mask = groups == g
            by_group[str(g)] = evaluate_clock(pred[mask], age[mask])
        evaluable = {
            g: m for g, m in by_group.items() if math.isfinite(m.get("mae", float("nan")))
        }
        if evaluable:
            worst_group = max(evaluable, key=lambda g: evaluable[g]["mae"])
            worst_group_mae = evaluable[worst_group]["mae"]
        else:
            worst_group, worst_group_mae = None, float("nan")
        results[clock.name] = {
            "overall": overall,
            "by_group": by_group,
            "worst_group": worst_group,
            "worst_group_mae": worst_group_mae,
        }
    return results


def batch_shift_experiment(
    beta: pd.DataFrame,
    metadata: pd.DataFrame,
    clock: ClockModel,
    *,
    options: ClockEvalOptions = DEFAULT_EVAL_OPTIONS,
) -> pd.DataFrame:
    """Add a constant beta offset to every batch and measure prediction drift.

    Returns a DataFrame indexed by batch with columns ``n``,
    ``mean_abs_delta`` (mean |predicted age shift| for that batch's
    samples), ``max_abs_delta``. Each batch is shifted relative to the
    unshifted baseline prediction.
    """
    meta = _aligned_metadata(metadata, beta.columns, options)
    covariates = _covariates_frame(meta, options)
    cov = covariates if not covariates.empty else None

    base_pred = clock.predict(beta, cov)
    if options.batch_col in meta.columns:
        batch_labels = meta[options.batch_col].astype(str)
        batches = sorted(batch_labels.unique())
    else:
        batch_labels = pd.Series("all", index=meta.index)
        batches = ["all"]
    rows = []
    for b in batches:
        mask = (batch_labels == b).reindex(beta.columns).fillna(False)
        shifted = beta.copy()
        shifted.loc[:, mask.to_numpy()] = (shifted.loc[:, mask.to_numpy()] + options.shift).clip(0, 1)
        pred_shifted = clock.predict(shifted, cov)
        delta = (pred_shifted - base_pred).abs()
        rows.append(
            {
                "batch": b,
                "n": int(mask.sum()),
                "mean_abs_delta": float(delta[mask].mean()),
                "max_abs_delta": float(delta[mask].max()),
            }
        )
    return pd.DataFrame(rows).set_index("batch")
