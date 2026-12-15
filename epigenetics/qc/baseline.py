"""QC baseline: PCA, variance attribution, outlier policy, report.

Produces the Phase-1 noise-floor statement: how much variance is
attributable to study / assay / tissue, before and after ComBat, plus an
explicit outlier policy. The same checks run on any harmonized cohort —
array (beta/M) or sequencing (beta) matrices in features x samples form.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from epigenetics.qc.combat import CombatResult, batch_variance_share, combat

# Outlier policy constants (explicit, versioned)
DEFAULT_OUTLIER_POLICY = {
    "median_correlation_min": 0.90,  # below -> flagged outlier candidate
    "action": "flag",  # "flag" | "drop" — never silently drop
    "version": "v1",
}

_MIN_PCA_SAMPLES = 2
_MIN_BATCHES = 2


@dataclass
class BaselineOptions:
    """Knobs for ``run_baseline``; keeps the call signature narrow."""

    batch_col: str = "study"
    covariate_cols: list[str] | None = None
    preserve_cols: list[str] | None = None
    n_pcs: int = 5


@dataclass
class SampleQc:
    sample_id: str
    median_correlation: float
    is_outlier: bool
    batch: str = ""
    flags: list[str] = field(default_factory=list)


def median_correlation_matrix(mat: pd.DataFrame) -> pd.Series:
    """Per-sample median Pearson correlation to all other samples."""
    corr = mat.corr(method="pearson")
    n = corr.shape[0]
    if n <= 1:
        return pd.Series(dict.fromkeys(mat.columns, np.nan))
    return corr.where(~np.eye(n, dtype=bool)).median(axis=0)


def flag_outliers(
    mat: pd.DataFrame,
    *,
    median_corr_min: float = DEFAULT_OUTLIER_POLICY["median_correlation_min"],
    batches: pd.Series | None = None,
) -> list[SampleQc]:
    """Flag samples whose median correlation to the cohort is too low."""
    med = median_correlation_matrix(mat)
    results = []
    for sid in mat.columns:
        flags = []
        is_out = False
        val = med.get(sid, np.nan)
        if np.isnan(val) or val < median_corr_min:
            is_out = True
            flags.append("low_median_correlation")
        results.append(
            SampleQc(
                sample_id=sid,
                median_correlation=float(val) if not np.isnan(val) else float("nan"),
                is_outlier=is_out,
                batch=str(batches.get(sid, "")) if batches is not None else "",
                flags=flags,
            )
        )
    return results


def pca_summary(mat: pd.DataFrame, *, n_components: int = 5) -> dict:
    """PCA on samples x features; returns variance shares + scores."""
    data = mat.T.dropna(axis=1, how="any")  # samples x features, complete cases
    if data.shape[0] < _MIN_PCA_SAMPLES:
        return {"variance_ratio": [], "n_samples": int(data.shape[0])}
    k = min(n_components, data.shape[0] - 1, data.shape[1])
    pca = PCA(n_components=k)
    scores = pca.fit_transform(data)
    return {
        "variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "n_samples": int(data.shape[0]),
        "n_features": int(data.shape[1]),
        "sample_ids": list(data.index),
        "pc_scores": {f"PC{i + 1}": dict(zip(data.index, scores[:, i].tolist(), strict=True)) for i in range(k)},
    }


def variance_attribution(mat: pd.DataFrame, factors: dict[str, pd.Series]) -> dict[str, float]:
    """Between-group variance share for each metadata factor."""
    out = {}
    for name, labels in factors.items():
        try:
            out[name] = float(batch_variance_share(mat, labels))
        except Exception as e:  # factor unusable (e.g., all-NA) -> record 0 + note
            out[name] = 0.0
            out[f"{name}__error"] = str(e)
    return out


def run_baseline(
    mat: pd.DataFrame,
    metadata: pd.DataFrame,
    options: BaselineOptions | None = None,
) -> dict:
    """Full QC baseline on a features x samples matrix.

    ``metadata`` is indexed by sample_id with columns for batch_col
    (required) and any factor columns to attribute (study, assay, tissue...).
    ``options.covariate_cols`` are preserved through ComBat (e.g. tissue);
    ``options.preserve_cols`` are recorded as never-correct-away factors.
    """
    opts = options or BaselineOptions()
    batch_col = opts.batch_col
    covariate_cols = opts.covariate_cols
    preserve_cols = opts.preserve_cols
    n_pcs = opts.n_pcs
    samples = list(mat.columns)
    meta = metadata.reindex(samples)
    if batch_col not in meta.columns:
        raise ValueError(f"metadata missing batch column {batch_col!r}")

    factor_cols = [c for c in meta.columns if c != batch_col and meta[c].notna().any()]
    factors = {c: meta[c].astype(str) for c in factor_cols}
    factors[batch_col] = meta[batch_col].astype(str)

    before_attr = variance_attribution(mat, factors)
    pca_before = pca_summary(mat, n_components=n_pcs)

    cov = None
    if covariate_cols:
        cov_parts = []
        for c in covariate_cols:
            col = meta[c]
            numeric = pd.to_numeric(col, errors="coerce")
            if numeric.notna().all():
                cov_parts.append(numeric.rename(c))
            else:
                cov_parts.append(pd.get_dummies(col.astype(str), prefix=c, drop_first=True, dtype=float))
        cov = pd.concat(cov_parts, axis=1) if cov_parts else None

    corrected: CombatResult | None = None
    after_attr: dict[str, float] = {}
    pca_after: dict = {}
    if meta[batch_col].nunique() >= _MIN_BATCHES:
        corrected = combat(mat, meta[batch_col], covariates=cov)
        after_attr = variance_attribution(corrected.adjusted, factors)
        pca_after = pca_summary(corrected.adjusted, n_components=n_pcs)

    outliers = flag_outliers(mat, batches=meta[batch_col])

    return {
        "n_samples": len(samples),
        "n_features": int(mat.shape[0]),
        "batch_col": batch_col,
        "covariates_preserved": covariate_cols or [],
        "never_correct_away": preserve_cols or [],
        "variance_share_before": before_attr,
        "variance_share_after_combat": after_attr,
        "pca_before": {k: v for k, v in pca_before.items() if k != "pc_scores"},
        "pca_after": {k: v for k, v in pca_after.items() if k != "pc_scores"},
        "outliers": [o.__dict__ for o in outliers],
        "combat_params": corrected.params if corrected else None,
        "policy": DEFAULT_OUTLIER_POLICY,
    }


def write_report(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return path
