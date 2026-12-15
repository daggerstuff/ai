"""ComBat empirical-Bayes batch correction for methylation matrices.

Parametric ComBat (Johnson, Li & Rabinovic 2007) applied per feature:
location (mean) and scale (variance) shifts per batch are shrunk toward
the global mean via method-of-moments estimates of the prior
hyperparameters. Covariates in ``design`` are preserved: their fitted
effects are regressed out before batch adjustment and added back afterwards,
so the returned matrix keeps biological signal and each feature's level.

Input convention: ``mat`` is features x samples (rows = probes/CpGs,
columns = samples), matching the beta-matrix layout used by the ingestion
modules. Works on beta or M-values; M-values are recommended.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class CombatError(ValueError):
    pass


_MIN_BATCHES = 2
_MIN_SAMPLES_PER_BATCH = 2


@dataclass
class CombatResult:
    adjusted: pd.DataFrame  # features x samples, batch-corrected
    batches: pd.Series  # sample -> batch label
    params: dict = field(default_factory=dict)
    excluded_features: list[str] = field(default_factory=list)


def _design_matrix(covariates: pd.DataFrame | None, index: pd.Index) -> np.ndarray:
    """Intercept + covariate columns aligned to samples (columns of mat)."""
    n = len(index)
    if covariates is None or covariates.empty:
        return np.ones((n, 1))
    cov = covariates.reindex(index)
    if cov.isna().any().any():
        raise CombatError("covariates have missing values for some samples")
    # numeric covariates only; categorical must be one-hot encoded upstream
    vals = cov.apply(pd.to_numeric, errors="coerce")
    if vals.isna().any().any():
        raise CombatError("covariates must be numeric; one-hot encode categoricals upstream")
    return np.column_stack([np.ones(n), vals.to_numpy(dtype=float)])


def _eb_shrinkage(batch_means: np.ndarray, batch_vars: np.ndarray, n_per_batch: np.ndarray) -> tuple[float, float]:
    """Method-of-moments estimates of prior mean/variance for batch effects.

    Returns (prior_mean_of_effects, prior_variance_of_effects).
    """
    w = n_per_batch / n_per_batch.sum()
    grand = np.sum(w * batch_means)
    # weighted variance of batch means minus expected sampling variance
    var_of_means = np.sum(w * (batch_means - grand) ** 2)
    mean_sampling_var = np.sum(w * batch_vars / n_per_batch)
    prior_var = max(var_of_means - mean_sampling_var, 1e-8)
    return float(grand), float(prior_var)


def combat(
    mat: pd.DataFrame,
    batches: pd.Series,
    *,
    covariates: pd.DataFrame | None = None,
    mean_only: bool = False,
) -> CombatResult:
    """Run parametric ComBat location(+scale) adjustment.

    Parameters
    ----------
    mat : features x samples DataFrame (beta or M-values).
    batches : Series indexed like mat.columns with batch labels.
    covariates : optional samples x covariates frame (numeric only);
        preserved through correction.
    mean_only : if True, adjust location only (no variance shrinkage).
    """
    if not mat.index.is_unique:
        raise CombatError("mat has duplicate feature indices")
    batches = batches.reindex(mat.columns)
    if batches.isna().any():
        raise CombatError("batches has missing labels for some samples")
    batch_labels = pd.Categorical(batches)
    if len(batch_labels.categories) < _MIN_BATCHES:
        raise CombatError("need at least two batches to correct")
    b_idx = batch_labels.codes  # 0..n_batches-1 per sample
    n_batches = len(batch_labels.categories)
    n = mat.shape[1]

    design = _design_matrix(covariates, mat.columns)
    # residualize mat on design (covariates + intercept); the fitted part is
    # added back after batch adjustment so covariate effects survive
    beta_hat, *_ = np.linalg.lstsq(design, mat.to_numpy().T, rcond=None)
    fitted = (design @ beta_hat).T  # features x samples
    resid = (mat.to_numpy().T - design @ beta_hat).T  # features x samples

    out = np.empty_like(resid)
    excluded: list[str] = []
    feature_names = list(mat.index)

    counts = np.array([np.sum(b_idx == b) for b in range(n_batches)], dtype=float)
    if np.any(counts < _MIN_SAMPLES_PER_BATCH):
        small = [str(batch_labels.categories[b]) for b in range(n_batches) if counts[b] < _MIN_SAMPLES_PER_BATCH]
        raise CombatError(f"batch(es) {small} have fewer than {_MIN_SAMPLES_PER_BATCH} samples")

    for j in range(len(feature_names)):
        y = resid[j]
        batch_means = np.array([y[b_idx == b].mean() for b in range(n_batches)])
        batch_vars = np.array([y[b_idx == b].var(ddof=1) for b in range(n_batches)])

        # a feature that is constant within any batch has no within-batch
        # variance to shrink: its posterior is undefined, so leave it
        # unadjusted and record it instead of emitting NaNs
        if not np.all(np.isfinite(batch_vars)) or np.any(batch_vars <= 0):
            excluded.append(str(feature_names[j]))
            out[j] = y
            continue

        grand_mean, prior_var = _eb_shrinkage(batch_means, batch_vars, counts)
        # posterior batch effects: normal-normal update of batch means
        # toward the grand mean; sampling variance of each mean is
        # batch_vars / count
        samp_var = batch_vars / counts
        post_mean = (batch_means / samp_var + grand_mean / prior_var) / (1 / samp_var + 1 / prior_var)
        # location-adjusted values (EB-shrunk batch effects removed)
        adj_loc = y - (post_mean[b_idx] - grand_mean)

        if mean_only:
            out[j] = adj_loc
            continue

        # scale adjustment: shrink batch variances toward grand variance,
        # then rescale each batch's residuals to the grand variance
        grand_var = float(np.var(y, ddof=1))
        w = counts / counts.sum()
        var_of_vars = np.sum(w * (batch_vars - grand_var) ** 2)
        samp_var_of_vars = np.sum(w * 2 * batch_vars**2 / np.maximum(counts - 1, 1))
        prior_var_var = max(var_of_vars - samp_var_of_vars, 1e-10)
        post_var_scale = prior_var_var + 2 * batch_vars**2 / np.maximum(counts - 1, 1)
        post_scale = (batch_vars / post_var_scale + grand_var / prior_var_var) / (
            1 / post_var_scale + 1 / prior_var_var
        )
        out[j] = grand_mean + (adj_loc - grand_mean) * np.sqrt(grand_var / np.maximum(post_scale[b_idx], 1e-8))

    adjusted = pd.DataFrame(out + fitted, index=feature_names, columns=mat.columns)
    return CombatResult(
        adjusted=adjusted,
        batches=batches,
        params={
            "n_features": mat.shape[0],
            "n_samples": n,
            "n_batches": n_batches,
            "batch_labels": list(batch_labels.categories),
            "mean_only": mean_only,
            "covariates": list(covariates.columns) if covariates is not None else [],
        },
        excluded_features=excluded,
    )


def batch_variance_share(mat: pd.DataFrame, labels: pd.Series, *, n_top: int = 5000) -> float:
    """Fraction of total variance attributable to batch grouping.

    Computed on the ``n_top`` most variable features: between-group SS /
    total SS, summed across features. ``mat`` is features x samples;
    ``labels`` is indexed like ``mat.columns``.
    """
    labels = labels.reindex(mat.columns)
    if labels.isna().any():
        raise CombatError("labels has missing values for some samples")
    frame = mat.T  # samples x features
    variances = frame.var(axis=0)
    top = variances.nlargest(min(n_top, len(variances))).index
    sub = frame[top]
    groups = labels.loc[sub.index]
    grand = sub.mean()
    total_ss = float(((sub - grand) ** 2).sum().sum())
    if total_ss == 0:
        return 0.0
    means = sub.groupby(groups).mean()
    counts = groups.value_counts().astype(float)
    between_ss = float(((means.sub(grand)) ** 2).mul(counts, axis=0).sum().sum())
    return between_ss / total_ss
