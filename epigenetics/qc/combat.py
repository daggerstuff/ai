"""ComBat empirical-Bayes batch correction for methylation matrices.

Parametric ComBat (Johnson, Li & Rabinovic 2007) applied per feature: location
(mean) and scale (variance) shifts per batch are shrunk toward priors estimated
across features within each batch. Biological coefficients are estimated jointly
with batch indicators, so a covariate confounded with batch is not mistaken for
batch signal, and the biological fit is added back after adjustment.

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


def _feature_var(a: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Variance across features (axis 0); zeros when there are too few rows."""
    if a.shape[0] <= ddof:
        return np.zeros(a.shape[1], dtype=float)
    return a.var(axis=0, ddof=ddof)


def _eb_adjust(
    resid: np.ndarray,
    b_idx: np.ndarray,
    counts: np.ndarray,
    *,
    mean_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature posterior batch effects with per-batch priors across features."""
    n_batches = len(counts)
    batch_means = np.column_stack([resid[:, b_idx == b].mean(axis=1) for b in range(n_batches)])
    batch_vars = np.column_stack([resid[:, b_idx == b].var(axis=1, ddof=1) for b in range(n_batches)])
    grand_mean = (batch_means * counts).sum(axis=1) / counts.sum()
    gamma_hat = batch_means - grand_mean[:, None]
    delta_hat = batch_vars
    valid = np.all(np.isfinite(delta_hat), axis=1) & np.all(delta_hat > 0, axis=1)
    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.ones_like(delta_hat)
    if valid.any():
        gv = gamma_hat[valid]
        dv = delta_hat[valid]
        # per-batch priors across features (method of moments)
        gamma_bar = gv.mean(axis=0)
        tau2 = np.maximum(_feature_var(gv) - (dv / counts).mean(axis=0), 1e-8)
        samp_var = dv / counts
        gamma_star[valid] = (tau2 * gv + samp_var * gamma_bar) / (tau2 + samp_var)
        if not mean_only:
            log_d = np.log(dv)
            lambda_bar = log_d.mean(axis=0)
            theta2 = np.maximum(_feature_var(log_d) - (2.0 / counts), 1e-10)
            delta_star[valid] = np.exp((theta2 * log_d + (2.0 / counts) * lambda_bar) / (theta2 + 2.0 / counts))
    return gamma_star, delta_star, valid, delta_hat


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
        preserved through correction. Coefficients are estimated jointly
        with batch indicators, and a design in which a covariate is
        collinear with batch is rejected rather than silently absorbed.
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
    # joint design: biological terms + batch indicators, so covariate effects
    # are estimated within batch instead of absorbing the batch shift
    dummies = pd.get_dummies(pd.Series(b_idx, index=mat.columns), drop_first=True, dtype=float)
    design_joint = np.column_stack([design, dummies.to_numpy()])
    if np.linalg.matrix_rank(design_joint) < design_joint.shape[1]:
        raise CombatError("design is not identifiable: covariates are collinear with batch")

    y = mat.to_numpy().T  # samples x features
    beta_joint, *_ = np.linalg.lstsq(design_joint, y, rcond=None)
    fitted_bio = design @ beta_joint[: design.shape[1]]  # samples x features
    resid = (y - fitted_bio).T  # features x samples, batch effects retained
    bio = fitted_bio.T  # features x samples

    counts = np.array([np.sum(b_idx == b) for b in range(n_batches)], dtype=float)
    if np.any(counts < _MIN_SAMPLES_PER_BATCH):
        small = [str(batch_labels.categories[b]) for b in range(n_batches) if counts[b] < _MIN_SAMPLES_PER_BATCH]
        raise CombatError(f"batch(es) {small} have fewer than {_MIN_SAMPLES_PER_BATCH} samples")

    feature_names = list(mat.index)
    # standardize each feature by its pooled within-batch SD so the scale priors
    # are dimensionless; features with different intrinsic variances otherwise
    # get their variance distorted by a common prior
    raw_vars = np.column_stack([resid[:, b_idx == b].var(axis=1, ddof=1) for b in range(n_batches)])
    pooled = (raw_vars * (counts - 1)).sum(axis=1) / (n - n_batches)
    usable = np.isfinite(pooled) & (pooled > 0)
    feature_sd = np.where(usable, np.sqrt(np.maximum(pooled, 0.0)), 1.0)
    z = resid / feature_sd[:, None]

    gamma_star, delta_star, valid, _ = _eb_adjust(z, b_idx, counts, mean_only=mean_only)
    excluded = [str(feature_names[j]) for j in np.nonzero(~valid)[0]]

    # center before per-batch scaling and restore afterwards: gamma_star sums to
    # zero across batches, so an uncorrected grand mean would be multiplied by
    # different batch scales and reintroduce a location difference
    grand_z = z.mean(axis=1)
    corrected = (z - grand_z[:, None]) - gamma_star[:, b_idx]
    if not mean_only:
        corrected = corrected / np.sqrt(delta_star[:, b_idx])
    corrected = (corrected + grand_z[:, None]) * feature_sd[:, None]

    adjusted = pd.DataFrame(corrected + bio, index=feature_names, columns=mat.columns)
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
            "n_excluded_features": len(excluded),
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
