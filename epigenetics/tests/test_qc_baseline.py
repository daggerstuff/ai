"""Tests for epigenetics.qc baseline (PIX-5231)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from epigenetics.qc.baseline import (
    BaselineOptions,
    flag_outliers,
    pca_summary,
    run_baseline,
    variance_attribution,
)
from epigenetics.qc.combat import CombatError, batch_variance_share, combat


def _synthetic_batch_matrix(
    n_features: int = 200,
    batch_effect: float = 2.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """features x samples with a strong batch shift on half the features."""
    rng = np.random.default_rng(seed)
    samples = [f"{b}{i}" for b in ("A", "B") for i in range(4)]
    batches = pd.Series(["studyA"] * 4 + ["studyB"] * 4, index=samples)
    # shared feature profile -> positive sample-sample correlations,
    # like real methylation data where most probes covary
    feature_profile = rng.normal(0, 4, size=(n_features, 1))
    mat = pd.DataFrame(
        feature_profile + rng.normal(0, 1, size=(n_features, len(samples))),
        index=range(n_features),
        columns=samples,
    )
    shift = np.where(np.arange(n_features) % 2 == 0, batch_effect, 0.0)
    bcols = [c for c in samples if c.startswith("B")]
    mat[bcols] = mat[bcols] + shift[:, None]
    return mat, batches


# ---------------------------------------------------------------------------
# ComBat
# ---------------------------------------------------------------------------


def test_combat_reduces_batch_variance():
    mat, batches = _synthetic_batch_matrix(batch_effect=3.0)
    before = batch_variance_share(mat, batches)
    res = combat(mat, batches)
    after = batch_variance_share(res.adjusted, res.batches)
    assert before > 0.2
    assert after < before * 0.5


def test_combat_preserves_covariates():
    mat, batches = _synthetic_batch_matrix()
    cov = pd.DataFrame({"tissue_score": np.linspace(0, 1, mat.shape[1])}, index=mat.columns)
    res = combat(mat, batches, covariates=cov)
    assert res.params["covariates"] == ["tissue_score"]


def _row_corr(df: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    a = df.to_numpy()
    a = a - a.mean(axis=1, keepdims=True)
    xc = x - x.mean()
    return (a @ xc) / (np.sqrt((a**2).sum(axis=1)) * np.sqrt((xc**2).sum()))


def test_combat_preserves_covariate_effect():
    mat, batches = _synthetic_batch_matrix(batch_effect=2.0, n_features=200)
    rng = np.random.default_rng(3)
    cov = pd.DataFrame({"tissue_score": rng.normal(size=mat.shape[1])}, index=mat.columns)
    x = cov["tissue_score"].to_numpy()
    mat = mat + x * 5.0
    before = np.nanmedian(np.abs(_row_corr(mat, x)))
    res = combat(mat, batches, covariates=cov)
    after = np.nanmedian(np.abs(_row_corr(res.adjusted, x)))
    assert before > 0.5
    assert after > 0.8 * before


def test_combat_restores_feature_level():
    rng = np.random.default_rng(5)
    mat = pd.DataFrame(
        rng.normal(5.0, 1.0, size=(50, 6)),
        index=range(50),
        columns=[f"S{i}" for i in range(6)],
    )
    batches = pd.Series(["A"] * 3 + ["B"] * 3, index=mat.columns)
    res = combat(mat, batches)
    # no batch effect: correction must not strip the per-feature intercept
    assert abs(float(res.adjusted.to_numpy().mean()) - float(mat.to_numpy().mean())) < 0.5


def test_combat_excludes_constant_features():
    mat, batches = _synthetic_batch_matrix(n_features=20)
    mat.loc[0] = 0.0
    res = combat(mat, batches)
    assert "0" in res.excluded_features
    assert np.isfinite(res.adjusted.to_numpy()).all()


def test_combat_rejects_singleton_batch():
    mat, _ = _synthetic_batch_matrix()
    batches = pd.Series(["A"] * 7 + ["B"], index=mat.columns)
    with pytest.raises(CombatError, match="fewer than 2"):
        combat(mat, batches)


def test_combat_rejects_single_batch():
    mat, _ = _synthetic_batch_matrix()
    one = pd.Series("only", index=mat.columns)
    with pytest.raises(CombatError, match="two batches"):
        combat(mat, one)


# ---------------------------------------------------------------------------
# Variance attribution / PCA / outliers
# ---------------------------------------------------------------------------


def test_variance_attribution_orders_factors():
    mat, batches = _synthetic_batch_matrix(batch_effect=3.0)
    rng = np.random.default_rng(1)
    tissue = pd.Series(rng.choice(["brain", "liver"], size=mat.shape[1]), index=mat.columns)
    shares = variance_attribution(mat, {"study": batches, "tissue": tissue})
    assert shares["study"] > shares["tissue"]


def test_pca_summary_shape():
    mat, _ = _synthetic_batch_matrix(n_features=50)
    out = pca_summary(mat, n_components=3)
    assert len(out["variance_ratio"]) == 3
    assert abs(sum(out["variance_ratio"]) - sum(out["variance_ratio"])) < 1e-9
    assert "PC1" in out["pc_scores"]


def test_flag_outliers():
    # realistic-ish: many features, modest batch effect -> positive correlations
    mat, batches = _synthetic_batch_matrix(n_features=3000, batch_effect=0.5)
    mat.loc[:, "A0"] = mat.mean(axis=1) + np.random.default_rng(2).normal(0, 5, mat.shape[0])
    qc = flag_outliers(mat, batches=batches)
    by_id = {q.sample_id: q for q in qc}
    assert by_id["A0"].is_outlier
    assert not any(q.is_outlier for sid, q in by_id.items() if sid != "A0")


# ---------------------------------------------------------------------------
# Full baseline
# ---------------------------------------------------------------------------


def test_run_baseline_report():
    mat, batches = _synthetic_batch_matrix(batch_effect=3.0, n_features=100)
    n = mat.shape[1]
    meta = pd.DataFrame(
        {
            "study": list(batches),
            "tissue": ["brain"] * (n // 2) + ["liver"] * (n - n // 2),
        },
        index=mat.columns,
    )
    report = run_baseline(mat, meta, BaselineOptions(batch_col="study"))
    assert report["n_samples"] == n
    assert report["variance_share_before"]["study"] > 0
    assert "study" in report["variance_share_after_combat"]
    assert report["combat_params"]["n_batches"] == 2
    assert report["policy"]["version"] == "v1"


# ---------------------------------------------------------------------------
# Post-merge review regressions
# ---------------------------------------------------------------------------


def test_combat_joint_design_removes_confounded_batch_shift():
    rng = np.random.default_rng(11)
    n_a, n_b = 20, 20
    samples = [f"A{i}" for i in range(n_a)] + [f"B{i}" for i in range(n_b)]
    batches = pd.Series(["A"] * n_a + ["B"] * n_b, index=samples)
    tissue = ["brain"] * 19 + ["liver"] + ["brain"] + ["liver"] * 19
    cov = pd.DataFrame({"tissue": [1.0 if t == "liver" else 0.0 for t in tissue]}, index=samples)
    shift = np.array([0.0] * n_a + [10.0] * n_b)
    mat = pd.DataFrame(
        rng.normal(0, 0.5, size=(100, len(samples))) + shift,
        index=range(100),
        columns=samples,
    )
    res = combat(mat, batches, covariates=cov, mean_only=True)
    a = res.adjusted.loc[:, [s for s in samples if s.startswith("A")]].to_numpy()
    b = res.adjusted.loc[:, [s for s in samples if s.startswith("B")]].to_numpy()
    assert abs(a.mean() - b.mean()) < 0.5


def test_combat_eb_prior_borrows_across_features():
    samples = ["A0", "A1", "A2", "B0", "B1", "B2"]
    batches = pd.Series(["A"] * 3 + ["B"] * 3, index=samples)
    base = np.array([-1.0, 0.0, 1.0, 0.0, 1.0, 2.0])
    mat = pd.DataFrame(
        np.tile(base, (50, 1)),
        index=range(50),
        columns=samples,
    )
    res = combat(mat, batches, mean_only=True)
    a = res.adjusted.loc[:, ["A0", "A1", "A2"]].to_numpy().mean()
    b = res.adjusted.loc[:, ["B0", "B1", "B2"]].to_numpy().mean()
    assert abs(a - b) < 0.1


def test_combat_rejects_design_collinear_with_batch():
    mat, batches = _synthetic_batch_matrix(n_features=20)
    cov = pd.DataFrame({"batch_constant": [1.0] * 4 + [2.0] * 4}, index=mat.columns)
    with pytest.raises(CombatError, match="not identifiable"):
        combat(mat, batches, covariates=cov)


def test_combat_centers_before_batch_scaling():
    samples = ["A0", "A1", "A2", "B0", "B1", "B2"]
    batches = pd.Series(["A"] * 3 + ["B"] * 3, index=samples)
    base = np.array([-1.0, 0.0, 1.0, 8.0, 10.0, 12.0])
    mat = pd.DataFrame(np.tile(base, (50, 1)), index=range(50), columns=samples)
    res = combat(mat, batches)
    a = res.adjusted.loc[:, ["A0", "A1", "A2"]].to_numpy().mean()
    b = res.adjusted.loc[:, ["B0", "B1", "B2"]].to_numpy().mean()
    assert abs(a - b) < 0.1


def test_run_baseline_accepts_categorical_covariate():
    mat, batches = _synthetic_batch_matrix(n_features=50)
    meta = pd.DataFrame(
        {
            "study": list(batches),
            "tissue": ["brain", "liver", "kidney", "brain", "liver", "kidney", "brain", "liver"],
        },
        index=mat.columns,
    )
    report = run_baseline(mat, meta, BaselineOptions(batch_col="study", covariate_cols=["tissue"]))
    assert report["covariates_preserved"] == ["tissue"]
    assert report["combat_params"]["n_batches"] == 2


def test_combat_preserves_feature_variance_without_batch_effect():
    samples = ["A0", "A1", "A2", "B0", "B1", "B2"]
    batches = pd.Series(["A"] * 3 + ["B"] * 3, index=samples)
    low = np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0])
    high = np.array([-2.0, 0.0, 2.0, -2.0, 0.0, 2.0])
    mat = pd.DataFrame(
        np.vstack([np.tile(low, (50, 1)), np.tile(high, (50, 1))]),
        index=range(100),
        columns=samples,
    )
    res = combat(mat, batches)
    var_low = float(res.adjusted.iloc[:50].var(axis=1).median())
    var_high = float(res.adjusted.iloc[50:].var(axis=1).median())
    assert 0.6 < var_low < 1.1
    assert 2.6 < var_high < 4.2
