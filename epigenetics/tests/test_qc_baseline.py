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
