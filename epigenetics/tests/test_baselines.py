"""Tests for classical baselines (PIX-5236)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from epigenetics.benchmark import metrics
from epigenetics.benchmark.baselines import (
    BASELINES,
    BaselineError,
    DistanceDecayBaseline,
    FeatureRidgeBaseline,
    GlobalMeanBaseline,
    PerCpGMeanBaseline,
    SampleKNNBaseline,
)


def _beta(n_features=60, n_samples=8, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # correlated structure: shared feature profile + sample offsets
    profile = rng.uniform(0.2, 0.8, (n_features, 1))
    offsets = rng.normal(0, 0.05, (1, n_samples))
    vals = np.clip(profile + offsets + rng.normal(0, 0.02, (n_features, n_samples)), 0, 1)
    return pd.DataFrame(vals, index=[f"cg{i}" for i in range(n_features)], columns=[f"s{i}" for i in range(n_samples)])


def test_global_mean_shape_and_value():
    beta = _beta()
    pred = GlobalMeanBaseline().fit(beta).predict()
    assert pred.shape == beta.shape
    assert np.allclose(pred.to_numpy(), beta.to_numpy().mean())


def test_per_cpg_mean_profile():
    beta = _beta()
    pred = PerCpGMeanBaseline().fit(beta).predict(sample_columns=["t1", "t2"])
    assert list(pred.columns) == ["t1", "t2"]
    np.testing.assert_allclose(pred["t1"].to_numpy(), beta.mean(axis=1).to_numpy())


def test_sample_knn_beats_mean_on_structured_data():
    rng = np.random.default_rng(1)
    # two sample clusters with distinct methylation programs
    n_feat = 200
    prog_a = rng.uniform(0.1, 0.4, (n_feat, 1))
    prog_b = rng.uniform(0.6, 0.9, (n_feat, 1))
    train = pd.concat(
        [
            pd.DataFrame(np.clip(prog_a + rng.normal(0, 0.01, (n_feat, 4)), 0, 1), columns=["a0", "a1", "a2", "a3"]),
            pd.DataFrame(np.clip(prog_b + rng.normal(0, 0.01, (n_feat, 4)), 0, 1), columns=["b0", "b1", "b2", "b3"]),
        ],
        axis=1,
    )
    train.index = [f"cg{i}" for i in range(n_feat)]
    query = pd.DataFrame(
        np.clip(prog_a + rng.normal(0, 0.01, (n_feat, 2)), 0, 1),
        index=train.index,
        columns=["q0", "q1"],
    )
    pred = SampleKNNBaseline(k=2).fit(train).predict(query)
    mae_knn = metrics.mae(query.to_numpy(), pred.to_numpy())
    mean_pred = PerCpGMeanBaseline().fit(train).predict(sample_columns=["q0", "q1"])
    mae_mean = metrics.mae(query.to_numpy(), mean_pred.to_numpy())
    assert mae_knn < mae_mean


def test_feature_ridge_requires_and_uses_site_features():
    beta = _beta()
    feats = pd.DataFrame(
        np.random.default_rng(2).normal(size=(len(beta.index), 5)),
        index=beta.index,
        columns=["gc", "cpg_density", "tss_dist", "rep", "phast"],
    )
    with pytest.raises(BaselineError, match="site_features"):
        FeatureRidgeBaseline().fit(beta)
    model = FeatureRidgeBaseline(alpha=1.0).fit(beta, site_features=feats)
    pred = model.predict_sites(list(beta.index))
    assert pred.shape == beta.shape


def test_distance_decay_recovers_exponential():
    rng = np.random.default_rng(3)
    d = np.linspace(1000, 1_000_000, 5000)
    s = 2.0 * np.exp(-d / 50_000) + 0.1 + rng.normal(0, 0.01, len(d))
    params = DistanceDecayBaseline().fit_decay(d, s)
    assert params["L"] == pytest.approx(50_000, rel=0.5)
    pred = DistanceDecayBaseline().predict_decay(params, np.array([50_000.0]))
    assert pred[0] == pytest.approx(2.0 * np.exp(-1) + 0.1, abs=0.2)


def test_baselines_registry_complete():
    assert set(BASELINES) == {
        "global_mean",
        "per_cpg_mean",
        "sample_knn",
        "feature_ridge",
        "distance_decay",
    }
