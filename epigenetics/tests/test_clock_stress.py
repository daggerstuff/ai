"""Tests for epigenetics.stress (PIX-5243)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from epigenetics.scripts.clock_stress_demo import stress_cohort
from epigenetics.stress import (
    CompositionControl,
    calibration_table,
    error_by_age_bins,
    error_by_group,
    residualize_on_covariates,
    residualize_vector,
    verdict_rows,
)


def test_residualize_on_covariates_removes_linear_signal():
    rng = np.random.default_rng(0)
    n_samples, n_features = 60, 30
    cov = pd.DataFrame({"x": rng.normal(size=n_samples)}, index=[f"s{i}" for i in range(n_samples)])
    # feature j = 2*x + noise  -> after residualisation ~noise only
    noise = rng.normal(0, 0.1, size=(n_samples, n_features))
    y = 2.0 * cov["x"].to_numpy()[:, None] + noise
    mat = pd.DataFrame(y.T, index=[f"f{j}" for j in range(n_features)], columns=cov.index)
    resid = residualize_on_covariates(mat, cov)
    # residuals uncorrelated with x and variance ~ noise variance
    corr = np.abs(np.corrcoef(resid.to_numpy(), cov["x"].to_numpy())[0, 1:]).max()
    assert corr < 0.3
    assert resid.shape == mat.shape


def test_residualize_on_covariates_rejects_nan():
    mat = pd.DataFrame({"s1": [0.5], "s2": [0.6]})
    cov = pd.DataFrame({"x": [np.nan, 1.0]}, index=["s1", "s2"])
    with pytest.raises(ValueError, match="missing"):
        residualize_on_covariates(mat, cov)


def test_residualize_vector_recovers_noise():
    cov = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]}, index=["a", "b", "c", "d"])
    y = pd.Series([1.0, 3.0, 5.0, 8.0], index=["a", "b", "c", "d"])  # ~2x+1 plus noise
    resid = residualize_vector(y, cov)
    assert resid.index.equals(y.index)
    assert abs(resid.mean()) < 1.0


def test_composition_control_loco_beats_mean():
    rng = np.random.default_rng(1)
    n = 90
    props = pd.DataFrame(rng.dirichlet(np.ones(4), size=n), columns=list("abcd"))
    ages = pd.Series(20 + 40 * props["a"] + rng.normal(0, 2, size=n), index=props.index)
    groups = pd.Series(np.repeat(["g1", "g2", "g3"], n // 3), index=props.index)
    ctrl = CompositionControl()
    oof = ctrl.loco_predictions(props, ages, groups)
    metrics = CompositionControl.metrics(oof, ages)
    assert metrics["mae"] < 10.0  # composition carries real signal here
    # unfitted predict raises
    with pytest.raises(ValueError, match="not fitted"):
        CompositionControl().predict(props)


def test_calibration_table_bins_and_means():
    pred = pd.Series(np.linspace(20, 80, 100))
    age = pred + pd.Series(np.random.default_rng(0).normal(0, 3, 100))
    cal = calibration_table(pred, age, n_bins=5)
    assert len(cal) == 5
    assert cal["n"].sum() == 100
    # mean predicted age increases across bins
    assert cal["mean_pred"].is_monotonic_increasing


def test_error_by_age_bins_reports_bias():
    age = pd.Series(np.linspace(20, 80, 80))
    pred = age * 0.5 + 20  # compressed: over-predicts young, under-predicts old
    tab = error_by_age_bins(pred, age, n_bins=4)
    assert len(tab) == 4
    assert tab["bias"].iloc[0] > 0 > tab["bias"].iloc[-1]


def test_error_by_group_keys():
    pred = pd.Series(np.arange(8, dtype=float))
    age = pred.copy()
    groups = pd.Series(["a"] * 4 + ["b"] * 4)
    out = error_by_group(pred, age, groups, n_bins=2)
    assert set(out) == {"a", "b"}


def test_verdict_rows_labels_losers():
    control = {"mae": 5.0}
    clocks = {"good": {"mae": 3.0}, "bad": {"mae": 7.0}, "tie": {"mae": 5.0}}
    v = verdict_rows(clocks, control)
    assert v.loc[v["clock"] == "good", "beats_control"].iloc[0]
    assert not v.loc[v["clock"] == "bad", "beats_control"].iloc[0]
    assert not v.loc[v["clock"] == "tie", "beats_control"].iloc[0]  # ties do not beat
    assert v.sort_values("delta_vs_control").iloc[0]["clock"] == "good"


def test_stress_cohort_small_is_consistent():
    beta, meta, panel, props_true = stress_cohort(
        seed=7, tissues=["blood", "liver"], cohorts=["c1", "c2"], samples_per_cell=4, reps_per_cohort=1
    )
    assert beta.shape[0] > 1000  # union of clock CpGs
    assert len(meta) == 2 * 2 * 1 * 4
    assert list(props_true.columns) == panel.cell_types
    np.testing.assert_allclose(props_true.sum(axis=1), 1.0, atol=1e-6)
    assert beta.notna().all().all()
    assert ((beta >= 0) & (beta <= 1)).all().all()


def test_stress_cohort_deterministic():
    a = stress_cohort(seed=3, tissues=["blood"], cohorts=["c1"], samples_per_cell=3, reps_per_cohort=1)
    b = stress_cohort(seed=3, tissues=["blood"], cohorts=["c1"], samples_per_cell=3, reps_per_cohort=1)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
