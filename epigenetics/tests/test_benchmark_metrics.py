"""Tests for the benchmark task suite contract (PIX-5234)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from epigenetics.benchmark import metrics

TASK_SUITE = Path(__file__).resolve().parents[1] / "benchmark" / "task_suite.yaml"


def _suite() -> dict:
    return yaml.safe_load(TASK_SUITE.read_text())


def test_task_suite_schema():
    suite = _suite()
    assert suite["version"] == 1
    tasks = suite["tasks"]
    assert {t["id"] for t in tasks} == {
        "methylation_prediction",
        "dmr_detection",
        "deconvolution",
        "age_prediction",
        "imputation",
        "perturbation_response",
    }
    for task in tasks:
        for field in ("input", "target", "metrics", "pass_bar", "biological_meaning"):
            assert task.get(field), f"{task['id']} missing {field}"
        assert task["pass_bar"], f"{task['id']} has empty pass_bar"


def test_every_metric_impl_resolves():
    suite = _suite()
    for task in suite["tasks"]:
        for m in task["metrics"]:
            impl = m["impl"]
            # impl may be "fn" or "module.attr" (e.g. age_metrics.mae)
            fn = metrics
            for part in impl.split("."):
                fn = getattr(fn, part)
            assert callable(fn), f"{task['id']}.{m['name']} -> {impl} not callable"


def test_mae_pearson_and_stratification():
    rng = np.random.default_rng(0)
    y_true = rng.uniform(0, 1, 400)
    y_pred = np.clip(y_true + rng.normal(0, 0.05, 400), 0, 1)
    classes = np.array(["island"] * 100 + ["shore"] * 100 + ["shelf"] * 100 + ["open_sea"] * 100)
    out = metrics.stratified_mae_r(y_true, y_pred, classes)
    assert out["__all__"]["mae"] == pytest.approx(metrics.mae(y_true, y_pred))
    assert out["island"]["n"] == 100
    assert out["open_sea"]["pearson_r"] > 0.9
    # constant predictions -> nan r, not crash
    assert np.isnan(metrics.pearson_r(y_true, np.full_like(y_true, 0.5)))


def test_dmr_metrics_and_fdr_calibration():
    rng = np.random.default_rng(1)
    y = np.concatenate([np.ones(50), np.zeros(950)]).astype(bool)
    score = np.concatenate([rng.uniform(0.6, 1.0, 50), rng.uniform(0, 0.5, 950)])
    assert metrics.auprc(y, score) > 0.8
    cal = metrics.fdr_calibration(y, score)
    # at high threshold, empirical FDR should be near zero
    high_t = cal["thresholds"].index(max(cal["thresholds"]))
    assert cal["empirical_fdr"][high_t] <= cal["nominal_fdr"][high_t] + 0.2


def test_deconvolution_rmse():
    rng = np.random.default_rng(2)
    true = pd.DataFrame(rng.dirichlet([1, 1, 1], size=20), columns=["a", "b", "c"])
    pred = true + rng.normal(0, 0.02, true.shape)
    pred = pred.clip(lower=0)
    out = metrics.per_celltype_rmse(true, pred, pd.Series(["a", "b", "c"]))
    assert out["__overall__"] < 0.05
    assert set(out) == {"a", "b", "c", "__overall__"}


def test_age_metrics_detects_compression():
    rng = np.random.default_rng(3)
    age = rng.uniform(0, 90, 200)
    # good clock: pred = age + noise
    good = metrics.age_metrics(age, age + rng.normal(0, 3, 200))
    assert good["mae"] < 4
    assert abs(good["error_age_slope"]) < 0.1
    # compressed clock: pred shrunk toward mean -> negative slope
    bad = metrics.age_metrics(age, 40 + 0.5 * (age - 40) + rng.normal(0, 3, 200))
    assert bad["error_age_slope"] < -0.3


def test_age_metrics_constant_age_reports_undefined_regression():
    # a cohort that shares one age has no defined slope or correlation
    out = metrics.age_metrics(np.array([40.0, 40.0, 40.0]), np.array([41.0, 39.0, 42.0]))
    assert out["mae"] == pytest.approx(4 / 3)
    assert np.isnan(out["error_age_slope"])
    assert np.isnan(out["pearson_r"])


def test_imputation_mae_scores_each_levels_own_predictions():
    rng = np.random.default_rng(4)
    y_true = rng.uniform(0, 1, (30, 500))
    perfect = y_true.copy()
    noisy = np.clip(y_true + rng.normal(0, 0.03, y_true.shape), 0, 1)
    mask10 = np.zeros(y_true.shape, dtype=bool)
    mask10[:, :50] = True
    mask30 = np.zeros(y_true.shape, dtype=bool)
    mask30[:, :150] = True
    out = metrics.imputation_mae(y_true, {0.10: (perfect, mask10), 0.30: (noisy, mask30)})
    assert set(out) == {"mae_at_10pct", "mae_at_30pct"}
    # each level is scored on the predictions made under its own mask
    assert out["mae_at_10pct"] == pytest.approx(0.0)
    assert 0 < out["mae_at_30pct"] < 0.2
    # a subset of levels is honoured, in the order requested
    only = metrics.imputation_mae(y_true, {0.10: (perfect, mask10), 0.30: (noisy, mask30)}, levels=(0.30,))
    assert list(only) == ["mae_at_30pct"]


def test_delta_mae_keeps_signed_errors():
    y_true = np.array([-0.2, 0.3])
    y_pred = np.zeros(2)
    assert metrics.delta_mae(y_true, y_pred) == pytest.approx(0.25)
    assert metrics.mae(y_true, y_pred) == pytest.approx(0.15)


def test_sign_accuracy_skips_near_zero_targets():
    y_true = np.array([-0.01, -0.2])
    y_pred = np.array([0.01, -0.1])
    assert metrics.sign_accuracy(y_true, y_pred) == pytest.approx(1.0)
