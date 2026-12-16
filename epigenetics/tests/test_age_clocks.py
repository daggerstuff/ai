"""Tests for epigenetic age clock reimplementations (PIX-5237)."""

import numpy as np
import pandas as pd
import pytest

from epigenetics.clocks import ClockEvalOptions, anti_trafo, load_clock
from epigenetics.clocks.evaluate import (
    batch_shift_experiment,
    evaluate_clock,
    score_all,
    stratified_evaluation,
)


def test_all_clocks_load_with_expected_sizes():
    expected = {"horvath2013": 353, "hannum2013": 71, "phenoage2018": 513, "grimage2019": 1030}
    for name, n in expected.items():
        clock = load_clock(name)
        assert clock.n_cpgs == n, name
        assert clock.intercept != 0 or name == "hannum2013"


def test_unknown_clock_rejected():
    with pytest.raises(KeyError):
        load_clock("not_a_clock")


def test_horvath_covariates_absent():
    assert load_clock("horvath2013").covariate_coefs == {}
    grimage = load_clock("grimage2019")
    assert set(grimage.covariate_coefs) == {"age", "female"}


def test_anti_trafo_roundtrip_adult():
    # adult branch: anti_trafo((age-20)/21) == age
    for age in (25.0, 50.0, 80.0):
        x = (age - 20.0) / 21.0
        assert anti_trafo(x) == pytest.approx(age)


def test_anti_trafo_child_branch():
    # child branch: x<0 -> 21*exp(x)-1
    assert anti_trafo(-1.0) == pytest.approx(21 * np.exp(-1) - 1)


def _toy_beta(clock) -> pd.DataFrame:
    probes = list(clock.cpg_coefs)
    return pd.DataFrame(0.5, index=probes, columns=["s1", "s2"])


def test_predict_constant_beta_hannum():
    clock = load_clock("hannum2013")
    beta = _toy_beta(clock)
    pred = clock.predict(beta)
    expected = clock.intercept + sum(c * 0.5 for c in clock.cpg_coefs.values())
    assert pred["s1"] == pytest.approx(expected)
    assert pred["s2"] == pytest.approx(expected)


def test_predict_missing_cpgs_coverage_gate():
    clock = load_clock("hannum2013")
    beta = _toy_beta(clock).iloc[:10]  # only 10 of 71 probes -> below 50%
    pred = clock.predict(beta)
    assert pred.isna().all()


def test_predict_coverage_is_per_sample():
    clock = load_clock("hannum2013")
    beta = _toy_beta(clock)
    beta["s2"] = np.nan  # every clock probe missing for this sample
    pred = clock.predict(beta)
    expected = clock.intercept + sum(c * 0.5 for c in clock.cpg_coefs.values())
    assert pred["s1"] == pytest.approx(expected)
    assert np.isnan(pred["s2"])


def test_predict_partial_sample_below_coverage_gate():
    clock = load_clock("hannum2013")
    probes = list(clock.cpg_coefs)
    beta = pd.DataFrame(0.5, index=probes, columns=["s1", "s2"])
    beta.loc[probes[:60], "s1"] = np.nan  # 11 of 71 observed -> below 50%
    beta.loc[probes[:30], "s2"] = np.nan  # 41 of 71 observed -> above 50%
    pred = clock.predict(beta)
    assert np.isnan(pred["s1"])
    assert np.isfinite(pred["s2"])


def test_score_all_preserves_missing_sex():
    clock = load_clock("grimage2019")
    probes = list(clock.cpg_coefs)
    beta = pd.DataFrame(0.5, index=probes, columns=["s1", "s2"])
    meta = pd.DataFrame({"sample_id": ["s1", "s2"], "age": [50.0, 50.0], "sex": ["F", None]})
    preds = score_all(beta, meta, [clock])
    assert np.isfinite(preds.loc["s1", "grimage2019"])
    assert np.isnan(preds.loc["s2", "grimage2019"])


def test_stratified_worst_group_skips_unevaluable_group():
    clock = load_clock("hannum2013")
    preds = pd.DataFrame({"hannum2013": [np.nan, np.nan, 50.0, 51.0]}, index=["a", "b", "c", "d"])
    meta = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "age": [30.0, 30.0, 50.0, 54.0],
            "cohort": ["A", "A", "B", "B"],
        }
    )
    res = stratified_evaluation(preds, meta, [clock], options=ClockEvalOptions(group_col="cohort"))
    # group A has no scored sample: it must not win the worst-group slot
    assert res["hannum2013"]["worst_group"] == "B"
    assert res["hannum2013"]["worst_group_mae"] == pytest.approx(1.5)


def test_batch_shift_without_batch_column_pools_samples():
    clock = load_clock("hannum2013")
    probes = list(clock.cpg_coefs)
    beta = pd.DataFrame(0.5, index=probes, columns=["s1", "s2"])
    meta = pd.DataFrame({"sample_id": ["s1", "s2"], "age": [50.0, 50.0], "sex": ["F", "M"]})
    table = batch_shift_experiment(beta, meta, clock, options=ClockEvalOptions(shift=0.05))
    assert list(table.index) == ["all"]
    assert table.loc["all", "n"] == 2


def test_horvath_transform_applied():
    clock = load_clock("horvath2013")
    beta = _toy_beta(clock)
    pred = clock.predict(beta)
    linear = clock.intercept + sum(c * 0.5 for c in clock.cpg_coefs.values())
    expected = anti_trafo(linear) if linear >= 0 else 21 * np.exp(linear) - 1
    assert pred["s1"] == pytest.approx(expected)


def test_grimage_requires_covariates():
    clock = load_clock("grimage2019")
    beta = _toy_beta(clock)
    pred_no_cov = clock.predict(beta)
    # covariate-missing samples should be NaN
    assert pred_no_cov.isna().all()

    cov = pd.DataFrame({"age": [50.0, 50.0], "female": [1.0, 0.0]}, index=["s1", "s2"])
    pred = clock.predict(beta, cov)
    base = clock.intercept + sum(c * 0.5 for c in clock.cpg_coefs.values())
    assert pred["s1"] == pytest.approx(base + clock.covariate_coefs["age"] * 50 + clock.covariate_coefs["female"])
    assert pred["s2"] == pytest.approx(base + clock.covariate_coefs["age"] * 50)


def test_score_all_and_stratified():
    clock = load_clock("hannum2013")
    rng = np.random.default_rng(0)
    probes = list(clock.cpg_coefs)
    samples = [f"s{i}" for i in range(20)]
    beta = pd.DataFrame(rng.uniform(0.2, 0.8, size=(len(probes), 20)), index=probes, columns=samples)
    meta = pd.DataFrame(
        {
            "sample_id": samples,
            "age": np.linspace(30, 70, 20),
            "sex": ["F", "M"] * 10,
            "cohort": ["A"] * 10 + ["B"] * 10,
        }
    )
    preds = score_all(beta, meta, [clock])
    assert preds.shape == (20, 1)
    res = stratified_evaluation(preds, meta, [clock], options=ClockEvalOptions(group_col="cohort"))
    assert set(res["hannum2013"]["by_group"]) == {"A", "B"}
    assert res["hannum2013"]["overall"]["n"] == 20


def test_evaluate_clock_empty():
    out = evaluate_clock(pd.Series(dtype=float), pd.Series(dtype=float))
    assert out["n"] == 0


def test_batch_shift_detects_drift():
    clock = load_clock("hannum2013")
    probes = list(clock.cpg_coefs)
    samples = [f"s{i}" for i in range(10)]
    beta = pd.DataFrame(0.5, index=probes, columns=samples)
    meta = pd.DataFrame(
        {
            "sample_id": samples,
            "age": 50.0,
            "sex": "F",
            "batch": ["b1"] * 5 + ["b2"] * 5,
        }
    )
    base = clock.predict(beta)
    table = batch_shift_experiment(beta, meta, clock, options=ClockEvalOptions(shift=0.05))
    # every batch shifted by +0.05 beta; predictor shift = 0.05 * sum(coefs)
    expected = abs(0.05 * sum(clock.cpg_coefs.values()))
    assert table.loc["b1", "mean_abs_delta"] == pytest.approx(expected, rel=0.01)
    assert table.loc["b2", "mean_abs_delta"] == pytest.approx(expected, rel=0.01)
    assert base.notna().all()
