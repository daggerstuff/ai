"""Tests for epigenetics.perturb (PIX-5244)."""

from __future__ import annotations

import pytest

from epigenetics.perturb.cohort import PerturbCohort, PerturbCohortConfig
from epigenetics.perturb.lro import LROConfig, leave_regulator_out
from epigenetics.perturb.model import encode_frame, feature_names
from epigenetics.perturb.regulators import (
    FAMILY_DNMT,
    REGULATOR_FAMILIES,
    REGULATORS,
    family_prior,
    regulator,
    regulators_in_family,
)


def _tiny_config(seed: int = 0) -> PerturbCohortConfig:
    return PerturbCohortConfig(n_loci=40, contexts=("ctx_a", "ctx_b"), reps=2, seed=seed)


class TestRegistry:
    def test_all_families_populated(self):
        for fam in REGULATOR_FAMILIES:
            assert regulators_in_family(fam)

    def test_family_prior_bounds(self):
        for fam in REGULATOR_FAMILIES:
            sign, potency = family_prior(fam)
            assert -1.0 <= sign <= 1.0
            assert 0.0 < potency <= 1.0

    def test_lookup(self):
        assert regulator("DNMT1").family == FAMILY_DNMT
        with pytest.raises(KeyError):
            regulator("NOT_A_REG")


class TestCohort:
    def test_shapes_and_alignment(self):
        cohort = PerturbCohort.generate(_tiny_config())
        n_loci = len(cohort.loci)
        n_ctx = len(cohort.config.contexts)
        n_reg = len(REGULATORS)
        assert cohort.baselines.shape == (n_loci * n_ctx, 4)
        assert len(cohort.responses) == n_loci * n_ctx * n_reg * cohort.config.reps
        assert set(cohort.responses["regulator"]) == {r.name for r in REGULATORS}

    def test_predictable_families_have_directional_signal(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=1))
        means = cohort.responses.groupby("family")["true_delta_beta"].mean()
        assert means["dnmt"] < 0
        assert means["tet"] > 0
        assert means["polycomb"] < 0

    def test_unpredictable_families_centered_on_zero(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=2))
        means = cohort.responses.groupby("family")["true_delta_beta"].mean()
        for fam in ("hdac_kat", "cohesin_ctcf"):
            assert abs(means[fam]) < 0.02

    def test_baseline_beta_lookup(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=3))
        b = cohort.baselines.iloc[0]
        assert cohort.baseline_beta(b.locus_id, b.context) == pytest.approx(b.beta_base)


class TestEncoding:
    def test_feature_dim_matches_names(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=4))
        x_mat, y = encode_frame(cohort.responses, cohort.loci, cohort.baselines, cohort.config.contexts)
        assert x_mat.shape == (len(cohort.responses), len(feature_names()))
        assert y.shape == (len(cohort.responses),)


class TestLRO:
    def test_leave_regulator_out_runs(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=5))
        cfg = LROConfig(epochs=2, batch_size=64, hidden=16, seed=0)
        result = leave_regulator_out(cohort, config=cfg)
        assert len(result.regulators) == len(REGULATORS)
        assert len(result.families) == len(REGULATOR_FAMILIES)
        for fam in result.families:
            assert fam.verdict in {"predictable", "weak", "unpredictable"}

    def test_predictable_family_beats_unpredictable(self):
        cohort = PerturbCohort.generate(_tiny_config(seed=6))
        cfg = LROConfig(epochs=3, batch_size=64, hidden=16, seed=0)
        result = leave_regulator_out(cohort, config=cfg)
        by_family = {f.family: f for f in result.families}
        # dnmt/tet have planted directional signal; hdac_kat/cohesin do not
        assert by_family["dnmt"].model_mae < by_family["hdac_kat"].model_mae
        assert by_family["tet"].model_mae < by_family["cohesin_ctcf"].model_mae
        assert by_family["hdac_kat"].verdict == "unpredictable"
        assert by_family["cohesin_ctcf"].verdict == "unpredictable"
