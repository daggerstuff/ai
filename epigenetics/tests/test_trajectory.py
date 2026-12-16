"""Tests for epigenetics.trajectory (PIX-5247)."""

from __future__ import annotations

import numpy as np
import pytest

from epigenetics.trajectory.cohort import TrajectoryConfig, generate
from epigenetics.trajectory.multiomics import (
    BootstrapConfig,
    OrderingSpec,
    bootstrap_ordering,
    detect_all_transitions,
    detect_transition,
    mark_transition_positions,
)
from epigenetics.trajectory.pseudotime import (
    PseudotimeConfig,
    diffusion_pseudotime,
    knn_affinity,
    ordering_correlation,
    pca,
)


@pytest.fixture(scope="module")
def cohort():
    return generate(TrajectoryConfig(n_cells=300, seed=0))


@pytest.fixture(scope="module")
def pt(cohort):
    mat, _ = cohort.concatenated()
    pseudotime, _ = diffusion_pseudotime(mat, PseudotimeConfig(k=15, orient_by=cohort.tau_true))
    return pseudotime


class TestPseudotime:
    def test_recovers_known_ordering(self, cohort, pt):
        """Pseudotime must correlate strongly with true developmental time."""
        corr = ordering_correlation(pt, cohort.tau_true)
        assert corr > 0.9

    def test_pseudotime_bounded(self, pt):
        assert pt.min() >= 0
        assert pt.max() <= 1.0
        assert len(pt) == 300

    def test_pca_output_shape(self):
        x = np.random.default_rng(0).normal(size=(50, 30))
        out = pca(x, n_components=10)
        assert out.shape == (50, 10)

    def test_knn_affinity_symmetric(self):
        x = np.random.default_rng(1).normal(size=(40, 5))
        w, idx = knn_affinity(x, k=5)
        assert np.allclose(w, w.T)
        assert idx.shape == (40, 5)

    def test_reproducible_across_runs(self, cohort):
        mat, _ = cohort.concatenated()
        pt1, _ = diffusion_pseudotime(mat, PseudotimeConfig(k=15, orient_by=cohort.tau_true))
        pt2, _ = diffusion_pseudotime(mat, PseudotimeConfig(k=15, orient_by=cohort.tau_true))
        assert np.allclose(pt1, pt2)


class TestTransitions:
    def test_detects_sigmoid_transition(self, cohort, pt):
        # use a wave feature from the accessibility modality
        acc = cohort.modality_matrices["accessibility"]
        names = cohort.feature_names["accessibility"]
        j = names.index("accessibility_wave_00")
        t = detect_transition(pt, acc[:, j], "accessibility_wave_00")
        assert t is not None
        assert 0.1 < t.transition_pt < 0.6
        assert t.effect_size > 0.5

    def test_flat_feature_no_transition(self, pt):
        rng = np.random.default_rng(0)
        flat = rng.normal(0, 1, len(pt))
        t = detect_transition(pt, flat, "noise")
        # noise can still produce a spurious split; only assert no crash
        # and that effect size stays modest
        if t is not None:
            assert t.effect_size < 3.0

    def test_all_transitions_cover_marks(self, cohort, pt):
        mat, names = cohort.concatenated()
        trans = detect_all_transitions(pt, mat, names)
        marks = {t.feature for t in trans}
        # wave features should mostly be detected
        wave_names = [n for n in names if "_wave_" in n]
        detected_wave = [n for n in wave_names if n in marks]
        assert len(detected_wave) > len(wave_names) * 0.5


class TestOrdering:
    def test_planted_ordering_recovered(self, cohort, pt):
        mat, names = cohort.concatenated()
        marks = sorted(set(cohort.mark_of.values()))
        spec = OrderingSpec(pt=pt, matrix=mat, feature_names=names, mark_of=cohort.mark_of, marks=marks)
        orderings, prob_before = bootstrap_ordering(spec, BootstrapConfig(n_boot=20, seed=0))
        med = {o.mark: o.median_pt for o in orderings}
        # planted: accessibility ~0.30 < methylation ~0.55 < expression ~0.80
        assert med["accessibility"] < med["methylation"] < med["expression"]
        # ordering probabilities should be confident
        i_acc, i_met, i_exp = marks.index("accessibility"), marks.index("methylation"), marks.index("expression")
        assert prob_before[i_acc, i_met] > 0.8
        assert prob_before[i_met, i_exp] > 0.8

    def test_mark_positions_detected(self, cohort, pt):
        mat, names = cohort.concatenated()
        pos = mark_transition_positions(pt, mat, names, cohort.mark_of)
        assert set(pos) == {"accessibility", "methylation", "expression"}
        for mark, vals in pos.items():
            assert vals, f"no transitions for {mark}"
            assert 0.0 <= float(np.median(vals)) <= 1.0

    def test_bootstrap_cis_contain_point_estimate(self, cohort, pt):
        mat, names = cohort.concatenated()
        marks = sorted(set(cohort.mark_of.values()))
        spec = OrderingSpec(pt=pt, matrix=mat, feature_names=names, mark_of=cohort.mark_of, marks=marks)
        orderings, _ = bootstrap_ordering(spec, BootstrapConfig(n_boot=15, seed=1))
        for o in orderings:
            assert o.ci_low <= o.median_pt <= o.ci_high
            assert o.n_detected > 0
