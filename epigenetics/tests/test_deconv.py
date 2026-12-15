"""Tests for epigenetics.deconv (PIX-5242)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from epigenetics.deconv import (
    LearnedTrainConfig,
    MixtureConfig,
    SyntheticPanelConfig,
    evaluate,
    load_panel,
    make_mixtures,
    nnls_deconvolve,
    per_celltype_rmse,
    reference_dropout_stress,
    regularized_deconvolve,
    save_panel,
    synthetic_panel,
    train_on_mixtures,
)
from epigenetics.deconv.panel import PanelError, ReferencePanel


def _panel() -> ReferencePanel:
    cfg = SyntheticPanelConfig(n_sites=200, cell_types=["a", "b", "c"], n_signature_sites=20, seed=3)
    return synthetic_panel(cfg)


def test_panel_requires_version_and_unique_sites():
    with pytest.raises(PanelError, match="version"):
        ReferencePanel(betas=pd.DataFrame({"a": [0.5]}), manifest={})
    p = _panel()
    dup = p.betas.copy()
    dup.index = [dup.index[0]] * len(dup)
    with pytest.raises(PanelError, match="unique"):
        ReferencePanel(betas=dup, manifest={"version": "x"})


def test_panel_roundtrip_and_hash(tmp_path):
    p = _panel()
    paths = save_panel(p, tmp_path)
    loaded = load_panel(tmp_path)
    assert loaded.cell_types == p.cell_types
    assert loaded.content_hash() == p.content_hash()
    assert paths["manifest"].exists()


def test_panel_rejects_tampered_matrix(tmp_path):
    p = _panel()
    save_panel(p, tmp_path)
    data = np.load(tmp_path / "betas.npz")
    betas = data["betas"].copy()
    betas[0, 0] += 0.5
    np.savez(tmp_path / "betas.npz", betas=betas, sites=data["sites"], cell_types=data["cell_types"])
    with pytest.raises(PanelError, match="hash"):
        load_panel(tmp_path)


def test_drop_cell_types_validates():
    p = _panel()
    with pytest.raises(PanelError, match="unknown cell types"):
        p.drop_cell_types(["nope"])
    reduced = p.drop_cell_types(["a"])
    assert reduced.cell_types == ["b", "c"]


def test_mixtures_proportions_sum_to_one():
    p = _panel()
    bulk, props = make_mixtures(p, n_mixtures=50, seed=1)
    assert bulk.shape == (len(p.sites), 50)
    np.testing.assert_allclose(props.sum(axis=1), 1.0, atol=1e-6)
    # bulk ≈ panel @ proportions (up to noise)
    recon = p.matrix @ props.to_numpy().T
    assert np.abs(bulk.to_numpy() - recon).mean() < 0.1


def test_nnls_recovers_known_proportions():
    p = _panel()
    bulk, props = make_mixtures(p, n_mixtures=100, config=MixtureConfig(alpha=0.7, noise_sd=0.01), seed=2)
    pred = nnls_deconvolve(bulk, p)
    ev = evaluate(pred, props)
    assert ev["mean_rmse"] < 0.08
    assert ev["mean_correlation"] > 0.9
    # proportions on the simplex
    np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-6)
    assert (pred.to_numpy() >= 0).all()


def test_regularized_nnls_stays_on_simplex_and_tracks():
    p = _panel()
    bulk, props = make_mixtures(p, n_mixtures=100, config=MixtureConfig(alpha=0.7, noise_sd=0.05), seed=4)
    pred = regularized_deconvolve(bulk, p, lam=0.1)
    np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-6)
    ev = evaluate(pred, props)
    assert ev["mean_rmse"] < 0.12


def test_nnls_rejects_nan_bulk():
    p = _panel()
    bulk, _ = make_mixtures(p, n_mixtures=5, seed=0)
    bulk.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        nnls_deconvolve(bulk, p)


def test_reference_dropout_degrades_gracefully():
    p = _panel()
    bulk, props = make_mixtures(p, n_mixtures=100, config=MixtureConfig(alpha=0.7, noise_sd=0.01), seed=5)

    def fn(b, panel):
        return nnls_deconvolve(b, panel)

    stress = reference_dropout_stress(p, bulk, props, deconvolver=fn, drop_types=["a"])
    assert "a" in stress.index
    # dropping a type must worsen RMSE vs the full panel
    full = evaluate(nnls_deconvolve(bulk, p), props)
    assert stress.loc["a", "mean_rmse_reduced_panel"] > full["mean_rmse"]


def test_learned_deconvolver_trains_and_predicts():
    p = _panel()
    train_cfg = LearnedTrainConfig(n_train=300, n_val=50, epochs=10, batch_size=32, seed=0)
    learned = train_on_mixtures(p, config=train_cfg)
    bulk, props = make_mixtures(p, n_mixtures=50, config=MixtureConfig(alpha=0.7, noise_sd=0.02), seed=7)
    pred = learned.predict(bulk)
    assert list(pred.columns) == p.cell_types
    np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-4)
    ev = evaluate(pred, props)
    assert ev["mean_rmse"] < 0.15


def test_per_celltype_rmse_shape():
    pred = pd.DataFrame({"a": [0.5, 0.5], "b": [0.5, 0.5]}, index=["s1", "s2"])
    truth = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["s1", "s2"])
    rmse = per_celltype_rmse(pred, truth)
    assert rmse["a"] == pytest.approx(0.5)
