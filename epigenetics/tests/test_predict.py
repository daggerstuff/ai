"""Tests for epigenetics.predict (PIX-5240)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from epigenetics.predict import (
    CpGWindowDataset,
    EmbeddingHeadModel,
    SequenceCNN,
    SyntheticCohort,
    SyntheticCohortConfig,
    TrainConfig,
    masked_beta_loss,
    one_hot_encode,
    train_model,
    window_coordinates,
)
from epigenetics.predict.windows import WindowItem


def _tiny_cohort() -> SyntheticCohort:
    return SyntheticCohort.generate(
        SyntheticCohortConfig(
            n_chromosomes=3,
            chrom_length=20_000,
            cpg_spacing=800,
            window_bp=400,
            n_tissues=2,
            samples_per_tissue=2,
            seed=1,
        )
    )


def test_one_hot_encode_shape_and_content():
    arr = one_hot_encode("ACGTN")
    assert arr.shape == (4, 5)
    assert arr[0, 0] == 1.0
    assert arr[1, 1] == 1.0
    assert arr[2, 2] == 1.0
    assert arr[3, 3] == 1.0
    assert arr[:, 4].sum() == 0.0  # N -> zeros


def test_window_coordinates_clamped():
    s, e = window_coordinates(100, window_bp=200, bounds=(0, 1000))
    assert (s, e) == (0, 200)
    s, e = window_coordinates(950, window_bp=200, bounds=(0, 1000))
    assert e - s == 150  # clamped at chromosome end


def test_masked_beta_loss_ignores_zero_weight():
    pred = torch.tensor([0.5, 0.5])
    target = torch.tensor([0.0, 1.0])
    weight = torch.tensor([0.0, 1.0])
    loss = masked_beta_loss(pred, target, weight)
    assert loss.item() == pytest.approx(0.25)


def test_masked_beta_loss_all_masked_is_nan():
    loss = masked_beta_loss(torch.ones(2), torch.zeros(2), torch.zeros(2))
    assert torch.isnan(loss)


def test_sequence_cnn_forward_shape():
    model = SequenceCNN(window_len=400, channels=(16, 32), kernel=7)
    one_hot = torch.randn(4, 4, 400)
    cpg_index = torch.tensor([100, 200, 300, 50])
    out = model(one_hot, cpg_index)
    assert out.shape == (4,)
    assert ((out >= 0) & (out <= 1)).all()


def test_embedding_head_forward_shape():
    model = EmbeddingHeadModel(embed_dim=8)
    emb = torch.randn(3, 50, 8)
    idx = torch.tensor([10, 20, 30])
    out = model(emb, idx)
    assert out.shape == (3,)


def test_dataset_indices_and_length():
    cohort = _tiny_cohort()
    items = cohort.items_for(sample_ids=[cohort.samples["sample_id"].iloc[0]])
    ds = CpGWindowDataset(items, indices=np.array([0, 2, 4]))
    assert len(ds) == 3
    batch = ds[0]
    assert batch["one_hot"].shape == (4, 400)
    assert batch["weight"] == pytest.approx(1.0)


def test_dataset_rejects_mixed_lengths():
    items = [
        WindowItem("chr1", 10, 0, "A" * 100, 50, 0.5),
        WindowItem("chr1", 20, 0, "A" * 200, 50, 0.5),
    ]
    with pytest.raises(ValueError, match="mixed window lengths"):
        CpGWindowDataset(items)


def test_train_model_reduces_loss():
    cohort = _tiny_cohort()
    all_cpgs = np.ones(len(cohort.cpg_table), dtype=bool)
    sample_ids = list(cohort.samples["sample_id"])[:2]
    items = cohort.items_for(cpg_mask=all_cpgs, sample_ids=sample_ids)[:400]
    ds = CpGWindowDataset(items[:400])
    model = SequenceCNN(window_len=400, channels=(8, 16), kernel=7)
    result = train_model(model, ds, config=TrainConfig(epochs=3, batch_size=64, lr=1e-3, seed=0))
    losses = [h["train_loss"] for h in result.history]
    assert losses[-1] < losses[0]
    assert result.eval_predictions is None  # no eval dataset -> stays None


def test_beta_carries_sequence_and_tissue_signal():
    cohort = _tiny_cohort()
    # beta varies across sites and samples; tissue offsets are nonzero
    assert cohort.beta.to_numpy().std() > 0.02
    assert len(set(cohort.tissue_offsets.values())) == len(cohort.tissue_offsets)
