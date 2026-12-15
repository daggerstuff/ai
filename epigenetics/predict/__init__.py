"""Sequence-to-methylation prediction (PIX-5240).

Window-level predictor: 1-2 kb sequence windows around CpG sites,
two input paths (one-hot CNN and frozen-embedding head), per-CpG
beta output with coverage-aware loss masking, scored on the Phase 2
leakage-safe splits.
"""

from epigenetics.predict.data import SyntheticCohort, SyntheticCohortConfig
from epigenetics.predict.model import (
    EmbeddingHeadModel,
    SequenceCNN,
    masked_beta_loss,
)
from epigenetics.predict.train import TrainConfig, train_model
from epigenetics.predict.windows import (
    CpGWindowDataset,
    one_hot_encode,
    window_coordinates,
)

__all__ = [
    "CpGWindowDataset",
    "EmbeddingHeadModel",
    "SequenceCNN",
    "SyntheticCohort",
    "SyntheticCohortConfig",
    "TrainConfig",
    "masked_beta_loss",
    "one_hot_encode",
    "train_model",
    "window_coordinates",
]
