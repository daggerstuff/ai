"""Cell-type deconvolution for bulk methylation (PIX-5242).

Bulk tissue beta is a mixture of cell-type methylomes. This package
provides a versioned reference panel, constrained NNLS and
regularised deconvolution, a learned alternative trained on synthetic
mixtures, and calibrated evaluation including reference-incompleteness
stress tests.
"""

from epigenetics.deconv.evaluate import evaluate, per_celltype_correlation, per_celltype_rmse, reference_dropout_stress
from epigenetics.deconv.learned import LearnedDeconvolver, LearnedTrainConfig, train_on_mixtures
from epigenetics.deconv.methods import nnls_deconvolve, regularized_deconvolve
from epigenetics.deconv.panel import ReferencePanel, SyntheticPanelConfig, load_panel, save_panel, synthetic_panel
from epigenetics.deconv.synthetic import MixtureConfig, make_mixtures

__all__ = [
    "LearnedDeconvolver",
    "LearnedTrainConfig",
    "MixtureConfig",
    "ReferencePanel",
    "SyntheticPanelConfig",
    "evaluate",
    "load_panel",
    "make_mixtures",
    "nnls_deconvolve",
    "per_celltype_correlation",
    "per_celltype_rmse",
    "reference_dropout_stress",
    "regularized_deconvolve",
    "save_panel",
    "synthetic_panel",
    "train_on_mixtures",
]
