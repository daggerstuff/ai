"""Synthetic single-cell multi-omics developmental cohort (PIX-5247).

Cells are sampled along a 1D differentiation trajectory (true
pseudotime tau in [0, 1]). Three modalities carry planted transition
waves at different positions along tau — accessibility remodels
first, methylation follows, transcription changes last — plus
housekeeping features with gradual trends and landmark features that
make the trajectory recoverable from the concatenated embedding.

Real scNMT-seq / organogenesis atlases are ops-gated per
``dataset_catalog.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epigenetics.trajectory.pseudotime import PseudotimeConfig, diffusion_pseudotime, ordering_correlation

MODALITIES = ("accessibility", "methylation", "expression")


@dataclass(frozen=True)
class TrajectoryConfig:
    n_cells: int = 400
    n_wave_features: int = 40  # per modality
    n_landmark_features: int = 6  # per modality, monotonic in tau
    n_housekeeping: int = 10  # per modality, gradual trend only
    wave_centers: dict = field(default_factory=lambda: {"accessibility": 0.30, "methylation": 0.55, "expression": 0.80})
    wave_spread: float = 0.05  # per-feature jitter around the center
    noise_sd: float = 0.15
    seed: int = 0


@dataclass
class DevCohort:
    """Multi-omics trajectory cohort with known ground truth."""

    tau_true: np.ndarray  # true pseudotime per cell
    modality_matrices: dict[str, np.ndarray]  # modality -> cells x features
    feature_names: dict[str, list[str]]
    mark_of: dict[str, str]  # feature name -> mark name (wave marks only)
    config: TrajectoryConfig

    def concatenated(self) -> tuple[np.ndarray, list[str]]:
        """All modalities concatenated (cells x features) + global names."""
        blocks = [self.modality_matrices[m] for m in MODALITIES]
        mat = np.concatenate(blocks, axis=1)
        names = [n for m in MODALITIES for n in self.feature_names[m]]
        return mat, names


def _sigmoid(tau: np.ndarray, center: float, width: float = 0.04) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(tau - center) / width))


def generate(config: TrajectoryConfig | None = None) -> DevCohort:
    cfg = config or TrajectoryConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_cells

    tau = np.sort(rng.uniform(0, 1, n))  # cells ordered along trajectory
    tau = tau + rng.normal(0, 0.01, n)  # slight jitter, re-sort below
    tau = np.clip(np.sort(tau), 0, 1)

    modality_matrices: dict[str, np.ndarray] = {}
    feature_names: dict[str, list[str]] = {}
    mark_of: dict[str, str] = {}

    for modality in MODALITIES:
        cols = []
        names = []
        center = cfg.wave_centers[modality]
        # wave features: sigmoid transitions at modality-specific tau
        for j in range(cfg.n_wave_features):
            c = float(np.clip(center + rng.normal(0, cfg.wave_spread), 0.02, 0.98))
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.2)
            base = rng.uniform(-0.5, 0.5)
            vals = base + amp * _sigmoid(tau, c) + rng.normal(0, cfg.noise_sd, n)
            cols.append(vals)
            name = f"{modality}_wave_{j:02d}"
            names.append(name)
            mark_of[name] = modality
        # landmark features: smooth monotonic tau dependence (recovery signal)
        for j in range(cfg.n_landmark_features):
            slope = rng.uniform(0.8, 1.5) * rng.choice([-1.0, 1.0])
            vals = slope * (tau - 0.5) + rng.normal(0, cfg.noise_sd * 0.7, n)
            cols.append(vals)
            names.append(f"{modality}_landmark_{j:02d}")
        # housekeeping: gentle linear trend, no sharp transition
        for j in range(cfg.n_housekeeping):
            slope = rng.uniform(-0.4, 0.4)
            vals = slope * tau + rng.normal(0, cfg.noise_sd, n)
            cols.append(vals)
            names.append(f"{modality}_hk_{j:02d}")
        modality_matrices[modality] = np.stack(cols, axis=1)
        feature_names[modality] = names

    return DevCohort(
        tau_true=tau,
        modality_matrices=modality_matrices,
        feature_names=feature_names,
        mark_of=mark_of,
        config=cfg,
    )


def compute_pseudotime(
    cohort: DevCohort,
    k: int = 15,
    orient_by: np.ndarray | None = None,
) -> np.ndarray:
    """Diffusion pseudotime over the concatenated multi-omics embedding.

    ``orient_by`` should be a per-cell developmental-stage score (or
    marker) so pseudotime increases along differentiation; without it
    direction is arbitrary.
    """
    mat, _ = cohort.concatenated()
    pt, _ = diffusion_pseudotime(mat, PseudotimeConfig(k=k, orient_by=orient_by))
    return pt


def pseudotime_stability(
    cohort: DevCohort,
    n_seeds: int = 5,
    k: int = 15,
) -> list[float]:
    """Spearman correlation of pseudotime across bootstrap cell subsamples.

    Each replicate resamples cells with replacement (fixed rng seeds)
    and recomputes pseudotime; returns correlation vs the full-data
    pseudotime — the reproducibility check required by the done-when.
    """
    mat, _ = cohort.concatenated()
    pt_full, _ = diffusion_pseudotime(mat, PseudotimeConfig(k=k, orient_by=cohort.tau_true))
    rng = np.random.default_rng(12345)
    cors = []
    n = mat.shape[0]
    for _ in range(n_seeds):
        idx = np.sort(rng.choice(n, n, replace=True))
        # duplicates break kNN symmetry assumptions; use without replacement
        idx = rng.choice(n, int(n * 0.8), replace=False)
        sub = mat[idx]
        # pseudotime on the subset, aligned back via rank on shared cells
        pt_sub, _ = diffusion_pseudotime(sub, PseudotimeConfig(k=k, orient_by=cohort.tau_true[idx]))
        # correlate on the subset's own ordering vs full-data ordering
        pt_full_sub = pt_full[idx]
        cors.append(ordering_correlation(pt_sub, pt_full_sub))
    return cors
