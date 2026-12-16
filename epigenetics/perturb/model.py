"""Response-prediction model for perturbation deltas (PIX-5244).

Features per observation are locus attributes + context one-hot +
*family*-level regulator prior (one-hot family, mean expected sign,
mean potency). Regulator identity is deliberately excluded: a
leave-regulator-out split must test whether the model learned the
family rule, not memorized the regulator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from epigenetics.perturb.regulators import (
    REGULATOR_FAMILIES,
    family_prior,
    regulator,
)

_DENSITY_CLASSES = ("island", "shore", "shelf", "open_sea")
_MAX_TSS = 120_000.0


def feature_names() -> list[str]:
    """Ordered feature names for documentation/tests."""
    return (
        ["beta_base", "local_cpg_count", "gc_content", "log_tss", "promoter", "susceptibility"]
        + [f"density_{d}" for d in _DENSITY_CLASSES]
        + [f"family_{f}" for f in REGULATOR_FAMILIES]
        + ["family_sign", "family_potency"]
        + [f"ctx_{i}" for i in range(8)]
    )


def encode_observation(
    locus: pd.Series,
    beta_base: float,
    reg_name: str,
    context: str,
    contexts: tuple[str, ...],
) -> np.ndarray:
    """Feature vector for one (locus, regulator, context) observation."""
    reg = regulator(reg_name)
    sign, potency = family_prior(reg.family)
    vec = [
        float(beta_base),
        float(locus["local_cpg_count"]) / 15.0,
        float(locus["gc_content"]),
        float(np.log1p(locus["tss_distance"]) / np.log1p(_MAX_TSS)),
        float(bool(locus["promoter"])),
        float(locus["susceptibility"]),
    ]
    vec += [1.0 if locus["density_class"] == d else 0.0 for d in _DENSITY_CLASSES]
    vec += [1.0 if reg.family == f else 0.0 for f in REGULATOR_FAMILIES]
    vec += [float(sign), float(potency)]
    ctx_idx = contexts.index(context) if context in contexts else 0
    vec += [1.0 if i == ctx_idx else 0.0 for i in range(8)]
    return np.asarray(vec, dtype=np.float32)


def encode_frame(
    cohort_responses: pd.DataFrame,
    cohort_loci: pd.DataFrame,
    cohort_baselines: pd.DataFrame,
    contexts: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode every response row -> (features, targets); targets = delta_beta."""
    locus_by_id = cohort_loci.set_index("locus_id")
    base_map = {(r.locus_id, r.context): float(r.beta_base) for r in cohort_baselines.itertuples()}
    x_mat = np.zeros((len(cohort_responses), len(feature_names())), dtype=np.float32)
    y = np.zeros(len(cohort_responses), dtype=np.float32)
    for k, row in enumerate(cohort_responses.itertuples()):
        locus = locus_by_id.loc[row.locus_id]
        x_mat[k] = encode_observation(
            locus,
            base_map[(row.locus_id, row.context)],
            row.regulator,
            row.context,
            contexts,
        )
        y[k] = float(row.delta_beta)
    return x_mat, y


class ResponseMLP(nn.Module):
    """Small MLP predicting delta-beta from the encoded observation."""

    def __init__(self, *, input_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
