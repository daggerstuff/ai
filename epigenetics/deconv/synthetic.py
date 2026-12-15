"""Synthetic bulk mixtures from a reference panel.

Bulk beta at a site is the proportion-weighted mean of cell-type
betas plus assay noise — the same generative assumption the NNLS
methods invert. Proportions are drawn from a symmetric Dirichlet so
every cell-type combination is represented, including near-pure and
near-absent types.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from epigenetics.deconv.panel import ReferencePanel


class MixtureError(ValueError):
    pass


@dataclass(frozen=True)
class MixtureConfig:
    """Generative parameters for synthetic bulk mixtures."""

    alpha: float = 1.0  # symmetric Dirichlet concentration
    noise_sd: float = 0.02  # per-site Gaussian noise on the beta scale
    dropout: float = 0.0  # fraction of sites masked to NaN per mixture


def make_mixtures(
    panel: ReferencePanel,
    *,
    n_mixtures: int = 200,
    config: MixtureConfig | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate bulk mixtures with known proportions.

    Returns ``(bulk, proportions)``: bulk is sites x mixtures matching
    the panel index; proportions is mixtures x cell_types.

    ``config.alpha`` is the symmetric Dirichlet concentration (<1 gives
    sparse mixtures, >1 gives balanced ones). ``config.noise_sd`` is
    per-site Gaussian noise on the beta scale; ``config.dropout``
    randomly masks that fraction of sites per mixture (set to NaN ->
    callers must handle missingness).
    """
    cfg = config or MixtureConfig()
    rng = np.random.default_rng(seed)
    x = panel.matrix  # sites x types
    k = x.shape[1]
    w = rng.dirichlet(np.full(k, cfg.alpha), size=n_mixtures).T  # types x mixtures
    clean = x @ w  # sites x mixtures
    noisy = clean + rng.normal(0, cfg.noise_sd, size=clean.shape)
    bulk = np.clip(noisy, 0.0, 1.0)
    if cfg.dropout > 0:
        mask = rng.random(bulk.shape) < cfg.dropout
        bulk = np.where(mask, np.nan, bulk)
    bulk_df = pd.DataFrame(
        bulk,
        index=pd.Index(panel.sites, name="site_id"),
        columns=pd.Index([f"mix_{i:04d}" for i in range(n_mixtures)], name="sample_id"),
    )
    props = pd.DataFrame(
        w.T,
        index=bulk_df.columns,
        columns=pd.Index(panel.cell_types, name="cell_type"),
    )
    return bulk_df, props
