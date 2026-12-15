"""Versioned reference panel of cell-type methylation signatures.

A panel is a sites x cell-types beta matrix plus a manifest recording
version, provenance, and generation parameters. Real panels (Human
Cell Atlas / reference epigenomes) are ops-gated downloads; the
synthetic generator produces panels with the same structure for
development and tests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


class PanelError(ValueError):
    pass


@dataclass
class ReferencePanel:
    """Cell-type reference methylation signatures.

    ``betas``: sites x cell_types DataFrame of mean beta values.
    ``manifest``: versioning/provenance record; must contain ``version``.
    """

    betas: pd.DataFrame
    manifest: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "version" not in self.manifest:
            raise PanelError("panel manifest must declare a version")
        if self.betas.empty:
            raise PanelError("panel has no sites")
        if self.betas.isna().any().any():
            raise PanelError("panel contains NaN betas")
        if not self.betas.index.is_unique:
            raise PanelError("panel site index must be unique")

    @property
    def cell_types(self) -> list[str]:
        return list(self.betas.columns)

    @property
    def sites(self) -> list[str]:
        return list(self.betas.index)

    @property
    def matrix(self) -> np.ndarray:
        """sites x cell_types float array for NNLS."""
        return self.betas.to_numpy(dtype=float)

    def subset_sites(self, site_ids: list[str]) -> ReferencePanel:
        missing = set(site_ids) - set(self.sites)
        if missing:
            raise PanelError(f"unknown sites: {sorted(missing)[:5]}")
        return ReferencePanel(betas=self.betas.loc[site_ids], manifest=dict(self.manifest))

    def drop_cell_types(self, names: list[str]) -> ReferencePanel:
        unknown = set(names) - set(self.cell_types)
        if unknown:
            raise PanelError(f"unknown cell types: {sorted(unknown)}")
        return ReferencePanel(betas=self.betas.drop(columns=names), manifest=dict(self.manifest))

    def content_hash(self) -> str:
        """sha256 over the canonical beta matrix + manifest."""
        manifest = {k: v for k, v in self.manifest.items() if k != "content_hash"}
        payload = json.dumps(
            {
                "betas": np.round(self.matrix, 6).tolist(),
                "sites": self.sites,
                "cell_types": self.cell_types,
                "manifest": manifest,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def save_panel(panel: ReferencePanel, directory: str | Path) -> dict[str, Path]:
    """Write panel matrix (.npz) + manifest (.yaml); returns paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "betas.npz",
        betas=panel.matrix,
        sites=np.array(panel.sites),
        cell_types=np.array(panel.cell_types),
    )
    manifest = dict(panel.manifest)
    manifest["content_hash"] = panel.content_hash()
    manifest_path = directory / "panel.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return {"matrix": directory / "betas.npz", "manifest": manifest_path}


def load_panel(directory: str | Path) -> ReferencePanel:
    directory = Path(directory)
    manifest_path = directory / "panel.yaml"
    if not manifest_path.exists():
        raise PanelError(f"no panel.yaml in {directory}")
    manifest = yaml.safe_load(manifest_path.read_text()) or {}
    data = np.load(directory / "betas.npz", allow_pickle=False)
    betas = pd.DataFrame(
        data["betas"],
        index=pd.Index(data["sites"].astype(str), name="site_id"),
        columns=pd.Index(data["cell_types"].astype(str), name="cell_type"),
    )
    panel = ReferencePanel(betas=betas, manifest=manifest)
    recorded = manifest.get("content_hash")
    if recorded and recorded != panel.content_hash():
        raise PanelError("panel content hash mismatch — matrix and manifest disagree")
    return panel


@dataclass(frozen=True)
class SyntheticPanelConfig:
    """Parameters for ``synthetic_panel``."""

    n_sites: int = 400
    cell_types: list[str] | None = None
    n_signature_sites: int = 60
    signature_delta: float = 0.45
    background_level: tuple[float, float] = (0.3, 0.7)
    seed: int = 0
    version: str = "synthetic_v1"
    provenance: str = "synthetic_panel() — development fixture, not a real reference"


_SIGN_DIRECTION_P = 0.5


def synthetic_panel(config: SyntheticPanelConfig | None = None) -> ReferencePanel:
    """Generate a panel where each cell type has ``n_signature_sites``
    discriminative sites plus shared background.

    Signature sites are assigned round-robin to cell types; each gets a
    beta drawn away from the background mean by ``signature_delta`` in a
    type-specific direction, mimicking cell-type DMRs.
    """
    cfg = config or SyntheticPanelConfig()
    rng = np.random.default_rng(cfg.seed)
    types = cfg.cell_types or [f"ct{i}" for i in range(6)]
    n_types = len(types)
    betas = np.zeros((cfg.n_sites, n_types))
    lo, hi = cfg.background_level
    background = rng.uniform(lo, hi, size=(cfg.n_sites, 1))
    betas[:] = np.repeat(background, n_types, axis=1)

    order = rng.permutation(cfg.n_sites)
    for k, site_idx in enumerate(order[: cfg.n_signature_sites * n_types]):
        ct = k % n_types
        direction = 1.0 if rng.random() < _SIGN_DIRECTION_P else -1.0
        jitter = rng.uniform(0.7, 1.3)
        betas[site_idx, ct] = np.clip(
            background[site_idx, 0] + direction * cfg.signature_delta * jitter,
            0.02,
            0.98,
        )

    site_ids = [f"site_{i:05d}" for i in range(cfg.n_sites)]
    idx = pd.Index(site_ids, name="site_id")
    cols = pd.Index(types, name="cell_type")
    df = pd.DataFrame(betas, index=idx, columns=cols)
    manifest = {
        "version": cfg.version,
        "provenance": cfg.provenance,
        "params": {
            "n_sites": cfg.n_sites,
            "cell_types": types,
            "n_signature_sites": cfg.n_signature_sites,
            "signature_delta": cfg.signature_delta,
            "background_level": list(cfg.background_level),
            "seed": cfg.seed,
        },
    }
    return ReferencePanel(betas=df, manifest=manifest)
