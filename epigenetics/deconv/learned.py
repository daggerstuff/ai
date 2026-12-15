"""Learned deconvolution: small MLP mapping bulk beta -> proportions.

Trained on synthetic mixtures generated from the reference panel, so it
learns the panel's effective marker structure rather than solving the
linear system per sample. Shares the panel's site order; NaN sites are
mean-imputed from the panel before the forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from epigenetics.deconv.panel import ReferencePanel
from epigenetics.deconv.synthetic import MixtureConfig, make_mixtures


class DeconvMLP(nn.Module):
    def __init__(self, n_sites: int, n_types: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_sites, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_types),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


@dataclass
class LearnedDeconvolver:
    """Trained MLP deconvolver bound to a specific panel version."""

    model: DeconvMLP
    panel: ReferencePanel
    impute_values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    train_config: dict = field(default_factory=dict)

    def predict(self, bulk) -> pd.DataFrame:
        """bulk: sites x samples -> samples x cell_types proportions."""
        if isinstance(bulk, pd.DataFrame):
            mat = bulk.reindex(self.panel.sites).to_numpy(dtype=float)
        else:
            mat = np.asarray(bulk, dtype=float)
            if mat.ndim == 1:
                mat = mat.reshape(-1, 1)
        mat = mat.T  # samples x sites
        if mat.shape[1] != len(self.panel.sites):
            raise ValueError(f"bulk has {mat.shape[1]} sites, panel has {len(self.panel.sites)}")
        imp = mat.astype(np.float32)
        nan_mask = np.isnan(imp)
        if nan_mask.any():
            fill = self.impute_values if self.impute_values.size else np.full(imp.shape[1], 0.5, dtype=np.float32)
            imp = np.where(nan_mask, np.broadcast_to(fill, imp.shape), imp)
        self.model.eval()
        with torch.no_grad():
            props = self.model(torch.from_numpy(imp.astype(np.float32))).numpy()
        labels = (
            bulk.columns if isinstance(bulk, pd.DataFrame) else pd.Index([f"sample_{i}" for i in range(len(props))])
        )
        return pd.DataFrame(props, index=labels, columns=pd.Index(self.panel.cell_types, name="cell_type"))


@dataclass(frozen=True)
class LearnedTrainConfig:
    """Hyperparameters for ``train_on_mixtures``."""

    n_train: int = 2000
    n_val: int = 200
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    alpha: float = 1.0
    noise_sd: float = 0.02
    device: str = "cpu"
    seed: int = 0


def train_on_mixtures(
    panel: ReferencePanel,
    *,
    config: LearnedTrainConfig | None = None,
) -> LearnedDeconvolver:
    """Train ``DeconvMLP`` on synthetic mixtures from ``panel``.

    The mixture generator's parameters are recorded in
    ``train_config`` for provenance; the returned deconvolver refuses
    panels other than the one it trained on by construction (it holds a
    reference).
    """
    cfg = config or LearnedTrainConfig()
    torch.manual_seed(cfg.seed)
    mix_cfg = MixtureConfig(alpha=cfg.alpha, noise_sd=cfg.noise_sd)
    x_train, w_train = make_mixtures(panel, n_mixtures=cfg.n_train, config=mix_cfg, seed=cfg.seed)
    x_val, w_val = make_mixtures(panel, n_mixtures=cfg.n_val, config=mix_cfg, seed=cfg.seed + 1)
    xtr = np.array(x_train.to_numpy(dtype=np.float32).T, copy=True)  # samples x sites
    ytr = np.array(w_train.to_numpy(dtype=np.float32), copy=True)
    xva = np.array(x_val.to_numpy(dtype=np.float32).T, copy=True)
    yva = np.array(w_val.to_numpy(dtype=np.float32), copy=True)

    # impute NaN (only present if dropout was used upstream) with panel means
    site_means = np.nanmean(panel.matrix, axis=1).astype(np.float32)
    for arr in (xtr, xva):
        nan_mask = np.isnan(arr)
        arr[nan_mask] = np.broadcast_to(site_means, arr.shape)[nan_mask]

    model = DeconvMLP(len(panel.sites), len(panel.cell_types), hidden=cfg.hidden).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt = torch.from_numpy(xtr).to(cfg.device)
    yt = torch.from_numpy(ytr).to(cfg.device)
    xv = torch.from_numpy(xva).to(cfg.device)
    yv = torch.from_numpy(yva).to(cfg.device)

    n = xt.shape[0]
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=cfg.device)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            pred = model(xt[idx])
            loss = torch.mean((pred - yt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(xv).cpu().numpy()
    val_rmse = float(np.sqrt(np.mean((val_pred - yv.cpu().numpy()) ** 2)))
    return LearnedDeconvolver(
        model=model,
        panel=panel,
        impute_values=site_means,
        train_config={
            "n_train": cfg.n_train,
            "n_val": cfg.n_val,
            "epochs": cfg.epochs,
            "alpha": cfg.alpha,
            "noise_sd": cfg.noise_sd,
            "val_rmse": val_rmse,
            "panel_version": panel.manifest.get("version"),
            "panel_hash": panel.content_hash(),
        },
    )
