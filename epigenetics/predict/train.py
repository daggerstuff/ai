"""Training loop for sequence-to-methylation models.

Batches come from ``CpGWindowDataset`` via a small collate that stacks
the per-item dicts. The loss is ``masked_beta_loss`` so zero-coverage
sites never contribute. Evaluation returns per-observation predictions
aligned with the input indices for scoring by
``epigenetics.benchmark.metrics``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from epigenetics.predict.model import masked_beta_loss
from epigenetics.predict.windows import CpGWindowDataset


def collate_items(batch: list[dict]) -> dict:
    """Stack dataset item dicts into batched tensors."""
    return {
        "one_hot": torch.from_numpy(np.stack([b["one_hot"] for b in batch])),
        "cpg_index": torch.from_numpy(np.stack([b["cpg_index"] for b in batch])),
        "target": torch.from_numpy(np.stack([b["target"] for b in batch])),
        "weight": torch.from_numpy(np.stack([b["weight"] for b in batch])),
    }


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    seed: int = 0


@dataclass
class TrainResult:
    model: torch.nn.Module
    history: list[dict] = field(default_factory=list)
    eval_predictions: np.ndarray | None = None
    eval_targets: np.ndarray | None = None
    eval_weights: np.ndarray | None = None


def predict_dataset(
    model: torch.nn.Module,
    dataset: CpGWindowDataset,
    *,
    batch_size: int = 256,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Public inference wrapper: returns (pred, target, weight) arrays."""
    return _predict_dataset(model, dataset, TrainConfig(batch_size=batch_size, device=device))


def _predict_dataset(
    model: torch.nn.Module, dataset: CpGWindowDataset, cfg: TrainConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a dataset; returns (pred, target, weight) arrays."""
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg.batch_size * 4, shuffle=False, collate_fn=collate_items)
    preds, targs, ws = [], [], []
    with torch.no_grad():
        for batch in loader:
            one_hot = batch["one_hot"].to(cfg.device)
            cpg_index = batch["cpg_index"].to(cfg.device)
            out = model(one_hot, cpg_index).cpu().numpy()
            preds.append(out)
            targs.append(batch["target"].numpy())
            ws.append(batch["weight"].numpy())
    model.train()
    return np.concatenate(preds), np.concatenate(targs), np.concatenate(ws)


def train_model(
    model: torch.nn.Module,
    train_dataset: CpGWindowDataset,
    *,
    eval_dataset: CpGWindowDataset | None = None,
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train ``model`` on ``train_dataset``; optionally evaluate each epoch."""
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)
    model.to(cfg.device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_items)
    result = TrainResult(model=model)
    for epoch in range(cfg.epochs):
        total, count = 0.0, 0
        for batch in loader:
            one_hot = batch["one_hot"].to(cfg.device)
            cpg_index = batch["cpg_index"].to(cfg.device)
            target = batch["target"].to(cfg.device)
            weight = batch["weight"].to(cfg.device)
            pred = model(one_hot, cpg_index)
            loss = masked_beta_loss(pred, target, weight)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * int(weight.sum().item())
            count += int(weight.sum().item())
        entry = {"epoch": epoch, "train_loss": total / max(count, 1)}
        if eval_dataset is not None:
            p, t, w = _predict_dataset(model, eval_dataset, cfg)
            entry["eval_mae"] = float(np.average(np.abs(p - t), weights=w))
            result.eval_predictions, result.eval_targets, result.eval_weights = p, t, w
        result.history.append(entry)
    return result
