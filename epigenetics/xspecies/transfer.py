"""Cross-species transfer experiments (PIX-5241).

Protocol: train ``SequenceCNN`` on the source species (human), then
evaluate on held-out orthologous regions of the target species (mouse)
under four regimes — zero-shot, and fine-tuning on 1%, 10%, and 100%
of the target training pool. Each fraction arm restarts from the
pretrained weights so arms are independent. Metrics are reported
overall and per region class; the expectation encoded by the cohort
generator is that promoter/enhancer transfer degrades gracefully while
imprinted DMRs and repeats stay poor until substantial target data is
available.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from epigenetics.predict.model import SequenceCNN
from epigenetics.predict.train import TrainConfig, predict_dataset, train_model
from epigenetics.predict.windows import CpGWindowDataset
from epigenetics.xspecies.cohort import CrossSpeciesCohort


@dataclass(frozen=True)
class TransferConfig:
    fractions: tuple[float, ...] = (0.0, 0.01, 0.1, 1.0)
    pretrain_epochs: int = 3
    finetune_epochs: int = 2
    batch_size: int = 32
    lr: float = 1e-3
    ft_lr: float = 2e-4  # lower than pretrain: fine-tuning must not erase source features
    weight_decay: float = 1e-4
    eval_fraction: float = 0.25
    min_ft_regions: int = 4
    channels: tuple[int, ...] = (32, 64, 128)
    seed: int = 0
    device: str = "cpu"


@dataclass
class ArmResult:
    """One fine-tuning-fraction arm of the transfer experiment."""

    fraction: float
    n_ft_regions: int
    mae: float
    rmse: float
    pearson_r: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class TransferResult:
    direction: str
    n_eval_regions: int
    n_train_pool_regions: int
    window_bp: int
    arms: list[ArmResult] = field(default_factory=list)
    pretrain_history: list[dict] = field(default_factory=list)


def _weighted_metrics(pred: np.ndarray, target: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    w = np.asarray(weight, dtype=np.float64)
    w = np.where(w > 0, w, 0.0)
    denom = w.sum()
    if denom <= 0:
        return {"mae": float("nan"), "rmse": float("nan"), "pearson_r": float("nan")}
    err = pred - target
    mae = float(np.sum(np.abs(err) * w) / denom)
    rmse = float(np.sqrt(np.sum(err**2 * w) / denom))
    # weighted pearson
    mw = np.sum(pred * w) / denom
    tw = np.sum(target * w) / denom
    cov = np.sum((pred - mw) * (target - tw) * w) / denom
    vp = np.sum((pred - mw) ** 2 * w) / denom
    vt = np.sum((target - tw) ** 2 * w) / denom
    r = float(cov / np.sqrt(vp * vt)) if vp > 0 and vt > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "pearson_r": r}


def _arm_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    classes: np.ndarray,
) -> ArmResult:
    overall = _weighted_metrics(pred, target, weight)
    per_class: dict[str, dict[str, float]] = {}
    for cls in sorted(set(classes.tolist())):
        mask = classes == cls
        m = _weighted_metrics(pred[mask], target[mask], weight[mask])
        m["n_items"] = float(mask.sum())
        per_class[str(cls)] = m
    return ArmResult(
        fraction=-1.0,  # filled by caller
        n_ft_regions=0,
        mae=overall["mae"],
        rmse=overall["rmse"],
        pearson_r=overall["pearson_r"],
        per_class=per_class,
    )


def run_transfer(
    cohort: CrossSpeciesCohort,
    *,
    direction: str = "human->mouse",
    mapped_region_idx: np.ndarray | None = None,
    config: TransferConfig | None = None,
) -> TransferResult:
    """Run the zero-shot + fine-tuning-fraction transfer experiment.

    ``direction`` is ``"human->mouse"`` or ``"mouse->human"``.
    ``mapped_region_idx`` restricts both evaluation and the
    fine-tuning pool to regions with reliable orthology (as called by
    ``xspecies.orthology.map_window``); ``None`` uses all regions.
    Evaluation always holds out ``config.eval_fraction`` of the pool.
    """
    cfg = config or TransferConfig()
    rng = np.random.default_rng(cfg.seed)
    source, target = direction.split("->")
    src = cohort.human if source == "human" else cohort.mouse
    tgt = cohort.mouse if target == "mouse" else cohort.human

    eligible = (
        np.arange(len(tgt.cpg_table), dtype=np.int64)
        if mapped_region_idx is None
        else np.asarray(mapped_region_idx, dtype=np.int64)
    )
    perm = rng.permutation(eligible)
    n_eval = max(1, round(len(eligible) * cfg.eval_fraction))
    eval_regions = perm[:n_eval]
    eval_set = {int(i) for i in eval_regions}
    train_pool = np.array([i for i in perm if int(i) not in eval_set], dtype=np.int64)

    window_bp = cohort.config.window_bp
    src_items, _ = src.window_items(window_bp=window_bp)
    src_ds = CpGWindowDataset(src_items)
    window_len = len(src_items[0].seq)

    # SequenceCNN draws its initial weights from the global torch RNG and
    # train_model seeds only after the model exists: without this the first
    # direction starts from a process-dependent init and later directions
    # inherit whatever state the previous arms left behind.
    torch.manual_seed(cfg.seed)
    model = SequenceCNN(window_len=window_len, channels=cfg.channels)
    pretrain_cfg = TrainConfig(
        epochs=cfg.pretrain_epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        device=cfg.device,
        seed=cfg.seed,
    )
    pretrain = train_model(model, src_ds, config=pretrain_cfg)
    pretrained = copy.deepcopy(model)

    tgt_items, tgt_item_regions = tgt.window_items(np.asarray(eval_regions, dtype=np.int64), window_bp=window_bp)
    eval_ds = CpGWindowDataset(tgt_items)
    classes = tgt.cpg_table["region_class"].to_numpy()[tgt_item_regions]

    result = TransferResult(
        direction=direction,
        n_eval_regions=len(eval_regions),
        n_train_pool_regions=len(train_pool),
        window_bp=window_bp,
        pretrain_history=pretrain.history,
    )

    for fraction in sorted(cfg.fractions):
        arm_model = copy.deepcopy(pretrained)
        n_ft = 0
        if fraction > 0:
            n_ft = min(
                len(train_pool),
                max(cfg.min_ft_regions, int(np.ceil(fraction * len(train_pool)))),
            )
            ft_regions = rng.choice(train_pool, size=n_ft, replace=False)
            ft_items, _ = tgt.window_items(ft_regions, window_bp=window_bp)
            ft_ds = CpGWindowDataset(ft_items)
            ft_cfg = TrainConfig(
                epochs=cfg.finetune_epochs,
                batch_size=cfg.batch_size,
                lr=cfg.ft_lr,
                weight_decay=cfg.weight_decay,
                device=cfg.device,
                seed=cfg.seed,
            )
            train_model(arm_model, ft_ds, config=ft_cfg)
        pred, target, weight = predict_dataset(arm_model, eval_ds, batch_size=cfg.batch_size * 4, device=cfg.device)
        arm = _arm_metrics(pred, target, weight, classes)
        arm.fraction = fraction
        arm.n_ft_regions = n_ft
        result.arms.append(arm)

    return result
