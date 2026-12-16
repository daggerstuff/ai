"""Leave-regulator-out evaluation for perturbation response (PIX-5244).

For every regulator in the registry, the model trains on all other
regulators' observations and predicts the held-out regulator's deltas
across all loci and contexts. This is the split that matters: holding
out loci only would let the model memorize locus effects; holding out
the regulator tests whether family-level rules generalize to unseen
perturbations.

Baselines reported alongside:

- ``zero``: predict no change (delta = 0);
- ``family_mean``: per-(family, context) mean delta from the training
  fold, applied to the held-out regulator — the strongest label-free
  baseline;
- ``sign_prior``: predict sign(family_prior) * mean |delta| per family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from epigenetics.perturb.cohort import PerturbCohort
from epigenetics.perturb.model import ResponseMLP, encode_frame, feature_names
from epigenetics.perturb.regulators import REGULATOR_FAMILIES, REGULATORS, family_prior

_SIGN_EPS = 0.02
_VAR_EPS = 1e-9
_VERDICT_NO_LEARNING = 0.95
_VERDICT_PREDICTABLE_IMPROVEMENT = 0.8
_VERDICT_MIN_SIGN_ACC = 0.7  # |delta| below this is treated as no-effect for sign accuracy


@dataclass(frozen=True)
class LROConfig:
    epochs: int = 6
    batch_size: int = 256
    lr: float = 1e-3
    hidden: int = 64
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "cpu"


@dataclass
class RegulatorResult:
    regulator: str
    family: str
    n_obs: int
    model_mae: float
    model_sign_acc: float
    model_pearson: float
    zero_mae: float
    family_mean_mae: float
    family_mean_sign_acc: float
    sign_prior_mae: float


@dataclass
class FamilyResult:
    family: str
    n_regulators: int
    model_mae: float
    model_sign_acc: float
    zero_mae: float
    family_mean_mae: float
    verdict: str  # "predictable" | "weak" | "unpredictable"


@dataclass
class LROResult:
    config: LROConfig
    regulators: list[RegulatorResult]
    families: list[FamilyResult]
    feature_dim: int


def _sign_acc(pred: np.ndarray, true: np.ndarray) -> float:
    mask = np.abs(true) > _SIGN_EPS
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(pred[mask]) == np.sign(true[mask])))


def _pearson(pred: np.ndarray, true: np.ndarray) -> float:
    if pred.std() < _VAR_EPS or true.std() < _VAR_EPS:
        return float("nan")
    return float(np.corrcoef(pred, true)[0, 1])


def _train_fold(x_train: np.ndarray, y_train: np.ndarray, cfg: LROConfig) -> ResponseMLP:
    torch.manual_seed(cfg.seed)
    model = ResponseMLP(input_dim=x_train.shape[1], hidden=cfg.hidden).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()
    xt = torch.from_numpy(x_train).to(cfg.device)
    yt = torch.from_numpy(y_train).to(cfg.device)
    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    model.train()
    for _ in range(cfg.epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


def _predict(model: ResponseMLP, x_test: np.ndarray, cfg: LROConfig) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(x_test).to(cfg.device)
        return model(xt).cpu().numpy()


def _family_mean_predictions(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Per-(family, context) train mean delta applied to test rows."""
    means = train_df.groupby(["family", "context"])["delta_beta"].mean()
    global_mean = float(train_df["delta_beta"].mean())
    out = np.zeros(len(test_df))
    for k, row in enumerate(test_df.itertuples()):
        key = (row.family, row.context)
        out[k] = float(means.get(key, global_mean))
    return out


def _sign_prior_predictions(test_df: pd.DataFrame) -> np.ndarray:
    """sign(family expected direction) * conservative fixed magnitude."""
    out = np.zeros(len(test_df))
    for k, row in enumerate(test_df.itertuples()):
        sign, _ = family_prior(row.family)
        out[k] = float(sign) * 0.05  # conservative fixed magnitude
    return out


def leave_regulator_out(cohort: PerturbCohort, *, config: LROConfig | None = None) -> LROResult:
    """Run leave-one-regulator-out evaluation over the whole registry."""
    cfg = config or LROConfig()
    contexts = cohort.config.contexts
    x_all, y_all = encode_frame(cohort.responses, cohort.loci, cohort.baselines, contexts)
    resp = cohort.responses.reset_index(drop=True)
    regulators: list[RegulatorResult] = []

    for reg in REGULATORS:
        test_mask = (resp["regulator"] == reg.name).to_numpy()
        train_mask = ~test_mask
        model = _train_fold(x_all[train_mask], y_all[train_mask], cfg)
        pred = _predict(model, x_all[test_mask], cfg)
        true = y_all[test_mask]
        test_df = resp[test_mask]

        fm_pred = _family_mean_predictions(resp[train_mask], test_df)
        sp_pred = _sign_prior_predictions(test_df)
        zero_mae = float(np.mean(np.abs(true)))

        regulators.append(
            RegulatorResult(
                regulator=reg.name,
                family=reg.family,
                n_obs=int(test_mask.sum()),
                model_mae=float(np.mean(np.abs(pred - true))),
                model_sign_acc=_sign_acc(pred, true),
                model_pearson=_pearson(pred, true),
                zero_mae=zero_mae,
                family_mean_mae=float(np.mean(np.abs(fm_pred - true))),
                family_mean_sign_acc=_sign_acc(fm_pred, true),
                sign_prior_mae=float(np.mean(np.abs(sp_pred - true))),
            )
        )

    families = _aggregate_families(regulators)
    return LROResult(
        config=cfg,
        regulators=regulators,
        families=families,
        feature_dim=len(feature_names()),
    )


def _aggregate_families(regs: list[RegulatorResult]) -> list[FamilyResult]:
    out = []
    for family in REGULATOR_FAMILIES:
        members = [r for r in regs if r.family == family]
        if not members:
            continue
        model_mae = float(np.mean([r.model_mae for r in members]))
        zero_mae = float(np.mean([r.zero_mae for r in members]))
        fm_mae = float(np.mean([r.family_mean_mae for r in members]))
        sign_accs = [r.model_sign_acc for r in members if not np.isnan(r.model_sign_acc)]
        model_sign = float(np.mean(sign_accs)) if sign_accs else float("nan")
        # verdict semantics:
        # - unpredictable: model is no better than predicting zero change
        #   (ratio ~1 means it learned nothing beyond the mean)
        # - predictable: beats zero-delta clearly AND gets direction right
        # - weak: improves on zero but fails one of those bars
        improvement = model_mae / zero_mae if zero_mae > 0 else 1.0
        if improvement >= _VERDICT_NO_LEARNING:
            verdict = "unpredictable"
        elif improvement < _VERDICT_PREDICTABLE_IMPROVEMENT and model_sign > _VERDICT_MIN_SIGN_ACC:
            verdict = "predictable"
        else:
            verdict = "weak"
        out.append(
            FamilyResult(
                family=family,
                n_regulators=len(members),
                model_mae=model_mae,
                model_sign_acc=model_sign,
                zero_mae=zero_mae,
                family_mean_mae=fm_mae,
                verdict=verdict,
            )
        )
    return out
