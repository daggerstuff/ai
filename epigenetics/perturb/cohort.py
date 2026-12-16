"""Synthetic perturbation-response cohort (PIX-5244).

Real CRISPRi/a screens are ops-gated downloads (see
``dataset_catalog.yaml``). This generator produces the quantity the
benchmark needs — a (locus x regulator x context) delta-beta tensor
with a *known* effect model — so leave-regulator-out evaluation has
ground truth and failure modes are planted, not assumed:

- susceptibility is higher at promoter/CpG-island loci;
- each family has an expected sign and a potency scale; DNMT/TET/
  Polycomb produce real signal, HDAC/KAT and cohesin/CTCF are planted
  as near-unpredictable (their true deltas are context-random noise);
- context-dependent regulators get a per-context gain drawn once, so
  cell-type specificity is real in the data;
- paralog compensation (DNMT3A/3B) blunts magnitude;
- replicate observations share the true delta plus measurement noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from epigenetics.perturb.regulators import (
    FAMILY_COHESIN_CTCF,
    FAMILY_HDAC_KAT,
    REGULATORS,
    Regulator,
)
from epigenetics.predict.data import _density_class

# families whose methylation effect is planted as unpredictable:
# their deltas are pure context-random noise around zero
UNPREDICTABLE_FAMILIES = frozenset({FAMILY_HDAC_KAT, FAMILY_COHESIN_CTCF})

_FAMILY_SCALE = {
    "dnmt": 1.0,
    "tet": 0.9,
    "polycomb": 0.6,
    "hdac_kat": 0.15,
    "cohesin_ctcf": 0.1,
}
_FAMILY_SIGN = {"dnmt": -1.0, "tet": 1.0, "polycomb": -0.6, "hdac_kat": 0.0, "cohesin_ctcf": 0.0}

_PROMOTER_TSS = 2000
_PROMOTER_FRACTION = 0.2


@dataclass(frozen=True)
class PerturbCohortConfig:
    n_loci: int = 240
    contexts: tuple[str, ...] = ("ctx_a", "ctx_b", "ctx_c")
    reps: int = 2
    seed: int = 0
    baseline_noise_sd: float = 0.3  # logit-scale baseline variation
    context_offset_sd: float = 0.4  # per-context baseline shift
    meas_noise_sd: float = 0.03  # replicate measurement noise on delta-beta
    locus_noise_sd: float = 0.05  # per-(locus,regulator) effect noise (logit)
    unpredictable_sd: float = 0.4  # logit-scale noise for unpredictable families
    context_gain_lo: float = 0.4
    context_gain_hi: float = 1.6


@dataclass
class PerturbCohort:
    """Loci + contexts + observed delta-beta responses."""

    config: PerturbCohortConfig
    loci: pd.DataFrame
    baselines: pd.DataFrame  # locus_id x context -> beta_base, baseline_logit
    responses: pd.DataFrame  # locus_id x regulator x context x rep -> delta_beta

    _baseline_map: dict[tuple[str, str], float] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._baseline_map.update({(r.locus_id, r.context): float(r.beta_base) for r in self.baselines.itertuples()})

    def baseline_beta(self, locus_id: str, context: str) -> float:
        """Baseline beta for a locus-context pair."""
        return self._baseline_map[(locus_id, context)]

    @classmethod
    def generate(cls, config: PerturbCohortConfig | None = None) -> PerturbCohort:
        cfg = config or PerturbCohortConfig()
        rng = np.random.default_rng(cfg.seed)

        loci = _make_loci(cfg, rng)
        ctx_offsets = {c: float(rng.normal(0, cfg.context_offset_sd)) for c in cfg.contexts}
        ctx_gain = {
            (r.name, c): (float(rng.uniform(cfg.context_gain_lo, cfg.context_gain_hi)) if r.context_dependent else 1.0)
            for r in REGULATORS
            for c in cfg.contexts
        }
        locus_noise = {
            (i, r.name): float(rng.normal(0, cfg.locus_noise_sd)) for i in range(len(loci)) for r in REGULATORS
        }

        base_rows = []
        base_logit_map: dict[tuple[int, str], float] = {}
        for i, row in loci.iterrows():
            for c in cfg.contexts:
                base_logit = _baseline_logit(row, ctx_offsets[c], rng, cfg)
                base_logit_map[(int(i), c)] = base_logit
                base_rows.append(
                    {
                        "locus_id": row["locus_id"],
                        "context": c,
                        "baseline_logit": base_logit,
                        "beta_base": 1.0 / (1.0 + np.exp(-base_logit)),
                    }
                )
        baselines = pd.DataFrame(base_rows)

        state = _EffectState(ctx_gain=ctx_gain, locus_noise=locus_noise, cfg=cfg, rng=rng)
        resp_rows = []
        for i, row in loci.iterrows():
            for c in cfg.contexts:
                base_logit = base_logit_map[(int(i), c)]
                beta_base = 1.0 / (1.0 + np.exp(-base_logit))
                for reg in REGULATORS:
                    true_dlogit = _true_delta_logit(reg, row, int(i), c, state)
                    beta_pert = 1.0 / (1.0 + np.exp(-(base_logit + true_dlogit)))
                    true_delta = beta_pert - beta_base
                    for rep in range(cfg.reps):
                        resp_rows.append(
                            {
                                "locus_id": row["locus_id"],
                                "regulator": reg.name,
                                "family": reg.family,
                                "context": c,
                                "rep": rep,
                                "delta_beta": true_delta + float(rng.normal(0, cfg.meas_noise_sd)),
                                "true_delta_beta": true_delta,
                            }
                        )

        return cls(
            config=cfg,
            loci=loci,
            baselines=baselines,
            responses=pd.DataFrame(resp_rows),
        )


def _make_loci(cfg: PerturbCohortConfig, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(cfg.n_loci):
        local_cpg = int(rng.poisson(6))
        gc = float(rng.uniform(0.2, 0.6))
        tss = int(rng.integers(0, 120_000))
        if rng.random() < _PROMOTER_FRACTION:
            tss = int(rng.integers(0, _PROMOTER_TSS))
        rows.append(
            {
                "locus_id": f"locus_{i:04d}",
                "local_cpg_count": local_cpg,
                "gc_content": gc,
                "tss_distance": tss,
                "density_class": _density_class(local_cpg),
                "promoter": bool(tss <= _PROMOTER_TSS),
            }
        )
    loci = pd.DataFrame(rows)
    # susceptibility: high at CpG islands / promoters, low in open sea
    loci["susceptibility"] = 1.0 / (
        1.0
        + np.exp(
            -(
                0.35 * (loci["local_cpg_count"] - 6)
                + 1.2 * loci["promoter"].astype(float)
                - 0.8 * (loci["density_class"] == "open_sea").astype(float)
            )
        )
    )
    return loci


def _baseline_logit(row: pd.Series, ctx_offset: float, rng: np.random.Generator, cfg: PerturbCohortConfig) -> float:
    score = 0.02 * row["local_cpg_count"] + 0.8 * row["gc_content"]
    return float(1.2 * score + ctx_offset + rng.normal(0, cfg.baseline_noise_sd))


@dataclass
class _EffectState:
    """Drawn random effects shared across the cohort's response tensor."""

    ctx_gain: dict
    locus_noise: dict
    cfg: PerturbCohortConfig
    rng: np.random.Generator


def _true_delta_logit(
    reg: Regulator,
    row: pd.Series,
    locus_idx: int,
    context: str,
    state: _EffectState,
) -> float:
    """Ground-truth logit-scale delta for one (locus, regulator, context)."""
    if reg.family in UNPREDICTABLE_FAMILIES:
        return float(state.rng.normal(0, state.cfg.unpredictable_sd))
    return (
        _FAMILY_SIGN[reg.family]
        * _FAMILY_SCALE[reg.family]
        * reg.potency
        * float(row["susceptibility"])
        * state.ctx_gain[(reg.name, context)]
        * (1.0 - 0.5 * reg.compensation)
        + state.locus_noise[(locus_idx, reg.name)]
    )
