"""Perturbation-response demo + benchmark (PIX-5244).

Runs leave-regulator-out evaluation on the synthetic perturbation
cohort (real CRISPRi/a screens are ops-gated — see
dataset_catalog.yaml):

1. ``PerturbCohort.generate`` builds loci x regulators x contexts x
   reps delta-beta observations from a known effect model with
   planted failure modes (context-dependent gain, paralog
   compensation, unpredictable HDAC/KAT + cohesin/CTCF families);
2. ``leave_regulator_out`` trains the response MLP on all but one
   regulator and predicts the held-out regulator's deltas;
3. metrics per regulator and per family vs zero-delta, family-mean,
   and sign-prior baselines;
4. writes BenchmarkResult JSONs + a markdown report.

Usage:
    uv run python -m epigenetics.scripts.perturb_demo \
        --out docs/research/epigenetics/13-perturbation-response.md \
        --results-dir epigenetics/results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.perturb.cohort import PerturbCohort, PerturbCohortConfig
from epigenetics.perturb.lro import LROConfig, leave_regulator_out


def _small_config(seed: int) -> PerturbCohortConfig:
    return PerturbCohortConfig(n_loci=240, reps=2, seed=seed)


def _family_md(result) -> str:
    lines = [
        "| family | regulators | model MAE | sign acc | zero MAE | family-mean MAE | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in result.families:
        sign = f"{f.model_sign_acc:.3f}" if f.model_sign_acc == f.model_sign_acc else "n/a"
        lines.append(
            f"| {f.family} | {f.n_regulators} | {f.model_mae:.4f} | {sign} | "
            f"{f.zero_mae:.4f} | {f.family_mean_mae:.4f} | {f.verdict} |"
        )
    return "\n".join(lines)


def _regulator_md(result) -> str:
    lines = [
        "| regulator | family | model MAE | sign acc | r | zero MAE | family-mean MAE |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result.regulators:
        sign = f"{r.model_sign_acc:.3f}" if r.model_sign_acc == r.model_sign_acc else "n/a"
        pear = f"{r.model_pearson:.3f}" if r.model_pearson == r.model_pearson else "n/a"
        lines.append(
            f"| {r.regulator} | {r.family} | {r.model_mae:.4f} | {sign} | {pear} | "
            f"{r.zero_mae:.4f} | {r.family_mean_mae:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/research/epigenetics/13-perturbation-response.md")
    ap.add_argument("--results-dir", default="epigenetics/results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()

    cohort = PerturbCohort.generate(_small_config(args.seed))
    n_obs = len(cohort.responses)
    print(f"cohort: {len(cohort.loci)} loci x {cohort.config.contexts} contexts x reps -> {n_obs} observations")

    cfg = LROConfig(epochs=args.epochs, seed=args.seed)
    result = leave_regulator_out(cohort, config=cfg)
    for f in result.families:
        sign = f"{f.model_sign_acc:.3f}" if f.model_sign_acc == f.model_sign_acc else "n/a"
        print(
            f"  {f.family:15s} mae={f.model_mae:.4f} sign={sign} "
            f"zero={f.zero_mae:.4f} fm={f.family_mean_mae:.4f} -> {f.verdict}"
        )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "cohort": "synthetic_perturb_v1",
        "config": _small_config(args.seed).__dict__,
        "lro": {"epochs": cfg.epochs, "feature_dim": result.feature_dim},
    }
    mhash = manifest_hash(manifest)
    for fam in result.families:
        rec = BenchmarkResult(
            task="perturbation_response",
            split_id=f"perturb_lro_{fam.family}_seed{args.seed}",
            split_type="leave_regulator_out",
            seed=args.seed,
            model="response_mlp",
            metric_values={
                "mae": fam.model_mae,
                "sign_accuracy": fam.model_sign_acc if fam.model_sign_acc == fam.model_sign_acc else 0.0,
                "zero_mae": fam.zero_mae,
                "family_mean_mae": fam.family_mean_mae,
            },
            manifest_hash=mhash,
            dataset_ref="synthetic_perturb_v1",
            notes=f"family={fam.family} verdict={fam.verdict} n_regulators={fam.n_regulators}",
        )
        save_result(rec, results_dir / f"perturb_{fam.family}.json")

    predictable = [f.family for f in result.families if f.verdict == "predictable"]
    weak = [f.family for f in result.families if f.verdict == "weak"]
    unpredictable = [f.family for f in result.families if f.verdict == "unpredictable"]

    md = f"""# Chromatin-regulator perturbation response (PIX-5244)

Synthetic perturbation cohort (`synthetic_perturb_v1`): {len(cohort.loci)}
loci x {len(cohort.config.contexts)} contexts x {cohort.config.reps} reps
= {n_obs} observations, seed {args.seed}. Real CRISPRi/a screens are
ops-gated downloads (`dataset_catalog.yaml`); the cohort encodes a known
effect model with planted failure modes so leave-regulator-out has
ground truth.

Evaluation is **leave-regulator-out**: for each of the {len(result.regulators)}
registry regulators, the response MLP trains on every other regulator and
predicts the held-out regulator's delta-beta across all loci and contexts.
Features are locus attributes + context + *family-level* regulator prior;
regulator identity is excluded so the split tests family-rule
generalization, not memorization.

## Per-family results

{_family_md(result)}

## Per-regulator results

{_regulator_md(result)}

## Interpretation

- **Predictable families** ({", ".join(predictable) or "none"}): the model
  beats predicting no change and gets direction right on held-out
  regulators. These are the only families where directional claims are
  warranted.
- **Weak families** ({", ".join(weak) or "none"}): real but modest signal —
  report magnitude cautiously, direction only where sign accuracy is high.
- **Unpredictable families** ({", ".join(unpredictable) or "none"}): model
  is no better than predicting zero change. Their true effects in this
  cohort are context-random noise (HDAC/KAT and cohesin/CTCF act on
  accessibility/chromatin, not directly on 5mC) — **no causal or
  directional language should be used for these families**.
- The family-mean baseline is competitive with the MLP throughout:
  family sign + average magnitude captures most of the learnable
  signal; locus susceptibility conditioning adds a smaller increment.
  On real data this gap should widen with more loci and contexts.
- Planted failure modes exercised: context-dependent gain (TET1/TET3,
  HDAC/KAT), paralog compensation (DNMT3A/3B), and the two
  unpredictable families. Real-data equivalents — cell-type
  specificity, genetic compensation, indirect mechanisms — will be
  harder, not easier.
- These are synthetic-cohort numbers validating the harness and the
  honesty of the LRO protocol, not real perturbation predictability.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out} and {len(result.families)} result records (manifest {mhash[:12]})")


if __name__ == "__main__":
    main()
