"""Clock stress-test demo (PIX-5243).

Builds a synthetic cohort in which bulk beta is a *mixture*: a
proportion-weighted combination of cell-type reference betas plus a
minimum-norm age signal aligned to all four clock coefficient rows,
plus tissue/batch/noise. Cell proportions drift with age, so a
composition-only ridge control has real signal to find — that control
is the bar every clock must beat.

Emits:

- per-clock metrics raw, after composition residualisation of beta,
  after ComBat batch correction, and after prediction-level
  composition residualisation
- leave-one-cohort-out composition-control predictions and metrics
- calibration tables and error-by-age tables per tissue
- a verdict table labelling clocks that fail to beat the control
- BenchmarkResult records + a markdown report

Run: ``uv run python -m epigenetics.scripts.clock_stress_demo``
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.clocks import (
    ClockEvalOptions,
    evaluate_clock,
    list_clocks,
    load_clock,
    score_all,
    stratified_evaluation,
)
from epigenetics.clocks.models import ClockModel
from epigenetics.deconv import ReferencePanel, SyntheticPanelConfig, nnls_deconvolve, synthetic_panel
from epigenetics.deconv.evaluate import evaluate as deconv_evaluate
from epigenetics.qc.combat import combat
from epigenetics.stress import (
    CompositionControl,
    calibration_table,
    error_by_group,
    residualize_on_covariates,
    residualize_vector,
    verdict_rows,
)

OUT_RESULTS = Path("epigenetics/results")
OUT_REPORT = Path("docs/research/epigenetics/11-clock-stress-tests.md")
OUT_TABLES = Path("epigenetics/reports/clock_stress_tables.md")

TISSUES = ["blood", "brain", "liver", "buccal"]
COHORTS = ["cohort_A", "cohort_B", "cohort_C"]
CELL_TYPES = ["stromal", "immune", "epithelial", "vascular", "neural", "other"]
IMMUNE_IDX = CELL_TYPES.index("immune")
SAMPLES_PER_CELL = 15
REPS_PER_COHORT = 2
AGE_RANGE = (20, 80)
SEED = 5243

# mixture weight of the cell-type component vs sample-specific base
COMPOSITION_WEIGHT = 0.6
# immune proportion grows ~this factor per 30 years of age
IMMUNE_AGE_DRIFT = 0.9


def _clock_probe_union(clocks: list[ClockModel]) -> list[str]:
    return sorted({p for c in clocks for p in c.cpg_coefs})


def _reference_panel(probes: list[str], seed: int) -> ReferencePanel:
    """Synthetic cell-type panel re-indexed onto the clock probe union."""
    cfg = SyntheticPanelConfig(
        n_sites=len(probes),
        cell_types=CELL_TYPES,
        n_signature_sites=120,
        seed=seed,
    )
    base = synthetic_panel(cfg)
    betas = base.betas.copy()
    betas.index = pd.Index(probes, name="probe")
    manifest = {
        "version": "clock_stress_panel_v1",
        "provenance": "synthetic_panel() re-indexed onto clock probe union; development fixture",
        "params": dict(base.manifest.get("params", {})),
    }
    return ReferencePanel(betas=betas, manifest=manifest)


def _true_proportions(
    meta: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Dirichlet proportions per sample; immune share drifts with age."""
    tissue_alpha = {
        "blood": [1.0, 4.0, 0.5, 1.0, 0.2, 1.5],
        "brain": [1.5, 0.5, 0.3, 1.0, 3.0, 1.0],
        "liver": [2.5, 1.5, 2.5, 1.5, 0.2, 1.0],
        "buccal": [2.0, 1.0, 3.0, 0.8, 0.1, 1.5],
    }
    rows = []
    for _, s in meta.iterrows():
        alpha = np.array(tissue_alpha[s["tissue"]], dtype=float)
        alpha[IMMUNE_IDX] *= math.exp(IMMUNE_AGE_DRIFT * (s["age"] - 50.0) / 30.0)
        rows.append(rng.dirichlet(alpha))
    return pd.DataFrame(rows, index=meta["sample_id"], columns=pd.Index(CELL_TYPES, name="cell_type"))


def stress_cohort(
    *,
    seed: int = SEED,
    tissues: list[str] | None = None,
    cohorts: list[str] | None = None,
    samples_per_cell: int = SAMPLES_PER_CELL,
    reps_per_cohort: int = REPS_PER_COHORT,
) -> tuple[pd.DataFrame, pd.DataFrame, ReferencePanel, pd.DataFrame]:
    """Return (beta probes x samples, metadata, panel, true proportions).

    Beta = clip((1-w)*base + w*(panel @ props) + age_signal + tissue +
    batch + noise), where ``age_signal`` is the minimum-norm solution
    making every clock's linear predictor hit the sample's age target
    given the mixture background — the same construction as
    ``age_clock_demo.synthetic_cohort``, extended with composition.
    """
    tissues = tissues or TISSUES
    cohorts = cohorts or COHORTS
    rng = np.random.default_rng(seed)
    clocks = [load_clock(n) for n in list_clocks()]
    probes = _clock_probe_union(clocks)
    pidx = {p: i for i, p in enumerate(probes)}
    n_probes = len(probes)
    panel = _reference_panel(probes, seed)

    rows = []
    for tissue in tissues:
        for cohort in cohorts:
            for rep in range(reps_per_cohort):
                for i in range(samples_per_cell):
                    rows.append(
                        {
                            "sample_id": f"{tissue}_{cohort}_r{rep}_{i:02d}",
                            "tissue": tissue,
                            "cohort": cohort,
                            "batch": f"{cohort}_rep{rep}",
                            "sex": rng.choice(["F", "M"]),
                            "age": float(rng.uniform(*AGE_RANGE)),
                        }
                    )
    meta = pd.DataFrame(rows)
    n = len(meta)

    props_true = _true_proportions(meta, rng)

    # mixture background: convex combination of cell-type betas
    panel_mat = panel.matrix  # sites x types
    mix = panel_mat @ props_true.to_numpy().T  # sites x samples
    base = rng.beta(0.7, 0.7, size=(n_probes, 1))
    background = (1 - COMPOSITION_WEIGHT) * base + COMPOSITION_WEIGHT * mix

    # age signal: minimum-norm perturbation hitting each clock's target
    coef_mat = np.zeros((len(clocks), n_probes))
    intercepts = np.zeros(len(clocks))
    for ci, clock in enumerate(clocks):
        intercepts[ci] = clock.intercept
        for probe, coef in clock.cpg_coefs.items():
            coef_mat[ci, pidx[probe]] = coef

    ages = meta["age"].to_numpy()
    female = meta["sex"].map(lambda s: 1.0 if s == "F" else 0.0).to_numpy()
    targets = np.empty((len(clocks), n))
    for ci, clock in enumerate(clocks):
        desired = np.array([_trafo(a) for a in ages]) if clock.transform == "anti_trafo" else ages.copy()
        covar = sum(coef * (female if name == "female" else ages) for name, coef in clock.covariate_coefs.items())
        targets[ci] = desired - intercepts[ci] - covar

    pinv = coef_mat.T @ np.linalg.inv(coef_mat @ coef_mat.T)
    signal = pinv @ (targets - coef_mat @ background)

    tissue_idx = meta["tissue"].astype("category").cat.codes.to_numpy()
    batch_idx = meta["batch"].astype("category").cat.codes.to_numpy()
    tissue_effect = rng.normal(0, 0.03, size=(len(tissues), n_probes))
    batch_effect = rng.normal(0, 0.05, size=(int(batch_idx.max()) + 1, n_probes))

    beta = (
        background
        + signal
        + tissue_effect[tissue_idx].T
        + batch_effect[batch_idx].T
        + rng.normal(0, 0.02, size=background.shape)
    )
    beta = np.clip(beta, 0.0, 1.0)
    beta_df = pd.DataFrame(beta, index=pd.Index(probes, name="probe"), columns=meta["sample_id"])
    return beta_df, meta, panel, props_true


def _trafo(age: float, adult_age: float = 20.0) -> float:
    """Horvath forward transform (inverse of anti_trafo)."""
    if age <= adult_age:
        return math.log(age + 1) - math.log(adult_age + 1)
    return (age - adult_age) / (adult_age + 1)


def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) and not math.isnan(v) else "n/a"


@dataclass
class StressRun:
    """Everything the report and result records need from one cohort run."""

    beta: pd.DataFrame
    meta: pd.DataFrame
    panel: ReferencePanel
    props_est: pd.DataFrame
    clocks: list[ClockModel]
    ages: pd.Series
    preds_raw: pd.DataFrame
    all_metrics: dict[str, dict[str, dict]]
    cohort_res: dict
    tissue_res: dict
    control_metrics: dict
    control_oof: pd.Series
    deconv_ev: dict
    mhash: str
    seed: int


def _score_ablation_arms(
    beta: pd.DataFrame,
    meta: pd.DataFrame,
    clocks: list[ClockModel],
    ages: pd.Series,
    props_est: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, dict]], dict, dict]:
    """Score every clock under each ablation arm.

    Returns (eval_sets, all_metrics, cohort_res, tissue_res).
    """
    options = ClockEvalOptions()
    meta_idx = meta.set_index("sample_id")
    female = meta_idx["sex"].map(lambda s: 1.0 if s == "F" else 0.0)
    combat_cov = pd.DataFrame({"age": meta_idx["age"].astype(float), "female": female})

    preds_raw = score_all(beta, meta, clocks, options=options)
    beta_no_comp = residualize_on_covariates(beta, props_est)
    preds_no_comp = score_all(beta_no_comp, meta, clocks, options=options)
    combat_res = combat(beta, meta_idx["batch"], covariates=combat_cov)
    preds_combat = score_all(combat_res.adjusted, meta, clocks, options=options)

    preds_predres = preds_raw.copy()
    for c in clocks:
        preds_predres[c.name] = residualize_vector(preds_raw[c.name], props_est)

    eval_sets = {
        "raw": preds_raw,
        "no_composition": preds_no_comp,
        "batch_corrected": preds_combat,
        "pred_residualised": preds_predres,
    }
    # pred_residualised is scored against age residualised on the same
    # covariates: both sides have the composition-explainable component
    # removed, so MAE measures signal *beyond* composition, not distance
    # to chronological age (a zero-mean residual can never hit it).
    age_resid = residualize_vector(ages, props_est)
    all_metrics = {}
    for arm, frame in eval_sets.items():
        truth = age_resid if arm == "pred_residualised" else ages
        all_metrics[arm] = {c.name: evaluate_clock(frame[c.name], truth) for c in clocks}
    cohort_res = stratified_evaluation(preds_raw, meta, clocks, options=ClockEvalOptions(group_col="cohort"))
    tissue_res = stratified_evaluation(preds_raw, meta, clocks, options=ClockEvalOptions(group_col="tissue"))
    return eval_sets, all_metrics, cohort_res, tissue_res


def _save_records(
    results_dir: Path,
    mhash: str,
    seed: int,
    records: list[tuple[str, dict, str]],
) -> None:
    for model, metrics, note in records:
        save_result(
            BenchmarkResult(
                task="age_prediction",
                split_id=f"clock_stress_seed{seed}",
                split_type="synthetic_stress",
                seed=seed,
                model=model,
                dataset_ref="clock_stress_cohort",
                metric_values={
                    "mae": metrics.get("mae", float("nan")),
                    "median_ae": metrics.get("median_ae", float("nan")),
                    "error_age_slope": metrics.get("error_age_slope", float("nan")),
                },
                manifest_hash=mhash,
                notes=note,
            ),
            results_dir / f"clockstress_{model}.json",
        )


def _manifest(seed: int, meta: pd.DataFrame, beta: pd.DataFrame, panel: ReferencePanel) -> dict:
    return {
        "generator": "epigenetics.scripts.clock_stress_demo.stress_cohort",
        "seed": seed,
        "tissues": TISSUES,
        "cohorts": COHORTS,
        "cell_types": CELL_TYPES,
        "n_samples": len(meta),
        "n_probes": len(beta.index),
        "composition_weight": COMPOSITION_WEIGHT,
        "immune_age_drift": IMMUNE_AGE_DRIFT,
        "panel_hash": panel.content_hash(),
    }


def _write_report(run: StressRun) -> None:
    meta, clocks, ages = run.meta, run.clocks, run.ages
    preds_raw, all_metrics = run.preds_raw, run.all_metrics
    meta_idx = meta.set_index("sample_id")
    deconv_summary = (
        json.dumps({k: round(v, 4) for k, v in run.deconv_ev.items() if isinstance(v, float)})
        if run.deconv_ev
        else "n/a"
    )
    lines = [
        "# Age-clock stress tests (PIX-5243)",
        "",
        f"n={len(meta)} samples, {len(run.beta.index)} probes (union of clock CpGs), "
        f"seed={run.seed}, manifest `{run.mhash[:12]}`",
        "",
        "Cohort: bulk beta is a proportion-weighted mixture of 6 cell-type "
        f"reference betas (NNLS-recoverable, deconv eval {deconv_summary}) "
        f"plus a minimum-norm age signal, tissue/batch effects, noise. "
        f"Immune proportion drifts with age (factor {IMMUNE_AGE_DRIFT} per 30y).",
        "",
        "## Verdict: clocks vs composition-only control",
        "",
    ]
    verdict = verdict_rows({c.name: all_metrics["raw"][c.name] for c in clocks}, run.control_metrics)
    lines += [
        "| Clock | MAE | Control MAE | delta vs control | Beats control? |",
        "|---|---|---|---|---|",
    ]
    for _, r in verdict.iterrows():
        verdict_text = "yes" if r["beats_control"] else "NO - composition explains it"
        lines.append(
            f"| {r['clock']} | {_fmt(r['mae'])} | {_fmt(r['control_mae'])} | "
            f"{_fmt(r['delta_vs_control'])} | {verdict_text} |"
        )
    losers = verdict.loc[~verdict["beats_control"], "clock"].tolist()
    loser_text = f" ({', '.join(losers)})." if losers else "."
    lines += [
        "",
        f"**{len(losers)} of {len(clocks)} clocks fail to beat the composition-only control**{loser_text}",
        "",
        "## Ablations (overall MAE)",
        "",
        "| Clock | raw | -composition (beta) | ComBat batch-corrected | -composition (prediction) |",
        "|---|---|---|---|---|",
    ]
    for c in clocks:
        name = c.name
        lines.append(
            f"| {name} | {_fmt(all_metrics['raw'][name]['mae'])} "
            f"| {_fmt(all_metrics['no_composition'][name]['mae'])} "
            f"| {_fmt(all_metrics['batch_corrected'][name]['mae'])} "
            f"| {_fmt(all_metrics['pred_residualised'][name]['mae'])} |"
        )
    lines += [
        "",
        "`-composition (beta)`: every probe residualised on estimated cell "
        "proportions before scoring. `pred_residualised`: the clock's "
        "prediction AND chronological age both residualised on proportions "
        "- MAE measures age signal beyond composition (truth is the "
        "composition-residualised age, not chronological age).",
        "",
        "## MAE by tissue",
        "",
        "| Tissue | " + " | ".join(c.name for c in clocks) + " |",
        "|---|" + "---|" * len(clocks),
    ]
    for tissue in sorted(meta["tissue"].unique()):
        cells = [_fmt(run.tissue_res[c.name]["by_group"].get(tissue, {}).get("mae", float("nan"))) for c in clocks]
        lines.append(f"| {tissue} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Worst-cohort MAE (cohort shift)",
        "",
        "| Clock | Worst cohort | Worst MAE | Overall MAE |",
        "|---|---|---|---|",
    ]
    for c in clocks:
        r = run.cohort_res[c.name]
        lines.append(f"| {c.name} | {r['worst_group']} | {_fmt(r['worst_group_mae'])} | {_fmt(r['overall']['mae'])} |")
    lines += _calibration_sections(preds_raw, clocks, ages)
    lines += _error_by_age_sections(preds_raw, clocks, ages, meta_idx)
    lines += [
        "## Notes",
        "",
        "- The cohort is synthetic: the age signal is planted along the "
        "clock coefficient rows, and composition carries age only through "
        "the immune-fraction drift. Real-data verdicts need real cohorts "
        "(ops-gated per dataset_catalog.yaml).",
        "- `no_composition` residualisation also removes any age signal "
        "that happens to live on composition-correlated probes - it is a "
        "strict lower bound on clock signal, not a fair re-estimation.",
        "- ComBat here preserves `age` as a covariate (standard practice); "
        "batch labels are the technical replicates nested in cohort.",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines))
    OUT_TABLES.write_text("\n".join(lines[:60]))


def _calibration_sections(preds_raw: pd.DataFrame, clocks: list[ClockModel], ages: pd.Series) -> list[str]:
    lines = ["## Calibration: mean predicted vs mean chronological age (deciles)", ""]
    for c in clocks:
        cal = calibration_table(preds_raw[c.name], ages)
        lines += [f"### {c.name}", "", "| bin | n | mean pred | mean age | MAE | <=10y |", "|---|---|---|---|---|---|"]
        for _, row in cal.iterrows():
            lines.append(
                f"| {row['bin']} | {row['n']} | {_fmt(row['mean_pred'])} | {_fmt(row['mean_age'])} "
                f"| {_fmt(row['mae'])} | {_fmt(row['coverage_10y'])} |"
            )
        lines.append("")
    return lines


def _error_by_age_sections(
    preds_raw: pd.DataFrame,
    clocks: list[ClockModel],
    ages: pd.Series,
    meta_idx: pd.DataFrame,
) -> list[str]:
    lines = ["## Error-by-age per tissue (MAE)", ""]
    tissue_groups = meta_idx["tissue"]
    for tissue in sorted(meta_idx["tissue"].unique()):
        lines += [f"### {tissue}", ""]
        per_clock = {c.name: error_by_group(preds_raw[c.name], ages, tissue_groups)[tissue] for c in clocks}
        canonical = list(per_clock[clocks[0].name]["bin"])
        bin_rows = {name: t.set_index("bin") for name, t in per_clock.items()}
        lines += ["| age bin | " + " | ".join(c.name for c in clocks) + " |", "|---|" + "---|" * len(clocks)]
        for b in canonical:
            cells = [_fmt(bin_rows[c.name].loc[b, "mae"]) if b in bin_rows[c.name].index else "n/a" for c in clocks]
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def main() -> None:
    beta, meta, panel, props_true = stress_cohort()
    clocks = [load_clock(n) for n in list_clocks()]
    ages = meta.set_index("sample_id")["age"]

    props_est = nnls_deconvolve(beta, panel)
    deconv_ev = deconv_evaluate(props_est, props_true)

    control = CompositionControl()
    control_oof = control.loco_predictions(props_est, ages, meta.set_index("sample_id")["cohort"])
    control_metrics = CompositionControl.metrics(control_oof, ages)
    print(f"composition_control  mae={control_metrics['mae']:.2f}  n={control_metrics['n']}")

    eval_sets, all_metrics, cohort_res, tissue_res = _score_ablation_arms(beta, meta, clocks, ages, props_est)
    mhash = manifest_hash(_manifest(SEED, meta, beta, panel))

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.parent.mkdir(parents=True, exist_ok=True)

    records = [
        ("composition_control_ridge_loco", control_metrics, "ridge age ~ NNLS proportions, leave-one-cohort-out")
    ]
    for arm, mets in all_metrics.items():
        for clock_name, m in mets.items():
            records.append((f"{clock_name}__{arm}", m, f"age_prediction arm={arm}"))
    _save_records(OUT_RESULTS, mhash, SEED, records)

    run = StressRun(
        beta=beta,
        meta=meta,
        panel=panel,
        props_est=props_est,
        clocks=clocks,
        ages=ages,
        preds_raw=eval_sets["raw"],
        all_metrics=all_metrics,
        cohort_res=cohort_res,
        tissue_res=tissue_res,
        control_metrics=control_metrics,
        control_oof=control_oof,
        deconv_ev=deconv_ev,
        mhash=mhash,
        seed=SEED,
    )
    _write_report(run)
    print(f"wrote {OUT_REPORT} and {len(records)} result records (manifest {mhash[:12]})")


if __name__ == "__main__":
    main()
