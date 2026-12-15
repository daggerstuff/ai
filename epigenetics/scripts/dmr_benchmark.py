"""DMR detection benchmark (PIX-5238).

Two experiments on simulated beta matrices:

1. ``spikein_sweep`` — synthetic chromosomes across CpG-density regimes
   (island/shore/open sea) x coverage x effect size; the reference
   caller's AUPRC/recall/precision/FDR calibration per cell produces the
   sensitivity table and the "coverage below which no caller is
   trustworthy" answer.
2. ``imprinted_demo`` — features placed at the curated imprinted DMR
   loci (hg19 coords) with parent-of-origin methylation differences;
   shows region-level recall/precision against real biology anchors.

Run: ``uv run python -m epigenetics.scripts.dmr_benchmark``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.dmr import (
    CallerOptions,
    ReferenceCaller,
    TruthRegion,
    TruthSet,
    evaluate_result,
    load_truth_set,
)

OUT_RESULTS = Path("epigenetics/results")
OUT_REPORT = Path("epigenetics/reports/dmr_tables.md")

N_PER_GROUP = 6
SEED = 5238

# density regimes: mean inter-CpG distance in bp
DENSITY_REGIMES = {"island": 50, "shore": 200, "open_sea": 1000}
COVERAGES = [5, 10, 20, 40]
EFFECT_SIZES = [0.10, 0.20, 0.30]
CHROM_LEN = 2_000_000
REGION_LEN = 2000


def _simulate_arm(
    rng: np.random.default_rng,
    density_bp: int,
    coverage: int,
    effect: float,
    truth_regions: list[tuple[str, int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One synthetic chromosome arm -> (features, beta_a, beta_b).

    ``beta_*`` are probes x samples beta estimates; group B carries the
    spike-in difference inside truth regions.
    """
    n_sites = CHROM_LEN // density_bp
    positions = np.arange(n_sites) * density_bp + rng.integers(0, density_bp // 2, n_sites)
    n = len(positions)
    probes = [f"cgT{i:07d}" for i in range(n)]

    base = rng.beta(2.0, 2.0, size=n)  # U-shaped-ish baseline methylation
    truth_mask = np.zeros(n, dtype=bool)
    for _, start, end in truth_regions:
        truth_mask |= (positions >= start) & (positions <= end)

    true_b = np.clip(base + np.where(truth_mask, effect, 0.0), 0, 1)

    def _sample(true):
        # binomial coverage noise around the true beta
        p = np.repeat(np.asarray(true)[:, None], N_PER_GROUP, axis=1)
        return rng.binomial(coverage, p) / coverage

    beta_a = pd.DataFrame(_sample(base), index=probes)
    beta_b = pd.DataFrame(_sample(true_b), index=probes)
    features = pd.DataFrame(
        {
            "probe_id": probes,
            "chrom": "chrT",
            "pos": positions.astype(int),
        }
    )
    return features, beta_a, beta_b


def _truth_regions_for_density(regime: str) -> list[tuple[str, int, int]]:
    """Place one truth region per regime at a fixed locus."""
    center = {"island": 500_000, "shore": 1_000_000, "open_sea": 1_500_000}[regime]
    return [("chrT", center - REGION_LEN // 2, center + REGION_LEN // 2)]


def _truth_set_for_regions(regions: list[tuple[str, int, int]]) -> TruthSet:
    trs = tuple(
        TruthRegion(name=f"spikein_{i}", chrom=c, start=s, end=e, source="synthetic")
        for i, (c, s, e) in enumerate(regions)
    )
    return TruthSet(set_id="spikein", genome_build="synthetic", source="dmr_benchmark", regions=trs)


def _fdr_gap_at_005(eval_result: dict) -> float:
    """Empirical FDR minus nominal 0.05, interpolated from calibration curve."""
    cal = eval_result.get("fdr_calibration", {})
    nominal = np.asarray(cal.get("nominal_fdr", []), dtype=float)
    empirical = np.asarray(cal.get("empirical_fdr", []), dtype=float)
    if len(nominal) == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(nominal - 0.05)))
    return float(empirical[idx] - nominal[idx])


def spikein_sweep(seed: int = SEED) -> tuple[pd.DataFrame, list[dict]]:
    """Grid over density x coverage x effect; returns (table, records)."""
    rng = np.random.default_rng(seed)
    rows = []
    records = []
    for regime, density in DENSITY_REGIMES.items():
        regions = _truth_regions_for_density(regime)
        truth = _truth_set_for_regions(regions)
        for coverage in COVERAGES:
            for effect in EFFECT_SIZES:
                features, beta_a, beta_b = _simulate_arm(rng, density, coverage, effect, regions)
                caller = ReferenceCaller(CallerOptions(alpha=0.01, min_delta=max(effect * 0.4, 0.05)))
                result = caller.call(beta_a, beta_b, features)
                ev = evaluate_result(result, features, truth)
                rows.append(
                    {
                        "density": regime,
                        "coverage": coverage,
                        "effect": effect,
                        "auprc": ev["auprc"],
                        "roc_auc": ev["roc_auc"],
                        "region_recall": ev["region_recall"],
                        "region_precision": ev["region_precision"],
                        "fdr_gap_005": _fdr_gap_at_005(ev),
                    }
                )
                records.append(
                    {
                        "task": "dmr_detection",
                        "split_id": f"spikein_{regime}_cov{coverage}_eff{effect}",
                        "seed": seed,
                        "model": "reference_ttest",
                        "dataset_ref": f"synthetic_{regime}",
                        "metric_values": {
                            "auprc": ev["auprc"],
                            "roc_auc": ev["roc_auc"],
                            "region_recall": ev["region_recall"],
                            "region_precision": ev["region_precision"],
                            "fdr_gap_005": _fdr_gap_at_005(ev),
                        },
                    }
                )
    return pd.DataFrame(rows), records


def imprinted_demo(seed: int = SEED) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Features at curated imprinted loci; parent-of-origin differences."""
    rng = np.random.default_rng(seed + 1)
    truth = load_truth_set("imprinted")
    rows = []
    records = []
    coverage = 20
    effect = 0.35  # parent-of-origin methylation differences are large

    all_probes, all_features, beta_a_parts, beta_b_parts = [], [], [], []
    for region in truth.regions:
        # ~1 probe per 100bp inside the region + 2kb flanks
        span = region.length_bp + 4000
        n_probes = max(span // 100, 10)
        positions = np.linspace(region.start - 2000, region.end + 2000, n_probes).astype(int)
        probes = [f"{region.name}_p{i}" for i in range(n_probes)]
        inside = (positions >= region.start) & (positions <= region.end)

        base = rng.beta(2.0, 2.0, size=n_probes)
        true_b = np.clip(base + np.where(inside, effect, 0.0), 0, 1)

        def _sample(true):
            p = np.repeat(np.asarray(true)[:, None], N_PER_GROUP, axis=1)
            return rng.binomial(coverage, p) / coverage

        a = pd.DataFrame(_sample(base), index=probes)
        b = pd.DataFrame(_sample(true_b), index=probes)
        feats = pd.DataFrame(
            {
                "probe_id": probes,
                "chrom": region.chrom,
                "pos": positions,
            }
        )
        all_probes.extend(probes)
        all_features.append(feats)
        beta_a_parts.append(a)
        beta_b_parts.append(b)

    beta_a = pd.concat(beta_a_parts)
    beta_b = pd.concat(beta_b_parts)
    features = pd.concat(all_features).set_index("probe_id")

    caller = ReferenceCaller(CallerOptions(alpha=0.01, min_delta=0.10, min_sites=3, max_gap_bp=5000))
    result = caller.call(beta_a, beta_b, features)
    ev = evaluate_result(result, features, truth)

    # per-region recall detail
    hit_regions = []
    for t in truth.regions:
        called_hit = any(
            r["chrom"] == t.chrom and min(int(r["end"]), t.end) - max(int(r["start"]), t.start) > 0
            for _, r in result.regions.iterrows()
        )
        hit_regions.append({"region": t.name, "chrom": t.chrom, "detected": bool(called_hit)})

    rows.append(
        {
            "experiment": "imprinted",
            "n_regions": len(truth.regions),
            "region_recall": ev["region_recall"],
            "region_precision": ev["region_precision"],
            "auprc": ev["auprc"],
            "roc_auc": ev["roc_auc"],
            "n_called": ev["n_called_regions"],
        }
    )
    records.append(
        {
            "task": "dmr_detection",
            "split_id": "imprinted_loci_cov20_eff0.35",
            "seed": seed + 1,
            "model": "reference_ttest",
            "dataset_ref": "imprinted_dmrs_v1_simulated",
            "metric_values": {
                "auprc": ev["auprc"],
                "roc_auc": ev["roc_auc"],
                "region_recall": ev["region_recall"],
                "region_precision": ev["region_precision"],
                "fdr_gap_005": _fdr_gap_at_005(ev),
            },
        }
    )
    return pd.DataFrame(rows), records, hit_regions


def _md_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    sweep, sweep_records = spikein_sweep()
    imp_df, imp_records, hit_regions = imprinted_demo()

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "generator": "epigenetics.scripts.dmr_benchmark",
        "seed": SEED,
        "n_per_group": N_PER_GROUP,
        "coverages": COVERAGES,
        "effect_sizes": EFFECT_SIZES,
        "density_regimes": DENSITY_REGIMES,
    }
    mhash = manifest_hash(manifest)

    lines = [
        "# DMR detection benchmark tables (simulated)",
        "",
        f"seed={SEED}, n={N_PER_GROUP}vs{N_PER_GROUP} per arm, manifest `{mhash[:12]}`",
        "Caller: `reference_ttest` (per-CpG Welch t + region merge).",
        "External callers DSS/metilene/bsseq are registered in",
        "`epigenetics.dmr.callers.EXTERNAL_CALLERS` and run when binaries",
        "are present; this table is the harness sanity baseline.",
        "",
        "## Spike-in sensitivity sweep",
        "",
        _md_table(sweep.round(3)),
        "",
        "## Imprinted-DMR demo (curated hg19 loci, simulated parent-of-origin signal)",
        "",
        _md_table(imp_df.round(3)),
        "",
        "### Per-region detection",
        "",
        "| Region | Chrom | Detected |",
        "|---|---|---|",
    ]
    for h in hit_regions:
        lines.append(f"| {h['region']} | {h['chrom']} | {'yes' if h['detected'] else 'NO'} |")

    OUT_REPORT.write_text("\n".join(lines) + "\n")

    all_records = sweep_records + imp_records
    for i, rec in enumerate(all_records):
        mv = dict(rec["metric_values"])
        save_result(
            BenchmarkResult(
                task=rec["task"],
                split_id=rec["split_id"],
                split_type="synthetic_demo",
                seed=rec["seed"],
                model=rec["model"],
                dataset_ref=rec["dataset_ref"],
                metric_values=mv,
                manifest_hash=mhash,
                notes=f"DMR benchmark cell {i}; {rec['split_id']}",
            ),
            OUT_RESULTS / f"dmr_{rec['split_id']}.json",
        )

    print(_md_table(sweep.round(3)))
    print()
    print(_md_table(imp_df.round(3)))
    detected = sum(1 for h in hit_regions if h["detected"])
    print(f"\nimprinted regions detected: {detected}/{len(hit_regions)}")
    print(f"wrote {OUT_REPORT} and {len(all_records)} result records (manifest {mhash[:12]})")


if __name__ == "__main__":
    main()
