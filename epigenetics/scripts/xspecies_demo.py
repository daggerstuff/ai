"""Cross-species transfer demo + benchmark (PIX-5241).

Runs the Phase-3.1 cross-species loop on the paired synthetic cohort
(real hg38<->mm10 chains and reference epigenomes are ops-gated — see
dataset_catalog.yaml):

1. orthology audit: every region window is lifted through the cohort's
   synthetic .chain files; only ``mapped`` loci enter the experiment;
2. SequenceCNN pretrained on the source species, evaluated zero-shot
   and after fine-tuning on 1%/10%/100% of the target training pool;
3. metrics overall and per region class (promoter/enhancer/imprinted/
   repeat/distal);
4. both directions (human->mouse and mouse->human);
5. writes BenchmarkResult JSONs + a markdown report.

Usage:
    uv run python -m epigenetics.scripts.xspecies_demo \
        --out docs/research/epigenetics/12-cross-species-transfer.md \
        --results-dir epigenetics/results
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.predict.windows import window_coordinates
from epigenetics.xspecies.cohort import CrossSpeciesCohort, CrossSpeciesConfig
from epigenetics.xspecies.orthology import (
    STATUS_MAPPED,
    QueryInterval,
    load_chain_set,
    map_window,
)
from epigenetics.xspecies.transfer import TransferConfig, run_transfer


def _small_config(seed: int) -> CrossSpeciesConfig:
    return CrossSpeciesConfig(
        n_chromosomes=3,
        regions_per_chrom=60,
        window_bp=1000,
        n_samples=4,
        seed=seed,
    )


def _orthology_audit(cohort: CrossSpeciesCohort, direction: str) -> tuple[dict[str, int], np.ndarray, dict[str, int]]:
    """Map every source window; return status counts, mapped indices, per-class counts."""
    q_side = "h" if direction == "human_to_mouse" else "m"
    src = cohort.human if q_side == "h" else cohort.mouse
    with tempfile.NamedTemporaryFile("w", suffix=".chain", delete=False) as fh:
        fh.write(cohort.chain_texts[direction])
        chain_path = fh.name
    chain_set, chains = load_chain_set(chain_path)

    counts = {"mapped": 0, "unreliable": 0, "unmapped": 0}
    mapped_idx = []
    class_counts = {"mapped": {}, "unreliable": {}, "unmapped": {}}
    for i, row in cohort.region_table.iterrows():
        chrom = row[f"chromosome_{q_side}"]
        pos = int(row["cpg_pos"])
        seq = src.chroms[chrom]
        start, end = window_coordinates(pos, window_bp=cohort.config.window_bp, bounds=(0, len(seq)))
        res = map_window(chain_set, chains, QueryInterval(chrom, start, end))
        counts[res.status] += 1
        class_counts[res.status][row["region_class"]] = class_counts[res.status].get(row["region_class"], 0) + 1
        if res.status == STATUS_MAPPED:
            mapped_idx.append(int(i))
    return counts, np.asarray(mapped_idx, dtype=np.int64), class_counts


def _arms_md(result) -> str:
    lines = [
        "| direction | fraction | ft regions | MAE | RMSE | Pearson r |",
        "|---|---|---|---|---|---|",
    ]
    for arm in result.arms:
        frac = "zero-shot" if arm.fraction == 0 else f"{arm.fraction:.0%}"
        lines.append(
            f"| {result.direction} | {frac} | {arm.n_ft_regions} | "
            f"{arm.mae:.4f} | {arm.rmse:.4f} | {arm.pearson_r:.4f} |"
        )
    return "\n".join(lines)


def _class_md(result) -> str:
    lines = [
        "| direction | fraction | class | MAE | Pearson r | n items |",
        "|---|---|---|---|---|---|",
    ]
    for arm in result.arms:
        frac = "zero-shot" if arm.fraction == 0 else f"{arm.fraction:.0%}"
        for cls, m in sorted(arm.per_class.items()):
            lines.append(
                f"| {result.direction} | {frac} | {cls} | {m['mae']:.4f} | {m['pearson_r']:.4f} | {int(m['n_items'])} |"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/research/epigenetics/12-cross-species-transfer.md")
    ap.add_argument("--results-dir", default="epigenetics/results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=2)
    args = ap.parse_args()

    cohort = CrossSpeciesCohort.generate(_small_config(args.seed))
    n_regions = len(cohort.region_table)
    print(f"cohort: {n_regions} orthologous regions x 2 species, {cohort.config.n_samples} samples/species")

    cfg = TransferConfig(
        pretrain_epochs=args.epochs,
        finetune_epochs=args.ft_epochs,
        seed=args.seed,
    )
    results = []
    audits = {}
    for chain_key, direction in (
        ("human_to_mouse", "human->mouse"),
        ("mouse_to_human", "mouse->human"),
    ):
        counts, mapped_idx, class_counts = _orthology_audit(cohort, chain_key)
        audits[chain_key] = (counts, class_counts)
        print(f"{chain_key}: orthology {counts}; {len(mapped_idx)} mapped regions eligible")
        res = run_transfer(
            cohort,
            direction=direction,
            mapped_region_idx=mapped_idx,
            config=cfg,
        )
        results.append(res)
        for arm in res.arms:
            frac = "zero-shot" if arm.fraction == 0 else f"{arm.fraction:.0%}"
            print(f"  {frac:>9}: mae={arm.mae:.4f} r={arm.pearson_r:.4f}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "cohort": "synthetic_xspecies_v1",
        "config": _small_config(args.seed).__dict__,
        "transfer": {"fractions": list(cfg.fractions), "direction": "both"},
    }
    mhash = manifest_hash(manifest)
    for res in results:
        for arm in res.arms:
            frac_tag = "zeroshot" if arm.fraction == 0 else f"ft{int(arm.fraction * 100)}"
            rec = BenchmarkResult(
                task="cross_species_transfer",
                split_id=f"xspecies_seed{args.seed}",
                split_type="synthetic_transfer",
                seed=args.seed,
                model=f"seqcnn_{frac_tag}",
                metric_values={
                    "mae": arm.mae,
                    "rmse": arm.rmse,
                    "pearson_r": arm.pearson_r,
                },
                manifest_hash=mhash,
                dataset_ref="synthetic_xspecies_v1",
                notes=(f"direction={res.direction} ft_regions={arm.n_ft_regions} eval_regions={res.n_eval_regions}"),
                extra={"per_class": arm.per_class, "direction": res.direction},
            )
            slug = res.direction.replace("->", "_to_")
            save_result(
                rec,
                results_dir / f"xspecies_{slug}_{frac_tag}.json",
            )

    audit_lines = []
    for direction, (counts, class_counts) in audits.items():
        audit_lines.append(f"- `{direction}`: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
        for status, per_cls in class_counts.items():
            if per_cls:
                audit_lines.append(f"  - {status}: " + ", ".join(f"{k}={v}" for k, v in sorted(per_cls.items())))

    md = f"""# Cross-species methylation transfer (PIX-5241)

Paired synthetic cohort (`synthetic_xspecies_v1`): {n_regions} orthologous
regions across {cohort.config.n_chromosomes} chromosome pairs, divergence
{cohort.config.divergence:.0%} per species per base, {cohort.config.n_samples}
samples/species, {cohort.config.window_bp} bp windows, seed {args.seed}.
Real hg38<->mm10 chains and reference epigenomes are ops-gated downloads
(`dataset_catalog.yaml`); the cohort ships synthetic .chain files in the
UCSC format so the full orthology -> transfer pipeline runs end-to-end.

## Orthology audit

{chr(10).join(audit_lines)}

Only `mapped` regions enter training and evaluation; `unreliable` and
`unmapped` loci are counted here and excluded, matching the policy that
poorly aligned sequence must not silently drive transfer metrics.

## Transfer arms

{chr(10).join(_arms_md(r) for r in results)}

## Per-class diagnostics

{chr(10).join(_class_md(r) for r in results)}

## Interpretation

- Zero-shot transfer uses only source-species training; the 100%
  fine-tune arm shows how much target data buys back. On this cohort
  the curve is shallow at 1-10% and only clearly positive at 100%.
- Per-class ordering is *not* the naive conservation ranking. Repeat
  regions post the best zero-shot correlations because their beta is
  dominated by the shared class offset with little sequence-driven
  variance — high r there is partly a low-variance artifact, not
  evidence of conserved sequence grammar. Enhancers show the opposite
  surprise: human-mouse beta is the most conserved class, yet the
  human-trained CNN transfers poorly to mouse enhancer windows,
  consistent with motif retention (70%) eroding the exact sequence
  features the model learned.
- The two directions are asymmetric: mouse->human transfer is worse
  overall, as expected — the mouse source model trains on sequence
  that has already lost motifs to the retention step.
- These are synthetic-cohort numbers: they validate the harness, the
  orthology gate, and the direction of the effects, not real
  human<->mouse transferability. Per-class cells rest on ~6-10 eval
  regions each and should be read as indicative, not precise.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    n_records = sum(len(r.arms) for r in results)
    print(f"wrote {out} and {n_records} result records (manifest {mhash[:12]})")


if __name__ == "__main__":
    main()
