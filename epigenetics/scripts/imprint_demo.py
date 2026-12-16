"""Imprinting/XCI validation demo + benchmark (PIX-5246).

Runs the ASM + XCI pipeline over the synthetic allele-specific cohort
(real parental/phased ASM data is ops-gated — see dataset_catalog.yaml):

1. ``load_panel`` loads the canonical imprinted-locus panel.
2. ``generate`` builds allele-resolved counts with planted failure
   modes (missing parental info, low coverage, LOI).
3. ``evaluate_cohort`` produces per-locus concordance, the failure
   log, and XCI classification.
4. Writes BenchmarkResult JSONs + a markdown report.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.imprint.asm import AsmConfig
from epigenetics.imprint.cohort import AsmCohortConfig, generate
from epigenetics.imprint.concordance import evaluate_cohort
from epigenetics.imprint.panel import load_panel
from epigenetics.imprint.xci import XciConfig


def _small_config(seed: int) -> AsmCohortConfig:
    return AsmCohortConfig(seed=seed, n_samples=80)


def _locus_md(report) -> str:
    lines = [
        "| locus | domain | expected | concordant | discordant | unresolved | rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for loc in report.loci:
        rate = f"{loc.concordance_rate:.3f}" if loc.concordance_rate == loc.concordance_rate else "n/a"
        lines.append(
            f"| {loc.locus_id} | {loc.domain} | {loc.expected_methylated_allele} | "
            f"{loc.n_concordant} | {loc.n_discordant} | {loc.n_unresolved} | {rate} |"
        )
    return "\n".join(lines)


def _failure_md(report) -> str:
    if not report.failure_log:
        return "No unresolved or discordant loci."
    lines = ["| locus | unresolved | reasons | discordant samples |", "|---|---|---|---|"]
    for entry in report.failure_log:
        reasons = ", ".join(f"{k}x{v}" for k, v in entry["unresolved_reasons"].items()) or "-"
        disc = ", ".join(entry["discordant_samples"][:6]) or "-"
        lines.append(f"| {entry['locus_id']} | {entry['n_unresolved']} | {reasons} | {disc} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/research/epigenetics/14-imprinting-xci-validation.md")
    ap.add_argument("--results-dir", default="epigenetics/results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=80)
    args = ap.parse_args()

    panel = load_panel()
    cfg = AsmCohortConfig(seed=args.seed, n_samples=args.samples)
    cohort = generate(panel, cfg)
    n_readouts = len(cohort.readouts)
    print(
        f"cohort: {len(cohort.samples)} samples x {len(panel.loci)} loci "
        f"= {n_readouts} ASM readouts, {len(cohort.xci)} female XCI samples"
    )

    report = evaluate_cohort(cohort, AsmConfig(), XciConfig())
    for loc in report.loci:
        rate = loc.concordance_rate
        rate_s = f"{rate:.3f}" if not math.isnan(rate) else "n/a"
        print(
            f"  {loc.locus_id:22s} conc={loc.n_concordant:3d} "
            f"disc={loc.n_discordant:3d} unres={loc.n_unresolved:3d} rate={rate_s}"
        )
    print(
        f"overall concordance={report.overall_concordance:.3f} "
        f"unresolved_rate={report.unresolved_rate:.3f} "
        f"xci_accuracy={report.xci['xi_accuracy']:.3f}"
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "panel": panel.panel_id,
        "cohort": "synthetic_asm_v1",
        "config": cfg.__dict__,
    }
    mhash = manifest_hash(manifest)
    rec = BenchmarkResult(
        task="imprinting_xci_validation",
        split_id=f"imprint_panel_seed{args.seed}",
        split_type="canonical_panel",
        seed=args.seed,
        model="asm_pipeline_v1",
        metric_values={
            "concordance_rate": report.overall_concordance,
            "unresolved_rate": report.unresolved_rate,
            "xci_xi_accuracy": report.xci["xi_accuracy"],
            "n_loci": float(len(report.loci)),
            "n_samples": float(len(cohort.samples)),
        },
        manifest_hash=mhash,
        dataset_ref="synthetic_asm_v1",
        notes=(
            f"canonical panel={panel.panel_id}; discordance includes planted LOI; unresolved reasons logged not guessed"
        ),
    )
    save_result(rec, results_dir / "imprint_xci_validation.json")

    md = f"""# Imprinting & X-inactivation validation at canonical loci (PIX-5246)

Synthetic allele-specific cohort (`synthetic_asm_v1`): {len(cohort.samples)}
samples x {len(panel.loci)} canonical imprinted DMRs = {n_readouts}
allele-resolved ASM readouts, seed {args.seed}, plus
{len(cohort.xci)} female XCI samples. Real parental/phased ASM data is
ops-gated (`dataset_catalog.yaml`); the cohort encodes known
parent-of-origin truth with planted failure modes.

Panel: `{panel.panel_id}` — H19/IGF2 IG-DMR, MEST, PEG3, SNRPN (x2),
GNAS (x3 incl. the biallelic Gs-alpha control), plus the XIST/XCI
reference. DMR coordinates agree with the curated `imprinted_dmrs_v1`
truth set (verified in tests).

## Per-locus concordance

{_locus_md(report)}

Overall concordance on resolved calls:
**{report.overall_concordance:.3f}**; unresolved rate
**{report.unresolved_rate:.3f}** (documented in the failure log below,
never guessed).

## X-inactivation

Female samples: {int(report.xci["n"])} total, {int(report.xci["resolved"])}
resolved, Xi-allele accuracy **{report.xci["xi_accuracy"]:.3f}**,
unresolved rate {report.xci["unresolved_rate"]:.3f}. Classification
requires agreement between XIST promoter methylation (methylated =
active X) and allele-specific XIST expression (expressed = inactive X),
plus balanced escape-gene dosage.

## Failure log

{_failure_md(report)}

## Interpretation

- Concordant loci reproduce the panel's expected parent-of-origin
  methylation — the pipeline recovers known imprinting status where
  allele-resolved data exists.
- Discordant calls are dominated by planted LOI samples; on real data
  a discordant call is a candidate imprinting-disorder signal, not
  noise to be smoothed over.
- Unresolved calls cluster on missing parental/phased information and
  low coverage — exactly the loci a real cohort must document rather
  than guess.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out} and 1 result record (manifest {mhash[:12]})")


if __name__ == "__main__":
    main()
