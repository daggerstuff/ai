"""Generate the Phase-1 QC/batch-effect baseline report (PIX-5231).

Runs ``run_baseline`` on a synthetic three-source cohort that mimics the
catalog structure (study x assay x tissue factors with a planted batch
effect) and writes:

- ``epigenetics/reports/qc_baseline_synthetic.json`` — machine-readable
- ``docs/research/epigenetics/03-qc-batch-baseline.md`` — human report

SYNTHETIC DATA: this demonstrates the checks and produces the noise-floor
machinery. Real-source numbers require the catalog datasets post-ingestion
(PIX-5225/5226/5227 outputs); rerun this script against them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from epigenetics.qc.baseline import BaselineOptions, run_baseline, write_report

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_JSON = REPO_ROOT / "epigenetics" / "reports" / "qc_baseline_synthetic.json"
REPORT_MD = REPO_ROOT / "docs" / "research" / "epigenetics" / "03-qc-batch-baseline.md"


def make_synthetic_cohort(n_features: int = 4000, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """3 studies x 2 assays x 2 tissues, planted study batch effect."""
    rng = np.random.default_rng(seed)
    studies = ["smallwood2011_mouse", "guo2014_human", "gse40279_array"]
    assays = ["wgbs", "rrbs", "450k"]
    tissues = ["embryo", "blood"]
    rows = []
    profile = rng.normal(0, 4, size=(n_features, 1))
    for study in studies:
        for assay in assays:
            for tissue in tissues:
                for rep in range(3):
                    sid = f"{study}__{assay}__{tissue}__r{rep}"
                    noise = rng.normal(0, 1, size=(n_features, 1))
                    batch_shift = rng.normal(0, 0.8, size=(n_features, 1)) if study != studies[0] else 0
                    vals = profile + noise + batch_shift
                    rows.append((sid, study, assay, tissue, vals))
    samples = [r[0] for r in rows]
    mat = pd.DataFrame(
        np.concatenate([r[4] for r in rows], axis=1),
        index=[f"probe_{i}" for i in range(n_features)],
        columns=samples,
    )
    meta = pd.DataFrame(
        [(r[1], r[2], r[3]) for r in rows],
        index=samples,
        columns=["study", "assay", "tissue"],
    )
    return mat, meta


def render_markdown(report: dict) -> str:
    before = report["variance_share_before"]
    after = report["variance_share_after_combat"]
    pca_b = report["pca_before"]["variance_ratio"]
    pca_a = report["pca_after"]["variance_ratio"]
    n_out = sum(1 for o in report["outliers"] if o["is_outlier"])

    def pct(d):
        return ", ".join(f"{k}={v:.3f}" for k, v in d.items() if "__error" not in k)

    lines = [
        "# QC and batch-effect baseline (PIX-5231)",
        "",
        "> **SYNTHETIC COHORT.** Numbers below come from a simulated",
        "> three-source cohort built to exercise the checks. They validate",
        "> the machinery, not the biology. Real-source numbers land when the",
        "> catalog datasets (PIX-5225) are ingested (PIX-5226/5227) and this",
        "> script is rerun on them.",
        "",
        "## Cohort",
        "",
        f"- samples: {report['n_samples']}, features: {report['n_features']}",
        f"- batch term: `{report['batch_col']}`; covariates preserved: {report['covariates_preserved'] or 'none'}",
        f"- outliers flagged (policy `{report['policy']['version']}`, action=`{report['policy']['action']}`): {n_out}",
        "",
        "## Variance attribution (between-group SS share, top-variable features)",
        "",
        "| factor | before ComBat | after ComBat |",
        "|---|---|---|",
    ]
    keys = sorted(set(before) | set(after))
    for k in keys:
        b = before.get(k)
        a = after.get(k)
        bs = f"{b:.3f}" if isinstance(b, float) else "n/a"
        as_ = f"{a:.3f}" if isinstance(a, float) else "n/a"
        lines.append(f"| {k} | {bs} | {as_} |")
    lines += [
        "",
        "## PCA",
        "",
        f"- before: variance ratios {[f'{v:.3f}' for v in pca_b]}",
        f"- after:  variance ratios {[f'{v:.3f}' for v in pca_a]}",
        "",
        "## Policy",
        "",
        "- Outlier rule: median Pearson correlation to cohort < "
        f"{report['policy']['median_correlation_min']} -> **flag** (never silent drop).",
        "- ComBat: parametric EB location+scale, study as batch term, covariates preserved via design matrix.",
        "- Never correct away: developmental-stage and tissue signal — "
        "tissue/stage are model terms or stratifiers, not batch.",
        "",
        "Regenerate: `uv run python -m epigenetics.scripts.qc_baseline_demo`",
        "(or rerun `run_baseline` on ingested catalog data).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default=str(REPORT_JSON))
    parser.add_argument("--out-md", default=str(REPORT_MD))
    args = parser.parse_args()

    mat, meta = make_synthetic_cohort()
    report = run_baseline(mat, meta, BaselineOptions(batch_col="study", covariate_cols=["tissue"]))
    report["synthetic"] = True
    report["generator"] = "epigenetics.scripts.qc_baseline_demo.make_synthetic_cohort"

    write_report(report, args.out_json)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(render_markdown(report))
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
