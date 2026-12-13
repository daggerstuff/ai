# QC and batch-effect baseline (PIX-5231)

> **SYNTHETIC COHORT.** Numbers below come from a simulated
> three-source cohort built to exercise the checks. They validate
> the machinery, not the biology. Real-source numbers land when the
> catalog datasets (PIX-5225) are ingested (PIX-5226/5227) and this
> script is rerun on them.

## Cohort

- samples: 54, features: 4000
- batch term: `study`; covariates preserved: ['tissue']
- outliers flagged (policy `v1`, action=`flag`): 0

## Variance attribution (between-group SS share, top-variable features)

| factor | before ComBat | after ComBat |
|---|---|---|
| assay | 0.038 | 0.039 |
| study | 0.037 | 0.025 |
| tissue | 0.019 | 0.000 |

## PCA

- before: variance ratios ['0.026', '0.025', '0.025', '0.024', '0.024']
- after:  variance ratios ['0.026', '0.025', '0.025', '0.024', '0.024']

## Policy

- Outlier rule: median Pearson correlation to cohort < 0.9 -> **flag** (never silent drop).
- ComBat: parametric EB location+scale, study as batch term, covariates preserved via design matrix.
- Never correct away: developmental-stage and tissue signal — tissue/stage are model terms or stratifiers, not batch.

Regenerate: `uv run python -m epigenetics.scripts.qc_baseline_demo`
(or rerun `run_baseline` on ingested catalog data).
