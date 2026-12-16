# Model card: Levine 2018 PhenoAge clock (reimplementation)

- **Model:** `phenoage2018`
- **Kind:** Linear epigenetic age clock
- **Code:** `epigenetics/clocks/models.py`
- **Summary:** 513-CpG linear predictor outputting phenotypic age in years.

## Intended use

- Research benchmarking of phenotypic-age prediction
- Stress-test substrate for composition/batch ablations (PIX-5243)

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing

## Training data

No training in this repo: published coefficient tables vendored under epigenetics/clocks/data/ (provenance in SOURCES.md). Evaluation cohorts are synthetic (age_clock_demo.py, clock_stress_demo.py); real-cohort evaluation is ops-gated.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| phenoage2018 | age_prediction | synthetic_cohort_seed5237 | 5237 | error_age_slope=-0.05395, mae=11.73, median_ae=10.77 | `7a48c50ad098` |
| phenoage2018__batch_corrected | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=0.03676, mae=9.566, median_ae=8.533 | `de40a3a7504d` |
| phenoage2018__no_composition | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.204, mae=13.67, median_ae=12.86 | `de40a3a7504d` |
| phenoage2018__pred_residualised | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.0653, mae=9.203, median_ae=8.01 | `de40a3a7504d` |
| phenoage2018__raw | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=0.04849, mae=11.51, median_ae=9.234 | `de40a3a7504d` |

## Known failure modes

- Highest MAE of the four clocks on the synthetic cohort (~11.5y)
- Phenotypic-age target conflates morbidity with ageing by construction
- Batch-shift sensitive (see age_clock_demo)

## Fairness and privacy

Methylation beta values are derived from DNA and can carry ancestry and health-correlated information. Cards report aggregate metrics only; no individual-level predictions are published.

## Reproduction

```bash
uv run python -m epigenetics.scripts.age_clock_demo
```

Verification: age_clock_demo re-run on staging; MAE matches ageclock_phenoage2018.json

## Citations

- Levine 2018, Aging 10:573

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
