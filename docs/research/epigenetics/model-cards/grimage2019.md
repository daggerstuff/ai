# Model card: GrimAge-style surrogate clock (reimplementation)

- **Model:** `grimage2019`
- **Kind:** Linear epigenetic age clock (surrogate score)
- **Code:** `epigenetics/clocks/models.py`
- **Summary:** ~1030-CpG biolearn merged DNAm surrogate with age+female covariates; outputs the GrimAge score, treated as age-equivalent for benchmarking only.

## Intended use

- Research benchmarking of methylation age prediction within evaluated cohorts
- Stress-test substrate for composition/batch ablations (PIX-5243)

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Interpretation as a literal age in years: the score is a surrogate composite

## Training data

No training in this repo: published coefficient tables vendored under epigenetics/clocks/data/ (provenance in SOURCES.md). Evaluation cohorts are synthetic (age_clock_demo.py, clock_stress_demo.py); real-cohort evaluation is ops-gated.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| grimage2019 | age_prediction | synthetic_cohort_seed5237 | 5237 | error_age_slope=-0.09076, mae=25.6, median_ae=25.37 | `7a48c50ad098` |
| grimage2019__batch_corrected | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.05991, mae=3.325, median_ae=2.316 | `de40a3a7504d` |
| grimage2019__no_composition | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.09625, mae=5.108, median_ae=4.222 | `de40a3a7504d` |
| grimage2019__pred_residualised | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.04963, mae=4.289, median_ae=3.8 | `de40a3a7504d` |
| grimage2019__raw | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.07452, mae=4.985, median_ae=4.026 | `de40a3a7504d` |

## Known failure modes

- Most batch-sensitive clock: ~14y shift per +0.05 beta offset (see 07-age-clocks.md)
- Requires age and female covariates; missing covariates yield NaN predictions
- Surrogate score, not a calibrated age estimate

## Fairness and privacy

Methylation beta values are derived from DNA and can carry ancestry and health-correlated information. Cards report aggregate metrics only; no individual-level predictions are published.

## Reproduction

```bash
uv run python -m epigenetics.scripts.age_clock_demo
```

Verification: age_clock_demo re-run on staging; MAE matches ageclock_grimage2019.json

## Citations

- Lu 2019 GrimAge via biolearn merged DNAm surrogates

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
