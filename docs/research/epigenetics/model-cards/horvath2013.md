# Model card: Horvath 2013 pan-tissue age clock (reimplementation)

- **Model:** `horvath2013`
- **Kind:** Linear epigenetic age clock
- **Code:** `epigenetics/clocks/models.py`
- **Summary:** 353-CpG linear predictor with Horvath's piecewise anti-transform; pan-tissue by design.

## Intended use

- Research benchmarking of methylation age prediction within evaluated cohorts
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
| horvath2013 | age_prediction | synthetic_cohort_seed5237 | 5237 | error_age_slope=-0.06987, mae=7.631, median_ae=7.533 | `7a48c50ad098` |
| horvath2013__batch_corrected | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.00289, mae=4.981, median_ae=4.402 | `de40a3a7504d` |
| horvath2013__no_composition | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.2245, mae=16, median_ae=15.13 | `de40a3a7504d` |
| horvath2013__pred_residualised | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.05929, mae=5.313, median_ae=4.531 | `de40a3a7504d` |
| horvath2013__raw | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.01167, mae=6.236, median_ae=5.58 | `de40a3a7504d` |

## Known failure modes

- Batch offsets of +0.05 beta shift predictions by several years (see age_clock_demo batch-shift table)
- Tissue transfer degrades on cohorts unlike the synthetic training regime
- Assumes beta-scale input; M-value or unnormalized inputs are out of contract

## Fairness and privacy

Methylation beta values are derived from DNA and can carry ancestry and health-correlated information. Cards report aggregate metrics only; no individual-level predictions are published.

## Reproduction

```bash
uv run python -m epigenetics.scripts.age_clock_demo
```

Verification: age_clock_demo re-run on staging; MAE matches ageclock_horvath2013.json

## Citations

- Horvath 2013, Genome Biology 14:R115

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
