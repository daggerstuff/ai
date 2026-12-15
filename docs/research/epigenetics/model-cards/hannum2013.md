# Model card: Hannum 2013 blood age clock (reimplementation)

- **Model:** `hannum2013`
- **Kind:** Linear epigenetic age clock
- **Code:** `epigenetics/clocks/models.py`
- **Summary:** 71-marker (69 cg* + 2 legacy ch.* probes) linear blood clock.

## Intended use

- Research benchmarking of methylation age prediction within evaluated cohorts
- Stress-test substrate for composition/batch ablations (PIX-5243)

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Non-blood tissues: trained and validated on whole blood only

## Training data

No training in this repo: published coefficient tables vendored under epigenetics/clocks/data/ (provenance in SOURCES.md). Evaluation cohorts are synthetic (age_clock_demo.py, clock_stress_demo.py); real-cohort evaluation is ops-gated.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| hannum2013 | age_prediction | synthetic_cohort_seed5237 | 5237 | error_age_slope=-0.05589, mae=5.546, median_ae=4.695 | `7a48c50ad098` |
| hannum2013__batch_corrected | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.005354, mae=3.394, median_ae=3.018 | `de40a3a7504d` |
| hannum2013__no_composition | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.1196, mae=50.73, median_ae=49.3 | `de40a3a7504d` |
| hannum2013__pred_residualised | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=0.03378, mae=2.27, median_ae=1.787 | `de40a3a7504d` |
| hannum2013__raw | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.01209, mae=3.572, median_ae=3.124 | `de40a3a7504d` |

## Known failure modes

- Composition-carried signal: residualising probes on cell proportions collapses predictions in the stress cohort
- Blood-specific; cross-tissue use is explicitly out of contract
- Batch-shift sensitive (see age_clock_demo)

## Fairness and privacy

Methylation beta values are derived from DNA and can carry ancestry and health-correlated information. Cards report aggregate metrics only; no individual-level predictions are published.

## Reproduction

```bash
uv run python -m epigenetics.scripts.age_clock_demo
```

Verification: age_clock_demo re-run on staging; MAE matches ageclock_hannum2013.json

## Citations

- Hannum 2013, Molecular Cell 49:359-367

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
