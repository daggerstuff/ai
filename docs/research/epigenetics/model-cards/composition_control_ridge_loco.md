# Model card: Composition-only age control (ridge on NNLS proportions)

- **Model:** `composition_control_ridge_loco`
- **Kind:** Control baseline
- **Code:** `epigenetics/stress/controls.py`
- **Summary:** Ridge regression from NNLS-estimated cell-type proportions to age, evaluated leave-one-cohort-out. The bar clocks must beat, not a clock.

## Intended use

- Reported next to every clock as the composition-only control (PIX-5243 done-when)

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Use as an age predictor in its own right

## Training data

Trained per-fold on synthetic mixture proportions from epigenetics/deconv (synthetic_panel + Dirichlet mixtures); no real sorted-reference data yet (ops-gated).

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| composition_control_ridge_loco | age_prediction | clock_stress_seed5243 | 5243 | error_age_slope=-0.8881, mae=14.01, median_ae=13.78 | `de40a3a7504d` |

## Known failure modes

- Only as good as the deconvolution feeding it: NNLS proportion error propagates
- Leave-one-cohort-out is honest but reduces training size per fold
- Cannot detect age signals that act through composition itself

## Fairness and privacy

Methylation beta values are derived from DNA and can carry ancestry and health-correlated information. Cards report aggregate metrics only; no individual-level predictions are published.

## Reproduction

```bash
uv run python -m epigenetics.scripts.clock_stress_demo
```

Verification: clock_stress_demo re-run; MAE matches clockstress_composition_control_ridge_loco.json

## Citations

- Internal control model (PIX-5243)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
