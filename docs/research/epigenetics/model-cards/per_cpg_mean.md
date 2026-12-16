# Model card: Per-CpG mean baseline (methylation prediction)

- **Model:** `per_cpg_mean`
- **Kind:** Benchmark baseline
- **Code:** `epigenetics/benchmark/baselines.py`
- **Summary:** Predicts each test sample's beta at a CpG as that CpG's train-set mean; the floor any real predictor must beat.

## Intended use

- Benchmark floor for methylation-imputation tasks

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing

## Training data

Closed-form mean over train split; no fitted parameters beyond per-CpG averages.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| per_cpg_mean | methylation_prediction | e256373d75fdf005 | 0 | mae=0.1482, pearson_r=0.512 | `91888fe77004` |

## Known failure modes

- Cannot predict sample-specific deviation; only valid where test CpGs were observed in train

## Fairness and privacy

Aggregate statistics only.

## Reproduction

```bash
uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged
```

Verification: predict_demo re-run on pix-5240 branch; matches example_per_cpg_mean record

## Citations

- Internal baseline (PIX-5236)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
