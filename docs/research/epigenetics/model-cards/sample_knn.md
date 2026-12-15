# Model card: Sample kNN baseline (methylation prediction)

- **Model:** `sample_knn`
- **Kind:** Benchmark baseline
- **Code:** `epigenetics/benchmark/baselines.py`
- **Summary:** Predicts a test sample's methylation by weighted average of its k nearest train samples in beta space.

## Intended use

- Benchmark baseline for sample-level methylation similarity

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing

## Training data

No fitted parameters; distance-weighted neighbour average over train split.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| sample_knn | methylation_prediction | e256373d75fdf005 | 0 | mae=0.121, pearson_r=0.647 | `91888fe77004` |

## Known failure modes

- Degrades under batch shift: nearest neighbours can be batch-mates, not biology-mates

## Fairness and privacy

Aggregate statistics only.

## Reproduction

```bash
uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged
```

Verification: predict_demo re-run on pix-5240 branch; matches example_sample_knn record

## Citations

- Internal baseline (PIX-5236)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
