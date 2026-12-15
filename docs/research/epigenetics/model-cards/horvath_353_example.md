# Model card: Horvath 353-CpG example baseline

- **Model:** `horvath_353_example`
- **Kind:** Benchmark baseline
- **Code:** `epigenetics/benchmark/results.py`
- **Summary:** Example baseline record shipped with the leaderboard harness to demonstrate result-record format.

## Intended use

- Leaderboard format demonstration only

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Any predictive use

## Training data

Synthetic example record; not a fitted model.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| horvath_353_example | age_prediction | e256373d75fdf005 | 0 | error_age_slope=-0.04, mae=4.31, median_ae=3.55 | `91888fe77004` |

## Known failure modes

- Not a real model; exists to exercise the results pipeline

## Fairness and privacy

No data.

## Reproduction

```bash
uv run python -m epigenetics.scripts.leaderboard_report
```

Verification: leaderboard_report regenerates leaderboard.md including this record

## Citations

- Internal example (PIX-5239)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
