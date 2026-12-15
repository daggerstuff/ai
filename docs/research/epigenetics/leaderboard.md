# Epigenetics benchmark leaderboard

Generated from validated result records (`epigenetics/benchmark/results.py`).
A record without a manifest hash or seed is rejected, not displayed.

## Summary

| Task | Model | Split | Seed | Rank metric | Score | Pass bar |
|---|---|---|---|---|---|---|
| age_prediction | `horvath_353_example` | e256373d75fdf005 | 0 | median_ae | 3.5500 (pass) | — |
| methylation_prediction | `sample_knn` | e256373d75fdf005 | 0 | pearson_r | 0.6470 (pass) | 0.5000 |
| methylation_prediction | `per_cpg_mean` | e256373d75fdf005 | 0 | pearson_r | 0.5120 (pass) | 0.5000 |

## Per-task detail

### age_prediction

_Epigenetic age prediction_

| Model | Split | Seed | error_age_slope | mae | median_ae | Manifest |
|---|---|---|---|---|---|---|
| `horvath_353_example` | e256373d75fdf005 | 0 | -0.0400 | 4.3100 | 3.5500 | `91888fe77004` |

> Pan-tissue clocks reach MAE ~3-4yr on their training distribution; leave-cohort-out MAE >6yr indicates cohort/batch memorization. The error-age slope exposes range compression: slope < -0.1 means the clock under-predicts old and over-predicts young (regression to the mean), the classic signature of a batch detector.

### methylation_prediction

_Per-CpG methylation prediction_

| Model | Split | Seed | mae | pearson_r | Manifest |
|---|---|---|---|---|---|
| `per_cpg_mean` | e256373d75fdf005 | 0 | 0.1482 | 0.5120 | `91888fe77004` |
| `sample_knn` | e256373d75fdf005 | 0 | 0.1210 | 0.6470 | `91888fe77004` |

> r > 0.7 approaches the technical noise floor of the assay itself (array replicates correlate ~0.98; WGBS biological replicates ~0.95+ at sufficient coverage). r in 0.5-0.7 means the model captures the major hypomethylated-m-/hypermethylated-CpG structure but misses sample-specific variation. Below 0.5 the model is tracking assay or batch artifacts, not biology.
