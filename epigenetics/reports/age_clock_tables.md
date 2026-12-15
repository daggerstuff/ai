# Age-clock benchmark tables (synthetic cohort)

n=360 samples, 1905 probes, seed=5237, manifest `7a48c50ad098`

## Overall metrics

| Clock | n | MAE | Median AE | Bias | Error~age slope | r |
|---|---|---|---|---|---|---|
| grimage2019 | 360 | 25.601 | 25.367 | 25.601 | -0.091 | 0.973 |
| hannum2013 | 360 | 5.546 | 4.695 | 2.584 | -0.056 | 0.928 |
| horvath2013 | 360 | 7.631 | 7.533 | 0.853 | -0.070 | 0.872 |
| phenoage2018 | 360 | 11.731 | 10.769 | 1.771 | -0.054 | 0.767 |

## Worst-cohort MAE (leave-cohort-out view)

| Clock | Worst cohort | Worst MAE | Overall MAE |
|---|---|---|---|
| grimage2019 | cohort_C | 27.459 | 25.601 |
| hannum2013 | cohort_C | 7.212 | 5.546 |
| horvath2013 | cohort_C | 9.608 | 7.631 |
| phenoage2018 | cohort_C | 14.104 | 11.731 |

## Tissue transfer (MAE by tissue)

### grimage2019

| Tissue | n | MAE | Median AE |
|---|---|---|---|
| blood | 90 | 23.421 | 23.356 |
| brain | 90 | 28.543 | 28.594 |
| buccal | 90 | 24.290 | 24.731 |
| liver | 90 | 26.149 | 25.928 |

### hannum2013

| Tissue | n | MAE | Median AE |
|---|---|---|---|
| blood | 90 | 7.826 | 7.747 |
| brain | 90 | 5.355 | 4.648 |
| buccal | 90 | 4.601 | 4.311 |
| liver | 90 | 4.402 | 3.579 |

### horvath2013

| Tissue | n | MAE | Median AE |
|---|---|---|---|
| blood | 90 | 7.216 | 5.506 |
| brain | 90 | 7.030 | 7.494 |
| buccal | 90 | 7.513 | 7.325 |
| liver | 90 | 8.767 | 8.416 |

### phenoage2018

| Tissue | n | MAE | Median AE |
|---|---|---|---|
| blood | 90 | 11.167 | 10.467 |
| brain | 90 | 10.763 | 10.737 |
| buccal | 90 | 12.589 | 10.769 |
| liver | 90 | 12.406 | 11.537 |

## Batch-shift experiment (+0.05 beta offset on one replicate batch)

### grimage2019

| Batch | n | Mean |Δage| | Max |Δage| |
|---|---|---|---|
| cohort_A_rep0 | 60.0 | 13.697 | 14.327 |
| cohort_A_rep1 | 60.0 | 13.958 | 14.803 |
| cohort_B_rep0 | 60.0 | 14.039 | 14.352 |
| cohort_B_rep1 | 60.0 | 14.459 | 15.156 |
| cohort_C_rep0 | 60.0 | 14.155 | 14.616 |
| cohort_C_rep1 | 60.0 | 13.740 | 14.401 |

### hannum2013

| Batch | n | Mean |Δage| | Max |Δage| |
|---|---|---|---|
| cohort_A_rep0 | 60.0 | 6.649 | 8.079 |
| cohort_A_rep1 | 60.0 | 6.963 | 8.350 |
| cohort_B_rep0 | 60.0 | 6.985 | 8.199 |
| cohort_B_rep1 | 60.0 | 7.641 | 8.776 |
| cohort_C_rep0 | 60.0 | 6.677 | 8.145 |
| cohort_C_rep1 | 60.0 | 6.692 | 8.303 |

### horvath2013

| Batch | n | Mean |Δage| | Max |Δage| |
|---|---|---|---|
| cohort_A_rep0 | 60.0 | 3.675 | 5.148 |
| cohort_A_rep1 | 60.0 | 3.992 | 6.543 |
| cohort_B_rep0 | 60.0 | 5.318 | 7.343 |
| cohort_B_rep1 | 60.0 | 5.825 | 8.004 |
| cohort_C_rep0 | 60.0 | 5.418 | 6.280 |
| cohort_C_rep1 | 60.0 | 4.640 | 5.825 |

### phenoage2018

| Batch | n | Mean |Δage| | Max |Δage| |
|---|---|---|---|
| cohort_A_rep0 | 60.0 | 1.677 | 4.954 |
| cohort_A_rep1 | 60.0 | 1.810 | 4.979 |
| cohort_B_rep0 | 60.0 | 3.427 | 7.500 |
| cohort_B_rep1 | 60.0 | 3.016 | 6.500 |
| cohort_C_rep0 | 60.0 | 1.488 | 4.149 |
| cohort_C_rep1 | 60.0 | 2.549 | 5.456 |
