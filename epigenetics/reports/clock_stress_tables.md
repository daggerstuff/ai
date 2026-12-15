# Age-clock stress tests (PIX-5243)

n=360 samples, 1905 probes (union of clock CpGs), seed=5243, manifest `de40a3a7504d`

Cohort: bulk beta is a proportion-weighted mixture of 6 cell-type reference betas (NNLS-recoverable, deconv eval {"mean_rmse": 0.0741, "mean_correlation": 0.9913}) plus a minimum-norm age signal, tissue/batch effects, noise. Immune proportion drifts with age (factor 0.9 per 30y).

## Verdict: clocks vs composition-only control

| Clock | MAE | Control MAE | delta vs control | Beats control? |
|---|---|---|---|---|
| hannum2013 | 3.572 | 14.005 | -10.433 | yes |
| grimage2019 | 4.985 | 14.005 | -9.020 | yes |
| horvath2013 | 6.236 | 14.005 | -7.769 | yes |
| phenoage2018 | 11.511 | 14.005 | -2.494 | yes |

**0 of 4 clocks fail to beat the composition-only control**.

## Ablations (overall MAE)

| Clock | raw | -composition (beta) | ComBat batch-corrected | -composition (prediction) |
|---|---|---|---|---|
| grimage2019 | 4.985 | 5.108 | 3.325 | 4.289 |
| hannum2013 | 3.572 | 50.727 | 3.394 | 2.270 |
| horvath2013 | 6.236 | 15.996 | 4.981 | 5.313 |
| phenoage2018 | 11.511 | 13.668 | 9.566 | 9.203 |

`-composition (beta)`: every probe residualised on estimated cell proportions before scoring. `pred_residualised`: the clock's prediction AND chronological age both residualised on proportions - MAE measures age signal beyond composition (truth is the composition-residualised age, not chronological age).

## MAE by tissue

| Tissue | grimage2019 | hannum2013 | horvath2013 | phenoage2018 |
|---|---|---|---|---|
| blood | 4.096 | 5.559 | 5.321 | 8.605 |
| brain | 4.143 | 4.616 | 7.196 | 10.227 |
| buccal | 7.421 | 2.089 | 7.564 | 17.073 |
| liver | 4.281 | 2.025 | 4.863 | 10.139 |

## Worst-cohort MAE (cohort shift)

| Clock | Worst cohort | Worst MAE | Overall MAE |
|---|---|---|---|
| grimage2019 | cohort_C | 8.524 | 4.985 |
| hannum2013 | cohort_B | 3.936 | 3.572 |
| horvath2013 | cohort_C | 8.019 | 6.236 |
| phenoage2018 | cohort_C | 14.665 | 11.511 |
## Calibration: mean predicted vs mean chronological age (deciles)

### grimage2019

| bin | n | mean pred | mean age | MAE | <=10y |
|---|---|---|---|---|---|
| (17.017, 30.199] | 36 | 25.541 | 25.589 | 2.890 | 1.000 |
| (30.199, 37.092] | 36 | 33.889 | 29.826 | 5.011 | 0.889 |
| (37.092, 42.45] | 36 | 40.056 | 36.824 | 5.384 | 0.778 |
| (42.45, 47.368] | 36 | 44.793 | 41.504 | 4.983 | 0.917 |
| (47.368, 54.493] | 36 | 51.504 | 47.298 | 5.676 | 0.806 |
| (54.493, 59.77] | 36 | 57.362 | 53.927 | 5.630 | 0.833 |
| (59.77, 65.816] | 36 | 62.617 | 61.126 | 5.361 | 0.889 |
| (65.816, 70.46] | 36 | 68.485 | 67.105 | 4.142 | 0.917 |
| (70.46, 75.685] | 36 | 73.207 | 70.963 | 4.167 | 0.861 |