# Model card: Reference DMR caller (Welch t-test + region merge)

- **Model:** `reference_ttest`
- **Kind:** Differential methylation region caller (reference implementation)
- **Code:** `epigenetics/dmr/callers.py`
- **Summary:** Per-CpG Welch t-test between conditions with region merging; the in-repo reference for the DMR benchmark, not a production caller.

## Intended use

- Benchmark reference for DMR detection evaluation (PIX-5238)
- Development fixture for caller-interface conformance

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Production DMR calling: unadjusted per-CpG p-values give empirical FDR ~0.94 at nominal 0.05

## Training data

No training; deterministic test. Evaluated on synthetic truth sets (spike-in, imprinted loci).

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| reference_ttest | dmr_detection | imprinted_loci_cov20_eff0.35 | 5239 | auprc=0.9974, fdr_gap_005=0.01971, region_precision=1, region_recall=1, roc_auc=0.9986 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov10_eff0.1 | 5238 | auprc=0.002921, fdr_gap_005=0.9463, region_precision=0, region_recall=0, roc_auc=0.7151 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov10_eff0.2 | 5238 | auprc=0.05208, fdr_gap_005=0.9361, region_precision=0, region_recall=0, roc_auc=0.8879 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov10_eff0.3 | 5238 | auprc=0.1582, fdr_gap_005=0.929, region_precision=1, region_recall=1, roc_auc=0.9846 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov20_eff0.1 | 5238 | auprc=0.008659, fdr_gap_005=0.944, region_precision=1, region_recall=1, roc_auc=0.7351 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov20_eff0.2 | 5238 | auprc=0.1704, fdr_gap_005=0.9311, region_precision=1, region_recall=1, roc_auc=0.9571 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov20_eff0.3 | 5238 | auprc=0.4732, fdr_gap_005=0.9285, region_precision=1, region_recall=1, roc_auc=0.9926 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov40_eff0.1 | 5238 | auprc=0.03521, fdr_gap_005=0.9389, region_precision=1, region_recall=1, roc_auc=0.862 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov40_eff0.2 | 5238 | auprc=0.4999, fdr_gap_005=0.9283, region_precision=1, region_recall=1, roc_auc=0.9976 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov40_eff0.3 | 5238 | auprc=0.8471, fdr_gap_005=0.9294, region_precision=1, region_recall=1, roc_auc=0.9996 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov5_eff0.1 | 5238 | auprc=0.004992, fdr_gap_005=0.9452, region_precision=0, region_recall=0, roc_auc=0.6484 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov5_eff0.2 | 5238 | auprc=0.0158, fdr_gap_005=0.9427, region_precision=0, region_recall=0, roc_auc=0.7972 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_island_cov5_eff0.3 | 5238 | auprc=0.01796, fdr_gap_005=0.9362, region_precision=1, region_recall=1, roc_auc=0.91 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov10_eff0.1 | 5238 | auprc=0.001223, fdr_gap_005=0.95, region_precision=0, region_recall=0, roc_auc=0.3759 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov10_eff0.2 | 5238 | auprc=0.1672, fdr_gap_005=0.939, region_precision=0, region_recall=0, roc_auc=0.5463 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov10_eff0.3 | 5238 | auprc=0.01225, fdr_gap_005=0.95, region_precision=0, region_recall=0, roc_auc=0.9412 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov20_eff0.1 | 5238 | auprc=0.06002, fdr_gap_005=0.9373, region_precision=0, region_recall=0, roc_auc=0.9424 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov20_eff0.2 | 5238 | auprc=0.06768, fdr_gap_005=0.9372, region_precision=0, region_recall=0, roc_auc=0.9505 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov20_eff0.3 | 5238 | auprc=0.6667, fdr_gap_005=0.927, region_precision=0, region_recall=0, roc_auc=0.999 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov40_eff0.1 | 5238 | auprc=0.1814, fdr_gap_005=0.9289, region_precision=0, region_recall=0, roc_auc=0.983 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov40_eff0.2 | 5238 | auprc=0.2917, fdr_gap_005=0.93, region_precision=0, region_recall=0, roc_auc=0.998 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov40_eff0.3 | 5238 | auprc=0.5833, fdr_gap_005=0.9267, region_precision=0, region_recall=0, roc_auc=0.9995 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov5_eff0.1 | 5238 | auprc=0.001771, fdr_gap_005=0.95, region_precision=0, region_recall=0, roc_auc=0.5858 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov5_eff0.2 | 5238 | auprc=0.007089, fdr_gap_005=0.9398, region_precision=0, region_recall=0, roc_auc=0.8211 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_open_sea_cov5_eff0.3 | 5238 | auprc=0.02644, fdr_gap_005=0.9373, region_precision=0, region_recall=0, roc_auc=0.9687 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov10_eff0.1 | 5238 | auprc=0.1184, fdr_gap_005=0.9409, region_precision=0, region_recall=0, roc_auc=0.8181 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov10_eff0.2 | 5238 | auprc=0.0764, fdr_gap_005=0.9329, region_precision=0, region_recall=0, roc_auc=0.8819 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov10_eff0.3 | 5238 | auprc=0.3036, fdr_gap_005=0.9268, region_precision=1, region_recall=1, roc_auc=0.9957 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov20_eff0.1 | 5238 | auprc=0.00491, fdr_gap_005=0.9456, region_precision=0, region_recall=0, roc_auc=0.8157 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov20_eff0.2 | 5238 | auprc=0.08945, fdr_gap_005=0.9361, region_precision=0, region_recall=0, roc_auc=0.9571 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov20_eff0.3 | 5238 | auprc=0.3066, fdr_gap_005=0.9272, region_precision=1, region_recall=1, roc_auc=0.9981 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov40_eff0.1 | 5238 | auprc=0.03909, fdr_gap_005=0.9319, region_precision=0, region_recall=0, roc_auc=0.8849 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov40_eff0.2 | 5238 | auprc=0.6667, fdr_gap_005=0.9293, region_precision=1, region_recall=1, roc_auc=0.9962 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov40_eff0.3 | 5238 | auprc=0.8068, fdr_gap_005=0.9311, region_precision=1, region_recall=1, roc_auc=0.9643 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov5_eff0.1 | 5238 | auprc=0.001743, fdr_gap_005=0.95, region_precision=0, region_recall=0, roc_auc=0.6478 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov5_eff0.2 | 5238 | auprc=0.01253, fdr_gap_005=0.9356, region_precision=0, region_recall=0, roc_auc=0.9374 | `5ef747551886` |
| reference_ttest | dmr_detection | spikein_shore_cov5_eff0.3 | 5238 | auprc=0.1673, fdr_gap_005=0.9311, region_precision=0, region_recall=0, roc_auc=0.9654 | `5ef747551886` |

## Known failure modes

- Requires ~10x coverage to be trustworthy (see 08-dmr-detection.md)
- Per-CpG p-values unadjusted for multiple testing until region merge
- Sensitivity collapses below coverage threshold

## Fairness and privacy

Operates on beta/M-value matrices; no personal data handled by the caller itself.

## Reproduction

```bash
uv run python -m epigenetics.scripts.dmr_benchmark
```

Verification: dmr_benchmark re-run; metrics match dmr_*.json records

## Citations

- Internal reference implementation (PIX-5238)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
