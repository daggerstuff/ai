# Benchmark task suite (PIX-5234)

> Machine-readable contract: `epigenetics/benchmark/task_suite.yaml`.
> Metric implementations: `epigenetics/benchmark/metrics.py`.
> This doc is the human-readable rendering; keep in sync with the YAML.

Every Phase 2/3 result is scored on one of five fixed tasks. Per-task
metrics run per leakage-safe split (PIX-5235); the leaderboard reports
mean and worst-split. `pass_bar` is the floor for "better than noise",
not a target.

## methylation_prediction

- **Input:** CpG/site features (sequence context, chromatin state where
  available) for held-out samples.
- **Target:** beta value per CpG per sample.
- **Metrics:** per-CpG MAE, Pearson r, and MAE/r stratified by CpG
  density class (island / shore / shelf / open sea).
- **Pass bar:** Pearson r ≥ 0.5, MAE ≤ 0.15.
- **What good means:** r > 0.7 approaches the assay noise floor (array
  replicates ~0.98; WGBS biological replicates ~0.95+ at coverage).
  r 0.5–0.7 captures major hypo/hypermethylated structure but misses
  sample-specific variation. Below 0.5 the model is tracking assay or
  batch artifacts, not biology.

## dmr_detection

- **Input:** per-CpG methylation calls + sample group labels.
- **Target:** binary DMR calls per region vs curated truth sets.
- **Metrics:** AUPRC, ROC-AUC, and nominal-vs-empirical FDR calibration.
- **Pass bar:** AUPRC ≥ 0.3.
- **What good means:** DMRs are rare, so AUPRC 0.3 is strong. The
  load-bearing metric is FDR calibration — a caller reporting nominal
  0.05 that delivers empirical 0.20 produces confident wrong biology.

## deconvolution

- **Input:** bulk beta/M matrix + reference cell-type profiles.
- **Target:** cell-type proportion vector per bulk sample.
- **Metrics:** per-cell-type RMSE (mean over types + overall).
- **Pass bar:** RMSE ≤ 0.08.
- **What good means:** <0.05 recovers proportions within ~5 points —
  enough for compositional-shift detection. 0.05–0.10 usable on major
  lineages. Above 0.10 the estimate is dominated by reference-profile
  mismatch, the dominant real-world failure mode.

## age_prediction

- **Input:** CpG beta values at clock loci (or full matrix) + covariates.
- **Target:** chronological age.
- **Metrics:** MAE, median absolute error, bias, and OLS slope of
  (pred − true) vs true age.
- **Pass bar:** MAE ≤ 5.0 years.
- **What good means:** pan-tissue clocks reach MAE ~3–4 yr in
  distribution; leave-cohort-out >6 yr indicates cohort/batch
  memorization. Slope < −0.1 exposes range compression — the clock
  under-predicts old, over-predicts young: the signature of a batch
  detector.

## imputation

- **Input:** partially observed beta matrix with masked entries.
- **Target:** beta values at masked positions.
- **Metrics:** masked-CpG MAE at 10/30/50% missingness (seeded,
  deterministic).
- **Pass bar:** MAE ≤ 0.10 at 30% missingness.
- **What good means:** MAE 0.10 at 30% missingness keeps imputed values
  within typical biological variation for most CpGs — fine for
  DMR-scale analyses, marginal for single-CpG clock work where error
  compounds.
