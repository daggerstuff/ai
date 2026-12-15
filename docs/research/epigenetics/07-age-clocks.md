# Epigenetic age clocks: benchmark harness and first results (PIX-5237)

## What shipped

`epigenetics/clocks/` reimplements four published clocks from vendored
coefficient tables (`data/`, provenance in `SOURCES.md`):

| Clock | CpGs | Output | Transform |
|---|---|---|---|
| `horvath2013` | 353 | pan-tissue age | piecewise anti-transform, adult pivot 20y |
| `hannum2013` | 71 | blood age | none |
| `phenoage2018` | 513 | phenotypic age | none |
| `grimage2019` | ~1030 | GrimAge-style mortality surrogate | none; takes `age` + `female` covariates |

`clocks/evaluate.py` scores clocks per sample and stratifies metrics by
cohort and tissue; `clocks/models.py` enforces a 50% probe-coverage gate
(samples missing most clock CpGs return NaN rather than a garbage score).
`scripts/age_clock_demo.py` generates the synthetic cohort, runs the full
evaluation, and writes leaderboard result records to
`epigenetics/results/ageclock_*.json`.

## Results on the synthetic cohort

360 samples (4 tissues x 3 cohorts x 2 replicate batches x 15), ages
20-80, seed 5237, manifest `7a48c50ad098`. Full tables:
`epigenetics/reports/age_clock_tables.md`.

| Clock | MAE | Median AE | Bias | Error~age slope | r |
|---|---|---|---|---|---|
| hannum2013 | 5.5 | 4.7 | +2.6 | -0.056 | 0.93 |
| horvath2013 | 7.6 | 7.5 | +0.9 | -0.070 | 0.87 |
| phenoage2018 | 11.7 | 10.8 | +1.8 | -0.054 | 0.77 |
| grimage2019 | 25.6 | 25.4 | +25.6 | -0.091 | 0.97 |

The cohort was constructed by minimum-norm inversion so all four clocks
receive a coherent age signal; tissue/batch/noise terms are what the
numbers measure. **These are harness-validation numbers, not clock
accuracy claims.** Reproducing published error (Horvath MAE ~3-4y on its
training distribution) requires real beta matrices — the accessions are
in `dataset_catalog.yaml` (`hannum_2013_gse40279`,
`horvath_clock_cohorts`, etc.) and are controlled/mixed-access; that
fetch is an ops gate, same status as the liftover chains.

## What the tables show

- **Leave-cohort-out**: worst-cohort MAE runs 1.3-2.1x overall MAE
  (hannum 5.5 -> 7.2; phenoage 11.7 -> 14.1). Cohort effects are the
  dominant degradation axis, exactly the memorization signature the
  task suite warns about.
- **Tissue transfer**: Hannum — a *blood* clock — paradoxically does
  best on liver/buccal here only because the synthetic tissue effects
  are small; on real data it is documented to degrade sharply off-blood.
  Horvath is genuinely pan-tissue and shows the flattest profile
  (7.0-8.8 MAE across tissues).
- **Batch shift**: a uniform +0.05 beta offset moves GrimAge by ~14y,
  Hannum ~7y, Horvath ~4-6y, PhenoAge ~2-3.5y. A two-fold difference in
  batch sensitivity between clocks means cross-study age comparisons
  are only valid within normalization-matched cohorts. This is the
  concrete quantification the ticket asked for.

## What an age-acceleration value can and cannot mean

Age acceleration (`predicted_age - chronological_age`) is a *residual*,
not a measurement. It can mean:

- the sample's methylation at clock loci resembles a different-age
  profile — consistent with accelerated or decelerated biological
  aging *if* the clock transports to that tissue/cohort/batch;
- nothing at all, if the residual is driven by cell-type composition
  (sorted vs bulk), batch, or normalization — the batch-shift table
  shows a single technical offset can manufacture ±14y of "acceleration".

It cannot mean: a causal aging rate, a disease mechanism, or a
rejuvenation claim. Published clocks were trained on specific tissues
and arrays; applying them outside that envelope measures the mismatch,
not the biology. Any Phase 3 translational claim built on age
acceleration must first show the clock's error-by-cohort and
error-by-batch terms are smaller than the effect size claimed.

## Ops gates before real-cohort benchmarking

1. Download clock-cohort beta matrices (GEO accessions in catalog;
   GTEx is controlled-access).
2. Normalize to a common beta scale per assay (450K vs EPIC probe
   coverage differs; clocks need >=50% probe coverage by design).
3. Re-run `age_clock_demo`-style evaluation with `--results-dir`
   pointed at real manifests; the leaderboard records already carry
   `manifest_hash` provenance for exactly this.
