# Translational readiness memo (PIX-5250)

This memo sets the boundary of what the epigenetics program can
currently support **before** requests to use its outputs arrive. It is
deliberately written so the non-claims section is at least as specific
as the claims section. Every capability statement cites a Phase 2/3/4
result record or report; nothing here is asserted without a pointer.

Audience: anyone asked to use program outputs for health, clinical,
legal, employment, or consumer purposes — including the program's own
team when a request sounds reasonable.

---

## 1. What the program can currently support

All numbers below are from checked-in `BenchmarkResult` records
(`epigenetics/results/`) on **synthetic cohorts with planted ground
truth** unless stated otherwise. They demonstrate that the machinery
works and quantify its behaviour under known conditions — they are not
estimates of real-world performance.

### Annotation and QC

- **Array ingestion** (450K/EPIC IDAT, series-matrix) with beta + M
  values, probe annotation, and QC rules (detection p, sex check,
  sample identity): `epigenetics/array/`, report
  `docs/research/epigenetics/05-benchmark-task-suite.md` context;
  golden-file drift tests in `epigenetics/tests/test_array.py`.
- **Sequencing ingestion** (Bismark/bwa-meth/modkit) with per-assay
  coverage policy and provenance: `epigenetics/sequencing/`.
- **Genome-build liftover** with explicit mapped/split/dropped policy
  and ambiguity audit; H19/XIST regression fixture reproduces known
  coordinates in both directions: `epigenetics/liftover/`, report
  `docs/research/epigenetics/` liftover section, result records under
  `epigenetics/results/`.
- **QC/batch baseline**: empirical-Bayes ComBat with covariate
  alignment; on the synthetic 3-source cohort, study variance share
  moved 0.037 → 0.025 post-correction (`docs/research/epigenetics/`
  QC baseline report).

### Benchmark and evaluation

- **Task suite + leakage-safe splits** (tissue/assay/chromosome/
  leave-regulator-out/leave-one-cohort-out): `epigenetics/benchmark/`,
  report `05-benchmark-task-suite.md`.
- **Leaderboard**: ~50 validated result records render via `make
  report`; every record carries manifest hash, split type, seed, and
  dataset ref.

### Prediction capability (synthetic-cohort numbers)

- **Sequence → methylation**: per-CpG CNN reaches MAE ≈ 0.10–0.12,
  r ≈ 0.95 on tissue-held-out splits and MAE ≈ 0.31–0.34, r ≈ 0.08–0.25
  on chromosome-held-out splits — i.e. the model generalizes within a
  tissue context but **not** across genomic contexts it has not seen
  (`seq2meth_sequence_cnn_*.json`). Per-CpG mean baseline hits r ≈ 0.99
  on tissue splits, which is exactly the naive-looking-impressive trap
  the benchmark exists to expose.
- **Cross-species transfer** (human↔mouse, synthetic orthologous
  cohort): zero-shot MAE ≈ 0.17, r ≈ 0.73–0.75 both directions;
  100% fine-tune improves to MAE ≈ 0.14–0.17, r ≈ 0.76–0.81
  (`xspecies_*.json`). Per-class diagnostics show the ordering is not
  naive conservation — repeats look best artifactually, enhancers worst
  zero-shot (`docs/research/epigenetics/12-cross-species-transfer.md`).
- **Cell-type deconvolution**: NNLS/ridge-NNLS on synthetic mixtures
  reach mean correlation ≈ 0.999, per-cell-type RMSE ≈ 0.006;
  learned MLP ≈ 0.995 / 0.019 (`deconv_*.json`). Synthetic mixtures
  are easier than real bulk — reference-panel mismatch is untested.
- **Age clocks** (reimplemented Horvath/Hannum/PhenoAge/GrimAge with
  vendored coefficients): on synthetic cohorts, Hannum MAE ≈ 5.5y,
  Horvath ≈ 7.6y, PhenoAge ≈ 11.7y; batch-shift stress tests show
  GrimAge moves ~14y per +0.05 beta offset vs PhenoAge ~2–3.5y
  (`ageclock_*.json`, `clockstress_*.json`). Reimplementation fidelity
  on real cohorts is **not yet validated** — ops-gated.
- **DMR detection**: reference Welch-t caller with region merging —
  on imprinted truth loci at 20× coverage/effect 0.35: region
  precision/recall 1.0, ROC-AUC 0.999; below ~10× coverage no caller
  is trustworthy; unadjusted per-CpG p-values give empirical FDR ≈ 0.94
  at nominal 0.05 (`dmr_*.json`).
- **Perturbation response**: leave-regulator-out — DNMT/TET/Polycomb
  families predictable (sign accuracy 0.89–0.98, MAE 0.026–0.031);
  HDAC/KAT and cohesin/CTCF planted-unpredictable (sign ≈ 0.49–0.51,
  no improvement over zero-shot) (`perturb_*.json`,
  `docs/research/epigenetics/13-perturbation-response.md`).
- **Imprinting/XCI validation**: canonical panel concordance 0.945 on
  resolved calls, unresolved rate 0.177 fully logged; XCI Xi accuracy
  1.000 on synthetic cohort (`imprint_xci_validation.json`,
  `docs/research/epigenetics/14-imprinting-xci-validation.md`).
- **Developmental trajectories**: diffusion pseudotime recovers planted
  ordering at Spearman 0.984, stable ≥0.995 across subsamples;
  transition ordering accessibility < methylation < expression
  recovered with bootstrap CIs (`developmental_trajectory.json`,
  `docs/research/epigenetics/15-developmental-trajectories.md`).

### Evidence grading (Phase 4)

- Environment→epigenome evidence table with per-row grades
  (`16-environment-evidence.md`): smoking replicated as biomarker;
  famine/folate/stress/EDC/ART graded honestly, several contested.
- TEI audit (`17-tei-audit.md`): no human TEI claim demonstrated;
  mouse MEs replicated as machinery, exposure-TEI contested.

---

## 2. What the program explicitly cannot support

These are non-claims. Each is as specific as the claims above.

- **No diagnosis.** No output distinguishes healthy from diseased
  individuals. DMR calls, clock outputs, and deconvolution estimates
  are research measurements on defined cohorts, not clinical tests.
- **No prognosis.** Age-clock acceleration and methylation markers are
  associational; the stress tests show they are substantially driven
  by batch, tissue, and composition — none of which is a prognosis.
- **No treatment selection.** The perturbation model predicts
  delta-beta under regulator knockdown in a synthetic cohort; it says
  nothing about drug response in patients.
- **No individual-level interpretation.** All reported metrics are
  cohort-level. An individual's methylation profile cannot be run
  through these models to produce a meaningful personal result — the
  models were not trained or validated for that, and the error bars
  (e.g., clock MAE ≈ 5–25y depending on clock and cohort) are far too
  wide for individual decisions.
- **No insurance, employment, or educational decisions.** Epigenetic
  marks are modifiable, context-dependent, and ancestry/tissue-biased;
  using them for selection or underwriting would be scientifically
  unjustified and ethically impermissible.
- **No direct-to-consumer interpretation.** Consumer epigenetic-age
  tests extrapolate far beyond anything this program has validated;
  the program's own clocks show batch sensitivity that would make DTC
  numbers meaningless across labs.
- **No transgenerational or causal-environment claims in humans.**
  Per `17-tei-audit.md`, no human TEI is demonstrated; per
  `16-environment-evidence.md`, exposure→mark links are mostly
  associational and several contested. Nothing in this program licenses
  "your grandmother's famine changed your methylation" statements.
- **No cross-species clinical projection.** Mouse→human transfer
  metrics (r ≈ 0.73–0.81 after fine-tuning) are far below what clinical
  use would require, and were measured on synthetic orthologs, not real
  genomes.
- **No ancestry-generalized claims.** All cohorts to date are
  synthetic or single-ancestry public data; nothing here has been
  validated across ancestries, and methylation patterns are known to
  vary by ancestry.

---

## 3. Prerequisites for any future clinical claim

Before any output could support a clinical statement, **all** of the
following would be required — none is currently met:

1. **Real-cohort validation.** Every Phase 2/3 model has only been
   evaluated on synthetic cohorts with planted ground truth. Real
   ENCODE/IHEC, scNMT-seq, CRISPRi/a, and ASM datasets are catalogued
   but ops-gated; until they are ingested and the models re-evaluated,
   all performance numbers are machinery checks.
2. **Prospective cohorts.** Case-control and retrospective findings
   cannot establish clinical validity; prospective collection with
   pre-registered endpoints is required.
3. **Assay standardization.** Clock batch sensitivity (GrimAge ~14y
   per 0.05 beta offset) means cross-lab clinical use is impossible
   without standardized processing — a solved problem for research,
   unsolved for clinics.
4. **Ancestry and tissue generalization.** Validation across ≥3
   ancestry groups and the relevant tissue types; current work is
   blood-centric and synthetic.
5. **Regulatory pathway.** Any clinical use requires the applicable
   regulatory framework (e.g., FDA device regulation for a
   methylation-based test); the program has no regulatory strategy and
   this memo does not propose one.
6. **Independent replication.** Every reported result would need
   reproduction by a group without access to the original code/data —
   the program's reproducibility infrastructure (manifest hashes,
   pinned seeds) supports this but has not yet been exercised
   externally.

---

## 4. Privacy position

- **Aggregate-only.** All program outputs are cohort-level statistics.
  No individual-level methylation profiles, genotypes, or clinical
  data are stored in this repository or reported in any deliverable.
- **No re-identification.** Genomic and methylation data are
  inherently identifying; the program will not attempt to link
  aggregates back to individuals, and any future data ingestion must
  preserve the consent scope recorded in `dataset_catalog.yaml`
  (GTEx is controlled-access; several catalogs are mixed-use).
- **No individual-level reporting.** Results documents report means,
  correlations, and rates — never per-sample values that could be
  attributed to a person.
- **Controlled data stays controlled.** Accessions flagged controlled
  in the catalog are referenced, not mirrored; ingestion of
  controlled-access datasets requires the data-access agreements
  themselves, not just the accession number.

---

## 5. Bottom line

The program has built credible *machinery*: ingestion, QC, liftover,
benchmarks, models, and honest evaluation harnesses — all verified on
synthetic ground truth. It has not built credible *clinical numbers*:
every performance figure is a synthetic-cohort result, every real
dataset is still gated, and every translational use is explicitly out
of scope until Section 3's prerequisites are met. Requests to use
these outputs clinically should be declined with this memo.
