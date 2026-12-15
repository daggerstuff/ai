# DMR detection benchmark (PIX-5238)

## What shipped

`epigenetics/dmr/`:

- `truth.py` — curated truth sets. `imprinted_dmrs.yaml`: 17 germline
  imprinted DMRs in hg19 coordinates (humanimprints.net table,
  cross-checked vs Monk et al. 2019); `tissue_dmrs.yaml`: starter
  tissue/cell-type set (FOXP3 TSDR, bounds marked approximate).
- `callers.py` — `DMRCaller` protocol, `CallerResult`, `CallerOptions`,
  and `ReferenceCaller`: a vectorized per-CpG Welch t-test between two
  groups plus greedy region merging (alpha, min_delta, min_sites,
  max_gap_bp). `EXTERNAL_CALLERS` registers DSS, metilene, and bsseq
  with their invocation contracts and `available()` binary checks —
  they run when the R/Bioconductor toolchain is present.
- `evaluate.py` — site-level AUPRC/ROC-AUC against truth labels,
  region-level recall/precision/F1, and empirical-vs-nominal FDR
  calibration.
- `scripts/dmr_benchmark.py` — the spike-in sweep and imprinted-locus
  demo; writes `dmr_detection` result records and
  `epigenetics/reports/dmr_tables.md`.

## Results (simulated, seed 5238, manifest `5ef747551886`)

Full tables: `epigenetics/reports/dmr_tables.md`. Headline findings:

- **Imprinted demo**: all 17 curated loci detected at 20x coverage,
  effect 0.35, region precision 1.0, site AUPRC 0.997. Parent-of-origin
  differences are large and easy — they are a sanity check, not a hard
  regime.
- **Coverage is the dominant axis**: at 5x coverage nothing reaches
  usable AUPRC (<0.05 everywhere) regardless of effect size; at 40x,
  island/shore contexts reach AUPRC 0.5-0.85 for effect >= 0.2.
- **CpG density gates region calling**: in open-sea context (~1 CpG/kb)
  a 2 kb truth region contains ~2 sites — below `min_sites=3`, so
  region recall is 0 at *every* coverage/effect cell even when site-level
  AUC is high. Sparse-context DMRs need either relaxed min_sites or
  smoothing-based callers (DSS/bsseq's actual selling point).
- **FDR calibration is the load-bearing failure**: empirical FDR at
  nominal 0.05 is ~0.93-0.95 across the whole sweep — unadjusted
  per-CpG p-values are wildly anti-conservative under 40k-site
  multiple testing. Region-level merging rescues precision (called
  regions are nearly all real in high-power cells), which is exactly
  why the task suite weights `fdr_calibration` over raw AUPRC.

## Which caller to use per regime (from this harness)

| Regime | Reference t-test+merge | Notes |
|---|---|---|
| Island/shore, coverage >= 20x, effect >= 0.2 | usable | region recall/precision ~1.0 |
| Island/shore, coverage 10x or effect ~0.1 | marginal | site ranking ok, region calls unreliable |
| Coverage < 10x | **no caller trustworthy** | AUPRC < 0.2 at every effect size tested |
| Open sea (sparse CpG) | reference caller cannot form regions | needs smoothing callers (DSS/bsseq) or relaxed min_sites |

The "coverage below which no caller is trustworthy" answer from this
sweep: **below ~10x per-CpG coverage, no configuration of the
reference caller produces usable DMR calls** — consistent with the
literature rule of thumb that DMR calling needs tens of reads per CpG.

## Ops gates

- Real-data runs need DSS/metilene/bsseq installed (registered in
  `EXTERNAL_CALLERS`) plus beta matrices from the catalog accessions.
- The tissue-specific truth set is a starter list; expansion to
  Roadmap/EpiClock DMR catalogs is tracked as follow-up.
- Imprinted coordinates are hg19; lift via `epigenetics.liftover`
  before comparing against GRCh38 assays.
