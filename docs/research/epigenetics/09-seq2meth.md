# Sequence-to-methylation baseline (PIX-5240)

Synthetic cohort (`synthetic_seq2meth_v1`): 512 CpGs across
6 chromosomes, 9 samples across
3 tissues, 800 bp windows, seed 0.
Real ENCODE/IHEC reference epigenomes are an ops-gated download
(`dataset_catalog.yaml`); this run exercises the full harness end-to-end.

## Results

| split | model | MAE | Pearson r | n |
|---|---|---|---|---|
| chrom:chr4 | cnn | 0.3386 | 0.1299 | 738 |
| chrom:chr4 | global_mean | 0.3522 | 0.1210 | 738 |
| chrom:chr4 | ridge | 0.1195 | 0.9684 | 738 |
| chrom:chr3 | cnn | 0.3352 | 0.1178 | 729 |
| chrom:chr3 | global_mean | 0.3369 | 0.1412 | 729 |
| chrom:chr3 | ridge | 0.1261 | 0.9598 | 729 |
| chrom:chr6 | cnn | 0.3396 | 0.0772 | 720 |
| chrom:chr6 | global_mean | 0.3373 | 0.1387 | 720 |
| chrom:chr6 | ridge | 0.1196 | 0.9652 | 720 |
| chrom:chr5 | cnn | 0.3137 | 0.1982 | 792 |
| chrom:chr5 | global_mean | 0.3369 | 0.1355 | 792 |
| chrom:chr5 | ridge | 0.1170 | 0.9631 | 792 |
| chrom:chr1 | cnn | 0.3289 | 0.1198 | 747 |
| chrom:chr1 | global_mean | 0.3464 | 0.1391 | 747 |
| chrom:chr1 | ridge | 0.1187 | 0.9663 | 747 |
| chrom:chr2 | cnn | 0.3317 | 0.2549 | 765 |
| chrom:chr2 | global_mean | 0.3709 | 0.1070 | 765 |
| chrom:chr2 | ridge | 0.1387 | 0.9711 | 765 |
| tissue:tissue_2 | cnn | 0.1229 | 0.9478 | 1536 |
| tissue:tissue_2 | global_mean | 0.3412 | 0.0307 | 1536 |
| tissue:tissue_2 | per_cpg_mean | 0.0735 | 0.9913 | 1536 |
| tissue:tissue_2 | ridge | 0.1236 | 0.9810 | 1536 |
| tissue:tissue_0 | cnn | 0.1170 | 0.9530 | 1536 |
| tissue:tissue_0 | global_mean | 0.3470 | 0.0335 | 1536 |
| tissue:tissue_0 | per_cpg_mean | 0.0893 | 0.9899 | 1536 |
| tissue:tissue_0 | ridge | 0.1321 | 0.9428 | 1536 |
| tissue:tissue_1 | cnn | 0.1010 | 0.9579 | 1536 |
| tissue:tissue_1 | global_mean | 0.3504 | 0.0343 | 1536 |
| tissue:tissue_1 | per_cpg_mean | 0.0243 | 0.9971 | 1536 |
| tissue:tissue_1 | ridge | 0.1266 | 0.9670 | 1536 |

## What this does and does not show

- **Leave-chromosome-out**: the CNN beats the global-mean bar on
  3/6 held-out chromosomes (r ~
  0.08-
  0.25) but is far below
  the engineered-feature ridge (r ~ 0.94-
  0.98). At ~500-CpG synthetic scale the CNN cannot learn
  window-level composition statistics (CG count, GC, motif density)
  that the ridge gets handed as features — real seq2meth models train
  on orders of magnitude more windows, which is the ops-gated next step.
- **Leave-tissue-out**: CNN r ~
  0.95-
  0.96, comparable to
  ridge and below per-CpG mean — expected, since per-CpG mean
  memorizes each site's train-tissue average while the CNN sees only
  sequence. The tissue offset is unpredictable from sequence alone.
- The frozen-embedding input path (`EmbeddingHeadModel`) shares the
  same training loop; a real DNA-LM is an ops-gated download.
- Honest status vs the ticket's done-when: the harness, splits,
  baselines, stratification, and result records are all in place; the
  CNN does **not** yet beat the ridge/per-CpG bars on this synthetic
  cohort. That is the correct benchmark behaviour — it is the bar a
  real-data model must clear, not a bug to tune away.
