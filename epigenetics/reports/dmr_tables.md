# DMR detection benchmark tables (simulated)

seed=5238, n=6vs6 per arm, manifest `5ef747551886`
Caller: `reference_ttest` (per-CpG Welch t + region merge).
External callers DSS/metilene/bsseq are registered in
`epigenetics.dmr.callers.EXTERNAL_CALLERS` and run when binaries
are present; this table is the harness sanity baseline.

## Spike-in sensitivity sweep

| density | coverage | effect | auprc | roc_auc | region_recall | region_precision | fdr_gap_005 |
|---|---|---|---|---|---|---|---|
| island | 5 | 0.1 | 0.005 | 0.648 | 0.0 | 0.0 | 0.945 |
| island | 5 | 0.2 | 0.016 | 0.797 | 0.0 | 0.0 | 0.943 |
| island | 5 | 0.3 | 0.018 | 0.91 | 1.0 | 1.0 | 0.936 |
| island | 10 | 0.1 | 0.003 | 0.715 | 0.0 | 0.0 | 0.946 |
| island | 10 | 0.2 | 0.052 | 0.888 | 0.0 | 0.0 | 0.936 |
| island | 10 | 0.3 | 0.158 | 0.985 | 1.0 | 1.0 | 0.929 |
| island | 20 | 0.1 | 0.009 | 0.735 | 1.0 | 1.0 | 0.944 |
| island | 20 | 0.2 | 0.17 | 0.957 | 1.0 | 1.0 | 0.931 |
| island | 20 | 0.3 | 0.473 | 0.993 | 1.0 | 1.0 | 0.929 |
| island | 40 | 0.1 | 0.035 | 0.862 | 1.0 | 1.0 | 0.939 |
| island | 40 | 0.2 | 0.5 | 0.998 | 1.0 | 1.0 | 0.928 |
| island | 40 | 0.3 | 0.847 | 1.0 | 1.0 | 1.0 | 0.929 |
| shore | 5 | 0.1 | 0.002 | 0.648 | 0.0 | 0.0 | 0.95 |
| shore | 5 | 0.2 | 0.013 | 0.937 | 0.0 | 0.0 | 0.936 |
| shore | 5 | 0.3 | 0.167 | 0.965 | 0.0 | 0.0 | 0.931 |
| shore | 10 | 0.1 | 0.118 | 0.818 | 0.0 | 0.0 | 0.941 |
| shore | 10 | 0.2 | 0.076 | 0.882 | 0.0 | 0.0 | 0.933 |
| shore | 10 | 0.3 | 0.304 | 0.996 | 1.0 | 1.0 | 0.927 |
| shore | 20 | 0.1 | 0.005 | 0.816 | 0.0 | 0.0 | 0.946 |
| shore | 20 | 0.2 | 0.089 | 0.957 | 0.0 | 0.0 | 0.936 |
| shore | 20 | 0.3 | 0.307 | 0.998 | 1.0 | 1.0 | 0.927 |
| shore | 40 | 0.1 | 0.039 | 0.885 | 0.0 | 0.0 | 0.932 |
| shore | 40 | 0.2 | 0.667 | 0.996 | 1.0 | 1.0 | 0.929 |
| shore | 40 | 0.3 | 0.807 | 0.964 | 1.0 | 1.0 | 0.931 |
| open_sea | 5 | 0.1 | 0.002 | 0.586 | 0.0 | 0.0 | 0.95 |
| open_sea | 5 | 0.2 | 0.007 | 0.821 | 0.0 | 0.0 | 0.94 |
| open_sea | 5 | 0.3 | 0.026 | 0.969 | 0.0 | 0.0 | 0.937 |
| open_sea | 10 | 0.1 | 0.001 | 0.376 | 0.0 | 0.0 | 0.95 |
| open_sea | 10 | 0.2 | 0.167 | 0.546 | 0.0 | 0.0 | 0.939 |
| open_sea | 10 | 0.3 | 0.012 | 0.941 | 0.0 | 0.0 | 0.95 |
| open_sea | 20 | 0.1 | 0.06 | 0.942 | 0.0 | 0.0 | 0.937 |
| open_sea | 20 | 0.2 | 0.068 | 0.95 | 0.0 | 0.0 | 0.937 |
| open_sea | 20 | 0.3 | 0.667 | 0.999 | 0.0 | 0.0 | 0.927 |
| open_sea | 40 | 0.1 | 0.181 | 0.983 | 0.0 | 0.0 | 0.929 |
| open_sea | 40 | 0.2 | 0.292 | 0.998 | 0.0 | 0.0 | 0.93 |
| open_sea | 40 | 0.3 | 0.583 | 0.999 | 0.0 | 0.0 | 0.927 |

## Imprinted-DMR demo (curated hg19 loci, simulated parent-of-origin signal)

| experiment | n_regions | region_recall | region_precision | auprc | roc_auc | n_called |
|---|---|---|---|---|---|---|
| imprinted | 17 | 1.0 | 1.0 | 0.997 | 0.999 | 35 |

### Per-region detection

| Region | Chrom | Detected |
|---|---|---|
| PPIEL:Ex1-DMR | chr1 | yes |
| H19/IGF2:IG-DMR | chr11 | yes |
| IGF2:alt-TSS-DMR | chr11 | yes |
| KCNQ1OT1:TSS-DMR | chr11 | yes |
| RB1:Int2-DMR | chr13 | yes |
| MEG3/DLK1:IG-DMR | chr14 | yes |
| MEG3:TSS-DMR | chr14 | yes |
| MEG8:Int2-DMR | chr14 | yes |
| MAGEL2:TSS-DMR | chr15 | yes |
| NDN:TSS-DMR | chr15 | yes |
| SNRPN:alt-TSS-DMR | chr15 | yes |
| SNRPN:Int1-DMR1 | chr15 | yes |
| SNRPN:Int1-DMR2 | chr15 | yes |
| SNURF:TSS-DMR | chr15 | yes |
| IGF1R:Int2-DMR | chr15 | yes |
| ZNF331:alt-TSS-DMR2 | chr19 | yes |
| PEG3:TSS-DMR | chr19 | yes |
