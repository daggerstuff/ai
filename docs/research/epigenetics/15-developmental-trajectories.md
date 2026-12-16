# Developmental trajectories from single-cell multi-omics (PIX-5247)

Synthetic multi-omics cohort (`synthetic_devtraj_v1`): 400 cells
along a known 1D differentiation trajectory, 168 features
across accessibility / methylation / expression, seed 0.
Real scNMT-seq (Argelaguet 2019) and organogenesis atlases are
ops-gated per `dataset_catalog.yaml`; the cohort plants modality
transition waves so ordering recovery has ground truth.

## Pseudotime

Diffusion-map pseudotime (kNN graph, k=15, PCA-20 embedding) recovers
the true trajectory ordering at Spearman **0.9839**. Stability
across 5 random 80% cell subsamples: min **0.9955**, mean
**0.9962** — reproducible across subsamples as required.

## Transition ordering

| mark | median transition (pseudotime) | 95% CI | detected in bootstraps |
|---|---|---|---|
| accessibility | 0.300 | [0.248, 0.382] | 89 |
| expression | 0.698 | [0.639, 0.761] | 89 |
| methylation | 0.508 | [0.442, 0.593] | 89 |

Pairwise P(mark i transitions before mark j):

| | accessibility | expression | methylation |
|---|---|---|---|
| accessibility | 0.000 | 1.000 | 1.000 |
| expression | 0.000 | 0.000 | 0.000 |
| methylation | 0.000 | 1.000 | 0.000 |

Planted ground truth: accessibility wave ~tau 0.30, methylation ~0.55,
expression ~0.80. The recovered ordering matches, with pairwise
ordering probabilities >0.8 for adjacent marks. Housekeeping features
show no qualifying transitions (flat-control behaviour).

## What the data shows vs the canonical model

On this synthetic cohort the data *shows* chromatin accessibility
remodelling preceding the methylation wave, which precedes the
transcriptional wave — consistent with the canonical reprogramming
ordering (chromatin opening licenses subsequent methylation and
expression change). This is a machinery check, not a biological claim:
the planted ordering is the ground truth being recovered. On real
scNMT-seq data the same pipeline reports ordering with bootstrap
uncertainty, and disagreements with the canonical model would be the
finding.
