# Cross-species methylation transfer (PIX-5241)

Paired synthetic cohort (`synthetic_xspecies_v1`): 180 orthologous
regions across 3 chromosome pairs, divergence
12% per species per base, 4
samples/species, 1000 bp windows, seed 0.
Real hg38<->mm10 chains and reference epigenomes are ops-gated downloads
(`dataset_catalog.yaml`); the cohort ships synthetic .chain files in the
UCSC format so the full orthology -> transfer pipeline runs end-to-end.

## Orthology audit

- `human_to_mouse`: mapped=159, unreliable=3, unmapped=18
  - mapped: distal=31, enhancer=34, imprinted_dmr=34, promoter=28, repeat=32
  - unreliable: distal=1, promoter=1, repeat=1
  - unmapped: distal=4, enhancer=2, imprinted_dmr=2, promoter=7, repeat=3
- `mouse_to_human`: mapped=159, unreliable=3, unmapped=18
  - mapped: distal=31, enhancer=34, imprinted_dmr=34, promoter=28, repeat=32
  - unreliable: distal=1, promoter=1, repeat=1
  - unmapped: distal=4, enhancer=2, imprinted_dmr=2, promoter=7, repeat=3

Only `mapped` regions enter training and evaluation; `unreliable` and
`unmapped` loci are counted here and excluded, matching the policy that
poorly aligned sequence must not silently drive transfer metrics.

## Transfer arms

| direction | fraction | ft regions | MAE | RMSE | Pearson r |
|---|---|---|---|---|---|
| human->mouse | zero-shot | 0 | 0.1777 | 0.2226 | 0.7145 |
| human->mouse | 1% | 4 | 0.1752 | 0.2207 | 0.7156 |
| human->mouse | 10% | 12 | 0.1834 | 0.2279 | 0.6998 |
| human->mouse | 100% | 119 | 0.1394 | 0.1833 | 0.7923 |
| direction | fraction | ft regions | MAE | RMSE | Pearson r |
|---|---|---|---|---|---|
| mouse->human | zero-shot | 0 | 0.1876 | 0.2566 | 0.6258 |
| mouse->human | 1% | 4 | 0.1882 | 0.2557 | 0.6259 |
| mouse->human | 10% | 12 | 0.1863 | 0.2500 | 0.6350 |
| mouse->human | 100% | 119 | 0.1802 | 0.2366 | 0.6678 |

## Per-class diagnostics

| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| human->mouse | zero-shot | distal | 0.1844 | 0.7701 | 32 |
| human->mouse | zero-shot | enhancer | 0.2130 | 0.0579 | 32 |
| human->mouse | zero-shot | imprinted_dmr | 0.2333 | 0.4106 | 40 |
| human->mouse | zero-shot | promoter | 0.1336 | 0.8342 | 32 |
| human->mouse | zero-shot | repeat | 0.0877 | 0.9824 | 24 |
| human->mouse | 1% | distal | 0.1829 | 0.7746 | 32 |
| human->mouse | 1% | enhancer | 0.2111 | 0.0814 | 32 |
| human->mouse | 1% | imprinted_dmr | 0.2273 | 0.3868 | 40 |
| human->mouse | 1% | promoter | 0.1360 | 0.8290 | 32 |
| human->mouse | 1% | repeat | 0.0821 | 0.9819 | 24 |
| human->mouse | 10% | distal | 0.1970 | 0.7368 | 32 |
| human->mouse | 10% | enhancer | 0.2225 | -0.0151 | 32 |
| human->mouse | 10% | imprinted_dmr | 0.2366 | 0.4043 | 40 |
| human->mouse | 10% | promoter | 0.1361 | 0.8399 | 32 |
| human->mouse | 10% | repeat | 0.0873 | 0.9885 | 24 |
| human->mouse | 100% | distal | 0.1524 | 0.7580 | 32 |
| human->mouse | 100% | enhancer | 0.1529 | 0.5994 | 32 |
| human->mouse | 100% | imprinted_dmr | 0.1603 | 0.5494 | 40 |
| human->mouse | 100% | promoter | 0.1509 | 0.7480 | 32 |
| human->mouse | 100% | repeat | 0.0536 | 0.9888 | 24 |
| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| mouse->human | zero-shot | distal | 0.1722 | 0.8374 | 32 |
| mouse->human | zero-shot | enhancer | 0.1591 | 0.2255 | 32 |
| mouse->human | zero-shot | imprinted_dmr | 0.2363 | 0.0451 | 40 |
| mouse->human | zero-shot | promoter | 0.2599 | 0.2882 | 32 |
| mouse->human | zero-shot | repeat | 0.0686 | 0.9860 | 24 |
| mouse->human | 1% | distal | 0.1757 | 0.8410 | 32 |
| mouse->human | 1% | enhancer | 0.1611 | 0.2152 | 32 |
| mouse->human | 1% | imprinted_dmr | 0.2386 | 0.0397 | 40 |
| mouse->human | 1% | promoter | 0.2540 | 0.3246 | 32 |
| mouse->human | 1% | repeat | 0.0690 | 0.9859 | 24 |
| mouse->human | 10% | distal | 0.1576 | 0.8353 | 32 |
| mouse->human | 10% | enhancer | 0.1682 | 0.2092 | 32 |
| mouse->human | 10% | imprinted_dmr | 0.2323 | 0.1028 | 40 |
| mouse->human | 10% | promoter | 0.2549 | 0.3337 | 32 |
| mouse->human | 10% | repeat | 0.0804 | 0.9790 | 24 |
| mouse->human | 100% | distal | 0.1414 | 0.8226 | 32 |
| mouse->human | 100% | enhancer | 0.1901 | -0.0447 | 32 |
| mouse->human | 100% | imprinted_dmr | 0.2035 | 0.2651 | 40 |
| mouse->human | 100% | promoter | 0.2557 | 0.3544 | 32 |
| mouse->human | 100% | repeat | 0.0789 | 0.9859 | 24 |

## Interpretation

- Zero-shot transfer uses only source-species training; the 100%
  fine-tune arm shows how much target data buys back. On this cohort
  the curve is shallow at 1-10% and only clearly positive at 100%.
- Per-class ordering is *not* the naive conservation ranking. Repeat
  regions post the best zero-shot correlations because their beta is
  dominated by the shared class offset with little sequence-driven
  variance — high r there is partly a low-variance artifact, not
  evidence of conserved sequence grammar. Enhancers show the opposite
  surprise: human-mouse beta is the most conserved class, yet the
  human-trained CNN transfers poorly to mouse enhancer windows,
  consistent with motif retention (70%) eroding the exact sequence
  features the model learned.
- The two directions are asymmetric: mouse->human transfer is worse
  overall, as expected — the mouse source model trains on sequence
  that has already lost motifs to the retention step.
- These are synthetic-cohort numbers: they validate the harness, the
  orthology gate, and the direction of the effects, not real
  human<->mouse transferability. Per-class cells rest on ~6-10 eval
  regions each and should be read as indicative, not precise.
