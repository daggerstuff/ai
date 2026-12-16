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
| human->mouse | zero-shot | 0 | 0.1646 | 0.2018 | 0.7400 |
| human->mouse | 1% | 4 | 0.1612 | 0.2002 | 0.7435 |
| human->mouse | 10% | 12 | 0.1676 | 0.2030 | 0.7376 |
| human->mouse | 100% | 119 | 0.1485 | 0.1832 | 0.7948 |
| direction | fraction | ft regions | MAE | RMSE | Pearson r |
|---|---|---|---|---|---|
| mouse->human | zero-shot | 0 | 0.1866 | 0.2425 | 0.6611 |
| mouse->human | 1% | 4 | 0.1854 | 0.2464 | 0.6590 |
| mouse->human | 10% | 12 | 0.1869 | 0.2375 | 0.6673 |
| mouse->human | 100% | 119 | 0.1871 | 0.2255 | 0.6925 |

## Per-class diagnostics

| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| human->mouse | zero-shot | distal | 0.1591 | 0.7680 | 32 |
| human->mouse | zero-shot | enhancer | 0.1712 | 0.4803 | 32 |
| human->mouse | zero-shot | imprinted_dmr | 0.1820 | 0.4746 | 40 |
| human->mouse | zero-shot | promoter | 0.1988 | 0.6622 | 32 |
| human->mouse | zero-shot | repeat | 0.0885 | 0.9542 | 24 |
| human->mouse | 1% | distal | 0.1563 | 0.7733 | 32 |
| human->mouse | 1% | enhancer | 0.1690 | 0.5028 | 32 |
| human->mouse | 1% | imprinted_dmr | 0.1713 | 0.4823 | 40 |
| human->mouse | 1% | promoter | 0.1998 | 0.6561 | 32 |
| human->mouse | 1% | repeat | 0.0893 | 0.9502 | 24 |
| human->mouse | 10% | distal | 0.1674 | 0.7365 | 32 |
| human->mouse | 10% | enhancer | 0.1718 | 0.5141 | 32 |
| human->mouse | 10% | imprinted_dmr | 0.1899 | 0.4169 | 40 |
| human->mouse | 10% | promoter | 0.1968 | 0.6943 | 32 |
| human->mouse | 10% | repeat | 0.0865 | 0.9652 | 24 |
| human->mouse | 100% | distal | 0.1538 | 0.7573 | 32 |
| human->mouse | 100% | enhancer | 0.1616 | 0.6211 | 32 |
| human->mouse | 100% | imprinted_dmr | 0.1509 | 0.6399 | 40 |
| human->mouse | 100% | promoter | 0.1869 | 0.6421 | 32 |
| human->mouse | 100% | repeat | 0.0690 | 0.9622 | 24 |
| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| mouse->human | zero-shot | distal | 0.2024 | 0.6729 | 32 |
| mouse->human | zero-shot | enhancer | 0.1534 | 0.2718 | 32 |
| mouse->human | zero-shot | imprinted_dmr | 0.2267 | 0.2506 | 40 |
| mouse->human | zero-shot | promoter | 0.2334 | 0.4873 | 32 |
| mouse->human | zero-shot | repeat | 0.0803 | 0.9783 | 24 |
| mouse->human | 1% | distal | 0.2054 | 0.6883 | 32 |
| mouse->human | 1% | enhancer | 0.1479 | 0.2920 | 32 |
| mouse->human | 1% | imprinted_dmr | 0.2286 | 0.2237 | 40 |
| mouse->human | 1% | promoter | 0.2315 | 0.4924 | 32 |
| mouse->human | 1% | repeat | 0.0756 | 0.9804 | 24 |
| mouse->human | 10% | distal | 0.2017 | 0.6661 | 32 |
| mouse->human | 10% | enhancer | 0.1541 | 0.2791 | 32 |
| mouse->human | 10% | imprinted_dmr | 0.2310 | 0.2512 | 40 |
| mouse->human | 10% | promoter | 0.2264 | 0.5196 | 32 |
| mouse->human | 10% | repeat | 0.0845 | 0.9798 | 24 |
| mouse->human | 100% | distal | 0.1932 | 0.6319 | 32 |
| mouse->human | 100% | enhancer | 0.1624 | 0.2362 | 32 |
| mouse->human | 100% | imprinted_dmr | 0.1974 | 0.5071 | 40 |
| mouse->human | 100% | promoter | 0.2448 | 0.4510 | 32 |
| mouse->human | 100% | repeat | 0.1180 | 0.9566 | 24 |

## Interpretation

- Zero-shot transfer uses only source-species training; the 100%
  fine-tune arm shows how much target data buys back. Human->mouse
  stays flat at 1-10% and only clearly improves at 100%; mouse->human
  stays flat across the whole curve.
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
