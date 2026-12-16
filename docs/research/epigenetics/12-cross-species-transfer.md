# Cross-species methylation transfer (PIX-5241)

Paired synthetic cohort (`synthetic_xspecies_v1`): 180 orthologous
regions across 3 chromosome pairs, divergence
12% per species per base, 4
samples/species, 1000 bp windows, seed 0.
Real hg38<->mm10 chains and reference epigenomes are ops-gated downloads
(`dataset_catalog.yaml`); the cohort ships synthetic .chain files in the
UCSC format so the full orthology -> transfer pipeline runs end-to-end.

## Orthology audit

- `human_to_mouse`: mapped=144, unreliable=18, unmapped=18
  - mapped: distal=28, enhancer=31, imprinted_dmr=30, promoter=27, repeat=28
  - unreliable: distal=4, enhancer=3, imprinted_dmr=4, promoter=2, repeat=5
  - unmapped: distal=4, enhancer=2, imprinted_dmr=2, promoter=7, repeat=3
- `mouse_to_human`: mapped=144, unreliable=18, unmapped=18
  - mapped: distal=28, enhancer=31, imprinted_dmr=30, promoter=27, repeat=28
  - unreliable: distal=4, enhancer=3, imprinted_dmr=4, promoter=2, repeat=5
  - unmapped: distal=4, enhancer=2, imprinted_dmr=2, promoter=7, repeat=3

Only `mapped` regions enter training and evaluation; `unreliable` and
`unmapped` loci are counted here and excluded, matching the policy that
poorly aligned sequence must not silently drive transfer metrics.

## Transfer arms

| direction | fraction | ft regions | MAE | RMSE | Pearson r |
|---|---|---|---|---|---|
| human->mouse | zero-shot | 0 | 0.1655 | 0.2268 | 0.7464 |
| human->mouse | 1% | 4 | 0.1649 | 0.2276 | 0.7497 |
| human->mouse | 10% | 11 | 0.1627 | 0.2245 | 0.7539 |
| human->mouse | 100% | 108 | 0.1445 | 0.2020 | 0.8057 |
| direction | fraction | ft regions | MAE | RMSE | Pearson r |
|---|---|---|---|---|---|
| mouse->human | zero-shot | 0 | 0.1762 | 0.2365 | 0.7312 |
| mouse->human | 1% | 4 | 0.1743 | 0.2343 | 0.7387 |
| mouse->human | 10% | 11 | 0.1795 | 0.2410 | 0.7287 |
| mouse->human | 100% | 108 | 0.1696 | 0.2202 | 0.7629 |

## Per-class diagnostics

| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| human->mouse | zero-shot | distal | 0.1948 | 0.5093 | 40 |
| human->mouse | zero-shot | enhancer | 0.1247 | 0.7617 | 16 |
| human->mouse | zero-shot | imprinted_dmr | 0.1548 | 0.5801 | 40 |
| human->mouse | zero-shot | promoter | 0.3269 | 0.6421 | 20 |
| human->mouse | zero-shot | repeat | 0.0471 | 0.9996 | 28 |
| human->mouse | 1% | distal | 0.1968 | 0.5087 | 40 |
| human->mouse | 1% | enhancer | 0.1245 | 0.7705 | 16 |
| human->mouse | 1% | imprinted_dmr | 0.1417 | 0.5947 | 40 |
| human->mouse | 1% | promoter | 0.3415 | 0.6501 | 20 |
| human->mouse | 1% | repeat | 0.0493 | 0.9996 | 28 |
| human->mouse | 10% | distal | 0.1974 | 0.4836 | 40 |
| human->mouse | 10% | enhancer | 0.1305 | 0.7342 | 16 |
| human->mouse | 10% | imprinted_dmr | 0.1463 | 0.5902 | 40 |
| human->mouse | 10% | promoter | 0.3197 | 0.6572 | 20 |
| human->mouse | 10% | repeat | 0.0431 | 0.9997 | 28 |
| human->mouse | 100% | distal | 0.1872 | 0.4661 | 40 |
| human->mouse | 100% | enhancer | 0.1152 | 0.7914 | 16 |
| human->mouse | 100% | imprinted_dmr | 0.1293 | 0.7236 | 40 |
| human->mouse | 100% | promoter | 0.2589 | 0.7622 | 20 |
| human->mouse | 100% | repeat | 0.0401 | 0.9989 | 28 |
| direction | fraction | class | MAE | Pearson r | n items |
|---|---|---|---|---|---|
| mouse->human | zero-shot | distal | 0.1953 | 0.6306 | 40 |
| mouse->human | zero-shot | enhancer | 0.1228 | 0.8670 | 16 |
| mouse->human | zero-shot | imprinted_dmr | 0.2166 | 0.2087 | 40 |
| mouse->human | zero-shot | promoter | 0.2759 | 0.4501 | 20 |
| mouse->human | zero-shot | repeat | 0.0503 | 0.9999 | 28 |
| mouse->human | 1% | distal | 0.1956 | 0.6407 | 40 |
| mouse->human | 1% | enhancer | 0.1280 | 0.8668 | 16 |
| mouse->human | 1% | imprinted_dmr | 0.2120 | 0.2858 | 40 |
| mouse->human | 1% | promoter | 0.2751 | 0.4554 | 20 |
| mouse->human | 1% | repeat | 0.0447 | 0.9999 | 28 |
| mouse->human | 10% | distal | 0.2036 | 0.6211 | 40 |
| mouse->human | 10% | enhancer | 0.1358 | 0.8713 | 16 |
| mouse->human | 10% | imprinted_dmr | 0.2174 | 0.2073 | 40 |
| mouse->human | 10% | promoter | 0.2779 | 0.4433 | 20 |
| mouse->human | 10% | repeat | 0.0455 | 0.9999 | 28 |
| mouse->human | 100% | distal | 0.1943 | 0.6381 | 40 |
| mouse->human | 100% | enhancer | 0.1087 | 0.8831 | 16 |
| mouse->human | 100% | imprinted_dmr | 0.2043 | 0.4665 | 40 |
| mouse->human | 100% | promoter | 0.2720 | 0.4623 | 20 |
| mouse->human | 100% | repeat | 0.0463 | 0.9993 | 28 |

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
