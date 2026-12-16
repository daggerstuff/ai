# Chromatin-regulator perturbation response (PIX-5244)

Synthetic perturbation cohort (`synthetic_perturb_v1`): 240
loci x 3 contexts x 2 reps
= 18720 observations, seed 0. Real CRISPRi/a screens are
ops-gated downloads (`dataset_catalog.yaml`); the cohort encodes a known
effect model with planted failure modes so leave-regulator-out has
ground truth.

Evaluation is **leave-regulator-out**: for each of the 13
registry regulators, the response MLP trains on every other regulator and
predicts the held-out regulator's delta-beta across all loci and contexts.
Features are locus attributes + context + *family-level* regulator prior;
regulator identity is excluded so the split tests family-rule
generalization, not memorization.

## Per-family results

| family | regulators | model MAE | sign acc | zero MAE | family-mean MAE | verdict |
|---|---|---|---|---|---|---|
| dnmt | 3 | 0.0308 | 0.984 | 0.0828 | 0.0406 | predictable |
| tet | 3 | 0.0311 | 0.963 | 0.0714 | 0.0361 | predictable |
| polycomb | 3 | 0.0261 | 0.890 | 0.0369 | 0.0277 | predictable |
| hdac_kat | 2 | 0.0710 | 0.489 | 0.0700 | 0.0703 | unpredictable |
| cohesin_ctcf | 2 | 0.0687 | 0.507 | 0.0678 | 0.0681 | unpredictable |

## Per-regulator results

| regulator | family | model MAE | sign acc | r | zero MAE | family-mean MAE |
|---|---|---|---|---|---|---|
| DNMT1 | dnmt | 0.0329 | 0.990 | 0.743 | 0.0990 | 0.0473 |
| DNMT3A | dnmt | 0.0300 | 0.977 | 0.685 | 0.0748 | 0.0371 |
| DNMT3B | dnmt | 0.0294 | 0.986 | 0.695 | 0.0745 | 0.0375 |
| TET1 | tet | 0.0291 | 0.965 | 0.677 | 0.0684 | 0.0346 |
| TET2 | tet | 0.0317 | 0.968 | 0.557 | 0.0720 | 0.0373 |
| TET3 | tet | 0.0325 | 0.955 | 0.721 | 0.0737 | 0.0364 |
| EZH2 | polycomb | 0.0261 | 0.885 | 0.374 | 0.0375 | 0.0277 |
| EED | polycomb | 0.0264 | 0.888 | 0.394 | 0.0380 | 0.0282 |
| SUZ12 | polycomb | 0.0259 | 0.896 | 0.363 | 0.0353 | 0.0271 |
| HDAC1 | hdac_kat | 0.0700 | 0.507 | 0.014 | 0.0699 | 0.0699 |
| KAT2A | hdac_kat | 0.0720 | 0.472 | -0.037 | 0.0702 | 0.0707 |
| CTCF | cohesin_ctcf | 0.0681 | 0.521 | -0.030 | 0.0679 | 0.0681 |
| RAD21 | cohesin_ctcf | 0.0693 | 0.494 | -0.026 | 0.0677 | 0.0681 |

## Interpretation

- **Predictable families** (dnmt, tet, polycomb): the model
  beats predicting no change and gets direction right on held-out
  regulators. These are the only families where directional claims are
  warranted.
- **Weak families** (none): real but modest signal —
  report magnitude cautiously, direction only where sign accuracy is high.
- **Unpredictable families** (hdac_kat, cohesin_ctcf): model
  is no better than predicting zero change. Their true effects in this
  cohort are context-random noise (HDAC/KAT and cohesin/CTCF act on
  accessibility/chromatin, not directly on 5mC) — **no causal or
  directional language should be used for these families**.
- The family-mean baseline is competitive with the MLP throughout:
  family sign + average magnitude captures most of the learnable
  signal; locus susceptibility conditioning adds a smaller increment.
  On real data this gap should widen with more loci and contexts.
- Planted failure modes exercised: context-dependent gain (TET1/TET3,
  HDAC/KAT), paralog compensation (DNMT3A/3B), and the two
  unpredictable families. Real-data equivalents — cell-type
  specificity, genetic compensation, indirect mechanisms — will be
  harder, not easier.
- These are synthetic-cohort numbers validating the harness and the
  honesty of the LRO protocol, not real perturbation predictability.
