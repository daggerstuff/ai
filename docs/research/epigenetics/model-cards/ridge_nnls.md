# Model card: Regularised NNLS deconvolution (uniform prior)

- **Model:** `ridge_nnls`
- **Kind:** Augmented NNLS with L2 shrinkage toward uniform proportions
- **Code:** `epigenetics/deconv/methods.py`
- **Summary:** NNLS on the augmented system [X; sqrt(lam) I] with a uniform-prior pseudo-observation; stabilises estimates under incomplete references.

## Intended use

- Research deconvolution when the reference panel is suspected incomplete
- Comparison arm against plain NNLS in the deconvolution benchmark

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing

## Training data

Same panel provenance as nnls; lam=0.05 default, recorded per run.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| ridge_nnls | deconvolution | synthetic_mixtures_v1 | 0 | mean_correlation=0.9994, per_celltype_rmse_mean=0.005621 | `5b98b73cff54` |

## Known failure modes

- Shrinkage toward uniform biases proportions toward 1/K when the reference is uninformative
- Same reference-incompleteness caveat as NNLS

## Fairness and privacy

Aggregate methylation matrices only.

## Reproduction

```bash
uv run python -m epigenetics.scripts.deconv_demo
```

Verification: deconv_demo run on pix-5242 branch

## Citations

- Internal method (PIX-5242)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
