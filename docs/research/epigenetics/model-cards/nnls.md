# Model card: NNLS cell-type deconvolution

- **Model:** `nnls`
- **Kind:** Constrained non-negative least squares
- **Code:** `epigenetics/deconv/methods.py`
- **Summary:** Per-sample NNLS of bulk beta onto a versioned cell-type reference panel, proportions normalised to the simplex.

## Intended use

- Research deconvolution of bulk methylation into cell-type proportions (PIX-5242)
- Reference method that the learned variant and stress tests are scored against

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Clinical cell-count estimation
- Tissues whose true composition is absent from the reference panel

## Training data

No fitted parameters. Reference panel is synthetic (synthetic_panel, panel_synthetic_v1) until Human Cell Atlas / reference-epigenome panels are downloaded (ops-gated).

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| nnls | deconvolution | synthetic_mixtures_v1 | 0 | mean_correlation=0.9994, per_celltype_rmse_mean=0.005542 | `5b98b73cff54` |

## Known failure modes

- Reference incompleteness: dropping a cell type inflates error on affected mixtures
- Collinear panel signatures produce unstable proportions
- Assumes bulk beta is a linear mixture of panel betas; breaks under extreme cell-state shift

## Fairness and privacy

Operates on aggregate methylation matrices; proportions are compositional, not identifying.

## Reproduction

```bash
uv run python -m epigenetics.scripts.deconv_demo
```

Verification: deconv_demo run on pix-5242 branch; NNLS mean_rmse ~0.005 on synthetic mixtures

## Citations

- Internal method (PIX-5242)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
