# Model card: Learned MLP deconvolver (DeconvMLP)

- **Model:** `learned_mlp`
- **Kind:** Neural network (bulk beta -> proportions)
- **Code:** `epigenetics/deconv/learned.py`
- **Summary:** Small MLP trained on Dirichlet synthetic mixtures drawn from the reference panel; softmax outputs on the simplex.

## Intended use

- Research comparison arm: learned vs algebraic deconvolution
- Development fixture until sorted-reference training data is available

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Deployment: trained on mixtures simulated from the same panel it deconvolves - circular on real data unless retrained on sorted references

## Training data

Synthetic mixtures only (make_mixtures, Dirichlet alpha=1.0, beta noise 0.02). On real data it must be trained on mixtures from sorted references, not bulk.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|
| learned_mlp | deconvolution | synthetic_mixtures_v1 | 0 | mean_correlation=0.9947, per_celltype_rmse_mean=0.01853 | `5b98b73cff54` |

## Known failure modes

- Circularity: learns the panel's effective markers, so panel errors are learned, not corrected
- Worse RMSE than NNLS on low-noise synthetic mixtures
- NaN sites are mean-imputed; heavy dropout degrades silently

## Fairness and privacy

Aggregate methylation matrices only.

## Reproduction

```bash
uv run python -m epigenetics.scripts.deconv_demo
```

Verification: deconv_demo run on pix-5242 branch; learned_mlp mean_rmse ~0.019

## Citations

- Internal model (PIX-5242)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
