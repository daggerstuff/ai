# Cell-type deconvolution benchmark (PIX-5242)

Reference panel `synthetic_v1` (400 sites x
6 cell types, hash `32c168b4805c`),
versioned at `epigenetics/deconv/data/panel_synthetic_v1/panel.yaml`. Synthetic mixtures: Dirichlet
alpha=0.7, beta noise sd=0.02, 400 held-out mixtures.

## Held-out mixture accuracy

| method | mean RMSE | mean per-type correlation |
|---|---|---|
| nnls | 0.0055 | 0.999 |
| ridge_nnls | 0.0056 | 0.999 |
| learned_mlp | 0.0185 | 0.995 |

## Per-cell-type RMSE

| cell type | nnls | ridge_nnls | learned_mlp |
|---|---|---|---|
| ct0 | 0.0057 | 0.0057 | 0.0167 |
| ct1 | 0.0058 | 0.0058 | 0.0171 |
| ct2 | 0.0054 | 0.0055 | 0.0179 |
| ct3 | 0.0057 | 0.0058 | 0.0216 |
| ct4 | 0.0053 | 0.0055 | 0.0217 |
| ct5 | 0.0054 | 0.0055 | 0.0162 |

## Reference-incompleteness stress (drop one cell type)

### nnls

| dropped type | n affected | mean RMSE (reduced panel) |
|---|---|---|
| ct0 | 295 | 0.0472 |
| ct1 | 281 | 0.0471 |
| ct2 | 285 | 0.0466 |
| ct3 | 271 | 0.0448 |
| ct4 | 270 | 0.0456 |
| ct5 | 274 | 0.0493 |

### ridge_nnls

| dropped type | n affected | mean RMSE (reduced panel) |
|---|---|---|
| ct0 | 295 | 0.0472 |
| ct1 | 281 | 0.0471 |
| ct2 | 285 | 0.0466 |
| ct3 | 271 | 0.0448 |
| ct4 | 270 | 0.0456 |
| ct5 | 274 | 0.0493 |

### learned_mlp

| dropped type | n affected | mean RMSE (reduced panel) |
|---|---|---|
| ct0 | 295 | 0.0185 |
| ct1 | 281 | 0.0185 |
| ct2 | 285 | 0.0185 |
| ct3 | 271 | 0.0185 |
| ct4 | 270 | 0.0185 |
| ct5 | 274 | 0.0185 |

## Notes

- The panel is synthetic: real Human Cell Atlas / reference-epigenome
  panels are ops-gated downloads (`dataset_catalog.yaml`). The methods,
  evaluation, versioning, and stress-test machinery are panel-agnostic.
- `learned_mlp` trains on mixtures drawn from the same panel it
  deconvolves — appropriate for the synthetic regime; on real data it
  must be trained on mixtures from *sorted* references, not bulk.
