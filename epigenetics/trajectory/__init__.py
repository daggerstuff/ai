"""Single-cell multi-omics developmental trajectories (PIX-5247).

Modules:

- ``pseudotime``: kNN graph -> diffusion-map pseudotime with an
  explicit root cell; documented simplification of DPT for tree-like
  1D manifolds.
- ``cohort``: synthetic multi-omics developmental cohort — cells along
  a known 1D trajectory with planted modality transition waves
  (accessibility -> methylation -> expression) plus landmark and
  housekeeping controls. Real scNMT-seq/organogenesis data is
  ops-gated per ``dataset_catalog.yaml``.
- ``multiomics``: per-feature transition detection along pseudotime
  (single-split fits) and bootstrap ordering of mark-level transition
  positions with uncertainty.
"""
