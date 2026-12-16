"""Chromatin-regulator perturbation response (PIX-5244).

Modules:

- ``regulators``: curated registry of chromatin regulators grouped by
  family, with expected methylation-response sign, knockdown potency,
  and failure-mode annotations (context dependence, paralog
  compensation).
- ``cohort``: synthetic perturbation cohort — baseline methylation per
  locus x context plus delta-beta responses generated from a known
  effect model so leave-regulator-out evaluation has ground truth.
- ``model``: locus+context+family featurization and a small MLP that
  predicts delta-beta. Deliberately excludes regulator identity so
  held-out regulators test family-level generalization.
- ``lro``: leave-regulator-out evaluation with sign accuracy, delta
  MAE, and correlation, plus zero-delta and family-mean baselines.
"""
