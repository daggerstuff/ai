"""Cross-species sequence->methylation transfer (PIX-5241).

Modules:

- ``orthology``: synteny-aware mapping of sequence windows through UCSC
  ``.chain`` files (reuses ``epigenetics.liftover.chain``), with a
  coverage-based reliability call so windows in poorly aligned regions
  are flagged rather than silently transferred.
- ``regions``: promoter/enhancer/imprinted-DMR/repeat region classes
  used for per-class transfer diagnostics.
- ``cohort``: paired human/mouse synthetic cohorts with diverged
  orthologous sequence and class-dependent conservation of the
  sequence->beta mapping.
- ``transfer``: zero-shot and fine-tuning-fraction transfer experiments
  built on ``epigenetics.predict`` models and datasets.
"""
