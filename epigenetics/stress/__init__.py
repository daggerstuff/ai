"""Stress-testing of epigenetic age clocks beyond reproduction (PIX-5243).

Reproducing a published clock proves the coefficients load; it does not
prove the clock measures ageing rather than tissue, batch, or cell
composition. This package provides the ablation machinery:

- ``controls`` — a composition-only control model (ridge on estimated
  cell proportions) and per-feature residualisation on covariates.
- ``calibration`` — decile calibration tables, error-by-age-bin tables,
  and the clock-vs-control verdict table.
"""

from epigenetics.stress.calibration import calibration_table, error_by_age_bins, error_by_group, verdict_rows
from epigenetics.stress.controls import CompositionControl, residualize_on_covariates, residualize_vector

__all__ = [
    "CompositionControl",
    "calibration_table",
    "error_by_age_bins",
    "error_by_group",
    "residualize_on_covariates",
    "residualize_vector",
    "verdict_rows",
]
