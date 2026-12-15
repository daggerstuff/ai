"""Per-sample and cohort QC for array methylation ingestion.

Checks implemented (PIX-5226):

- ``sex_check``: median beta on chrX vs chrY probe sets from the manifest.
- ``detection_p``: empirical detection p-value against negative-control
  probe intensities; a sample fails when >``max_fail_frac`` of probes have
  p > ``p_threshold``.
- ``sample_identity_check``: pairwise Pearson correlation of beta vectors;
  flags near-duplicate samples (possible sample swaps / duplicates).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class QcReport:
    sample_id: str
    sex_predicted: str | None = None
    sex_x_median: float | None = None
    sex_y_median: float | None = None
    detection_p_fail_fraction: float | None = None
    detection_p_failed: bool | None = None
    duplicate_of: str | None = None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "sex_predicted": self.sex_predicted,
            "sex_x_median": self.sex_x_median,
            "sex_y_median": self.sex_y_median,
            "detection_p_fail_fraction": self.detection_p_fail_fraction,
            "detection_p_failed": self.detection_p_failed,
            "duplicate_of": self.duplicate_of,
            "flags": list(self.flags),
        }


def sex_check(
    betas: pd.Series,
    annotation: pd.DataFrame,
    *,
    x_threshold: float = 0.5,
) -> tuple[str, float, float]:
    """Predict sex from median beta on chrX vs chrY probes.

    Returns ("female" | "male" | "unknown", x_median, y_median).

    Beta-only proxy (documented approximation — the gold-standard check uses
    mean raw intensity): chrY probes have essentially no signal in females,
    so their beta values collapse toward 0 / NaN; in males chrY beta tracks
    autosomal levels. We call "female" when the chrY median is below
    ``x_threshold`` while chrX is well-covered.
    """
    chr_map = annotation.set_index("probe_id")["chromosome"]
    chroms = betas.index.map(chr_map)
    x = betas[chroms == "chrX"].dropna()
    y = betas[chroms == "chrY"].dropna()
    min_x_probes = 10
    min_y_probes = 5
    if len(x) < min_x_probes or len(y) < min_y_probes:
        return "unknown", float("nan"), float("nan")
    x_med = float(x.median())
    y_med = float(y.median())
    if not (np.isfinite(x_med) and np.isfinite(y_med)):
        return "unknown", x_med, y_med
    # chrY probes have very low beta in females (no Y chromosome);
    # autosomal/chrX betas are ~0.5-0.8. Threshold is heuristic.
    if y_med < x_threshold:
        return "female", x_med, y_med
    return "male", x_med, y_med


def detection_p_values(intensities: np.ndarray, neg_control_intensities: np.ndarray) -> np.ndarray:
    """Empirical detection p-value: fraction of negative controls with
    intensity >= observed. Lower p = more confident detection.

    Non-finite intensities (a probe missing from either IDAT channel) are
    detection failures, not strong detections: ``searchsorted`` would sort
    NaN after every control and hand it the minimum possible p-value.
    """
    values = np.asarray(intensities, dtype=float)
    neg = np.sort(np.asarray(neg_control_intensities, dtype=float))
    n = len(neg)
    p = np.ones_like(values, dtype=float)
    if n == 0:
        return p
    finite = np.isfinite(values)
    idx = np.searchsorted(neg, values[finite], side="left")
    p[finite] = (n - idx + 1) / (n + 1)
    return p


def detection_qc(
    p_values: np.ndarray,
    *,
    p_threshold: float = 0.01,
    max_fail_frac: float = 0.01,
) -> tuple[float, bool]:
    """Return (fail_fraction, failed) under the standard filter."""
    fails = p_values > p_threshold
    frac = float(np.mean(fails))
    return frac, frac > max_fail_frac


def sample_identity_check(beta_matrix: pd.DataFrame, *, duplicate_corr: float = 0.999) -> dict[str, str | None]:
    """Flag near-duplicate samples via pairwise Pearson correlation of betas.

    ``beta_matrix`` is probe x sample (``assemble_cohort``'s layout), so the
    correlations are taken between its sample columns directly; transposing
    would correlate probes and allocate a probe x probe matrix.

    Returns {sample_id: duplicate_of_or_None}.
    """
    corr = beta_matrix.corr(method="pearson")
    result: dict[str, str | None] = {}
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        dup = None
        for b in cols[i + 1 :]:
            if corr.loc[a, b] >= duplicate_corr:
                dup = b
                break
        result[a] = dup
    return result
