"""DMR caller interface (PIX-5238).

Three external callers are part of the benchmark contract — DSS
(Standing et al. 2013), metilene (Jühling et al. 2016), and bsseq
(Hansen et al. 2012). They are R/Bioconductor tools; ``EXTERNAL_CALLERS``
documents their invocation contracts and ``available()`` reports
whether the binary exists on PATH. ``ReferenceCaller`` is a pure-Python
per-CpG test + region merger that runs anywhere and serves as the
harness's sanity baseline — a neural or fancy caller that cannot beat
it has learned nothing.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import stats

MIN_GROUP_N = 2


@dataclass
class CallerResult:
    """Output of one DMR caller on one contrast.

    ``site_scores``: features x 1 DataFrame of per-site scores where
    higher = more significant (used for AUPRC/AUC/FDR calibration).
    ``site_deltas``: features x 1 mean beta difference (group_b - group_a).
    ``regions``: called regions with columns chrom/start/end/score/n_sites.
    """

    caller: str
    site_scores: pd.DataFrame
    site_deltas: pd.DataFrame
    regions: pd.DataFrame = field(default_factory=pd.DataFrame)


class DMRCaller(Protocol):
    """Callable DMR detection contract."""

    name: str

    def call(
        self,
        beta_a: pd.DataFrame,
        beta_b: pd.DataFrame,
        features: pd.DataFrame,
        *,
        group_labels: pd.Series | None = None,
    ) -> CallerResult: ...


@dataclass(frozen=True)
class CallerOptions:
    """Thresholds for the reference caller."""

    alpha: float = 0.01
    min_delta: float = 0.10
    min_sites: int = 3
    max_gap_bp: int = 500
    use_m_values: bool = False


class ReferenceCaller:
    """Per-CpG Welch t-test between two groups + greedy region merging.

    Sites are called DMR when p < ``alpha`` and |mean delta| >=
    ``min_delta``; adjacent called sites merge into a region when the
    gap is <= ``max_gap_bp`` and the region reaches ``min_sites``.
    Region score = max per-site -log10(p).
    """

    name = "reference_ttest"

    def __init__(self, options: CallerOptions | None = None):
        self.options = options or CallerOptions()

    def call(
        self,
        beta_a: pd.DataFrame,
        beta_b: pd.DataFrame,
        features: pd.DataFrame,
        *,
        group_labels: pd.Series | None = None,
    ) -> CallerResult:
        del group_labels  # per-CpG test needs only the two matrices
        common = beta_a.index.intersection(beta_b.index)
        a = beta_a.loc[common].to_numpy(dtype=float)
        b = beta_b.loc[common].to_numpy(dtype=float)

        # vectorized Welch t-test per site (sites x samples matrices)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = np.nanmean(a, axis=1)
            mb = np.nanmean(b, axis=1)
            va = np.nanvar(a, axis=1, ddof=1)
            vb = np.nanvar(b, axis=1, ddof=1)
            na = np.sum(~np.isnan(a), axis=1)
            nb = np.sum(~np.isnan(b), axis=1)
            se2 = va / np.maximum(na, 1) + vb / np.maximum(nb, 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                t_stat = np.where(se2 > 0, (mb - ma) / np.sqrt(se2), 0.0)
        # Welch-Satterthwaite df
        with np.errstate(invalid="ignore", divide="ignore"):
            df = se2**2 / (
                (va / np.maximum(na, 1)) ** 2 / np.maximum(na - 1, 1)
                + (vb / np.maximum(nb, 1)) ** 2 / np.maximum(nb - 1, 1)
            )
        df = np.clip(np.nan_to_num(df, nan=1.0), 1.0, None)
        pvals = 2.0 * stats.t.sf(np.abs(t_stat), df)
        pvals = np.where((na >= MIN_GROUP_N) & (nb >= MIN_GROUP_N) & np.isfinite(pvals), pvals, 1.0)

        delta = pd.Series(mb - ma, index=common)
        scores = -np.log10(np.clip(pvals, 1e-300, 1.0))
        site_scores = pd.DataFrame({"score": scores}, index=common)
        site_deltas = pd.DataFrame({"delta": delta.to_numpy()}, index=common)

        regions = self._merge_regions(common, features, pvals, delta.to_numpy(), scores)
        return CallerResult(
            caller=self.name,
            site_scores=site_scores,
            site_deltas=site_deltas,
            regions=regions,
        )

    def _merge_regions(self, sites, features, pvals, deltas, scores) -> pd.DataFrame:
        opts = self.options
        chrom_col = "chrom" if "chrom" in features.columns else features.columns[0]
        pos_col = "pos" if "pos" in features.columns else features.columns[1]
        # align the feature table to site order via probe id
        if "probe_id" in features.columns:
            feat = features.set_index("probe_id").loc[sites]
        elif sites.isin(features.index).all():
            feat = features.loc[sites]
        else:
            raise ValueError("features table has no probe_id column and is not indexed by site")

        called = (pvals < opts.alpha) & (np.abs(deltas) >= opts.min_delta)
        rows = []
        chroms = feat[chrom_col].to_numpy()
        poss = feat[pos_col].to_numpy(dtype=float)
        i = 0
        n = len(sites)
        while i < n:
            if not called[i]:
                i += 1
                continue
            start = i
            last_pos = poss[i]
            j = i
            while (
                j + 1 < n and called[j + 1] and chroms[j + 1] == chroms[j] and poss[j + 1] - last_pos <= opts.max_gap_bp
            ):
                j += 1
                last_pos = poss[j]
            seg = slice(start, j + 1)
            if (j - start + 1) >= opts.min_sites:
                rows.append(
                    {
                        "chrom": chroms[start],
                        "start": int(np.min(poss[seg])),
                        "end": int(np.max(poss[seg])),
                        "score": float(np.max(scores[seg])),
                        "n_sites": int(j - start + 1),
                    }
                )
            i = j + 1
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class ExternalCallerSpec:
    """Invocation contract for an external DMR caller binary."""

    name: str
    binary: str
    description: str
    command_template: str
    docs: str

    def available(self) -> bool:
        return shutil.which(self.binary) is not None


EXTERNAL_CALLERS: dict[str, ExternalCallerSpec] = {
    "dss": ExternalCallerSpec(
        name="dss",
        binary="dss",
        description="DSS: Detection of Differentially Methylated Regions using smoothing (R/Bioconductor)",
        command_template="Rscript run_dss.R <beta_matrix> <sample_sheet> <out_prefix>",
        docs="https://bioconductor.org/packages/DSS/",
    ),
    "metilene": ExternalCallerSpec(
        name="metilene",
        binary="metilene",
        description="metilene: fast bisulfite DMR caller (Jühling et al. 2016)",
        command_template="metilene <input.bed> -a <group_a.bed> -b <group_b.bed> -o <out.txt>",
        docs="https://www.bioinf.uni-leipzig.de/Software/metilene/",
    ),
    "bsseq": ExternalCallerSpec(
        name="bsseq",
        binary="Rscript",
        description="bsseq BSmooth DMR detection (Hansen et al. 2012, R/Bioconductor)",
        command_template="Rscript run_bsseq.R <bismark_dir> <out_prefix>",
        docs="https://bioconductor.org/packages/bsseq/",
    ),
}
