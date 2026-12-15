"""Normalized methylation call record and coverage policy."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MethylCall:
    """One normalized per-site methylation call.

    ``context`` distinguishes CpG / CpH / other non-CpG cytosine contexts;
    ``"unknown"`` means the source file carried no context and none was
    supplied. ``strand`` is retained for provenance. Counts are raw reads.
    """

    chrom: str
    pos: int  # 1-based genomic position of the cytosine
    context: str  # "CpG" | "CpH" | "non_CpG"
    strand: str  # "+" | "-" | "."
    methylated: int
    unmethylated: int
    assay: str
    mod_code: str = ""  # source modification code ("" when the format has none)

    @property
    def total(self) -> int:
        return self.methylated + self.unmethylated

    @property
    def beta(self) -> float:
        t = self.total
        return self.methylated / t if t else float("nan")


# Minimum per-site coverage by assay. RRBS is not WGBS: RRBS sites are
# CpG-enriched but shallower, so the floor differs deliberately.
DEFAULT_MIN_COVERAGE = {
    "wgbs": 1,
    "rrbs": 5,
    "nanopore": 3,
}

VALID_CONTEXTS = {"CpG", "CpH", "non_CpG"}


def resolve_min_coverage(assay: str, overrides: dict[str, int] | None = None) -> int:
    """Return the minimum coverage floor for ``assay``.

    Raises ValueError for unknown assays so coverage policy can never be
    silently defaulted.
    """
    if overrides and assay in overrides:
        return overrides[assay]
    key = assay.lower()
    for k, v in DEFAULT_MIN_COVERAGE.items():
        if k.lower() == key:
            return v
    raise ValueError(
        f"unknown assay {assay!r}; coverage policy must be explicit. "
        f"known: {sorted({k.lower() for k in DEFAULT_MIN_COVERAGE})}"
    )


def calls_to_frame(calls: list[MethylCall]) -> pd.DataFrame:
    """Normalize calls to a DataFrame with one row per site+context+strand."""
    return pd.DataFrame(
        [
            {
                "chrom": c.chrom,
                "pos": c.pos,
                "context": c.context,
                "strand": c.strand,
                "methylated": c.methylated,
                "unmethylated": c.unmethylated,
                "assay": c.assay,
                "mod_code": c.mod_code,
            }
            for c in calls
        ]
    )
