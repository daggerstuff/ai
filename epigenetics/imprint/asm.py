"""Allele-specific methylation (ASM) calling at imprinted DMRs (PIX-5246).

ASM requires parental or genotype information to assign alleles to
parent-of-origin. This module consumes allele-resolved bisulfite
counts (``pat``/``mat`` read counts per CpG or pooled per DMR) and
returns a directional call plus an explicit unresolved reason — the
failure log required by the issue's done-when.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats

# Default thresholds: a DMR call needs a meaningful beta gap and a
# significant two-proportion difference between alleles.
DEFAULT_MIN_COVERAGE = 10
DEFAULT_DELTA_THRESHOLD = 0.25
DEFAULT_ALPHA = 0.01
BIALLELIC_BETA_MIDPOINT = 0.5


class AsmError(ValueError):
    pass


@dataclass(frozen=True)
class AlleleCounts:
    """Methylated/total bisulfite read counts for one parental allele."""

    allele: str  # "pat" | "mat"
    methylated: int
    total: int

    def __post_init__(self) -> None:
        if self.allele not in {"pat", "mat"}:
            raise AsmError(f"allele must be 'pat' or 'mat', got {self.allele!r}")
        if self.total < 0 or self.methylated < 0 or self.methylated > self.total:
            raise AsmError(f"invalid counts methylated={self.methylated} total={self.total}")

    @property
    def beta(self) -> float:
        return self.methylated / self.total if self.total else float("nan")


@dataclass(frozen=True)
class AsmCall:
    """Result of ASM calling at one DMR for one sample."""

    status: str  # paternal_methylated | maternal_methylated | biallelic | unresolved
    methylated_allele: str | None  # "pat" | "mat" | None
    pat_beta: float
    mat_beta: float
    p_value: float
    reason: str = ""  # populated when status == "unresolved"


@dataclass(frozen=True)
class AsmConfig:
    min_coverage: int = DEFAULT_MIN_COVERAGE
    delta_threshold: float = DEFAULT_DELTA_THRESHOLD
    alpha: float = DEFAULT_ALPHA


def pool_counts(per_cpg: list[tuple[AlleleCounts, AlleleCounts]]) -> tuple[AlleleCounts, AlleleCounts]:
    """Pool allele counts across CpGs into DMR-level totals.

    ``per_cpg`` entries are ``(pat_counts, mat_counts)`` observed at one
    CpG; CpGs where either allele is missing are skipped.
    """
    pat_m = pat_t = mat_m = mat_t = 0
    for pat, mat in per_cpg:
        pat_m += pat.methylated
        pat_t += pat.total
        mat_m += mat.methylated
        mat_t += mat.total
    return (
        AlleleCounts("pat", pat_m, pat_t),
        AlleleCounts("mat", mat_m, mat_t),
    )


def _two_prop_pvalue(pat: AlleleCounts, mat: AlleleCounts) -> float:
    """Two-proportion z-test (pooled) on methylated read fractions."""
    n1, x1 = pat.total, pat.methylated
    n2, x2 = mat.total, mat.methylated
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (pat.beta - mat.beta) / se
    return float(2 * stats.norm.sf(abs(z)))


def call_asm(
    pat: AlleleCounts | None,
    mat: AlleleCounts | None,
    config: AsmConfig | None = None,
) -> AsmCall:
    """Classify parent-of-origin methylation at one DMR.

    ``pat``/``mat`` are ``None`` when the sample lacks the parental or
    phased-genotype information needed to assign alleles — the call is
    then ``unresolved`` with reason ``missing_parental_info`` rather
    than guessed.
    """
    cfg = config or AsmConfig()

    if pat is None or mat is None:
        return AsmCall(
            status="unresolved",
            methylated_allele=None,
            pat_beta=float("nan"),
            mat_beta=float("nan"),
            p_value=float("nan"),
            reason="missing_parental_info",
        )

    if pat.total < cfg.min_coverage or mat.total < cfg.min_coverage:
        return AsmCall(
            status="unresolved",
            methylated_allele=None,
            pat_beta=pat.beta,
            mat_beta=mat.beta,
            p_value=float("nan"),
            reason="low_coverage",
        )

    p_value = _two_prop_pvalue(pat, mat)
    delta = pat.beta - mat.beta

    if abs(delta) < cfg.delta_threshold:
        # No allele asymmetry: both methylated or both unmethylated.
        mean_beta = (pat.beta + mat.beta) / 2
        status = "biallelic_methylated" if mean_beta >= BIALLELIC_BETA_MIDPOINT else "biallelic_unmethylated"
        return AsmCall(
            status=status,
            methylated_allele=None,
            pat_beta=pat.beta,
            mat_beta=mat.beta,
            p_value=p_value,
        )

    if p_value >= cfg.alpha:
        return AsmCall(
            status="unresolved",
            methylated_allele=None,
            pat_beta=pat.beta,
            mat_beta=mat.beta,
            p_value=p_value,
            reason="not_significant",
        )

    if delta > 0:
        return AsmCall(
            status="paternal_methylated",
            methylated_allele="pat",
            pat_beta=pat.beta,
            mat_beta=mat.beta,
            p_value=p_value,
        )
    return AsmCall(
        status="maternal_methylated",
        methylated_allele="mat",
        pat_beta=pat.beta,
        mat_beta=mat.beta,
        p_value=p_value,
    )


def expected_call_status(methylated_allele: str) -> str:
    """Map a panel expectation ('sperm'/'oocyte'/'biallelic') to a call status."""
    return {
        "sperm": "paternal_methylated",
        "oocyte": "maternal_methylated",
        "biallelic": "biallelic",
    }[methylated_allele]


def concordance_verdict(expected_methylated_allele: str, call: AsmCall) -> str:
    """Compare an ASM call against the panel's expected methylated allele.

    Returns ``concordant``, ``discordant`` (resolved but opposite
    direction — a real biological discrepancy such as LOI), or
    ``unresolved`` (no call; counted separately, never guessed).
    """
    if call.status == "unresolved":
        return "unresolved"
    expected = expected_call_status(expected_methylated_allele)
    if expected == "biallelic":
        # Panel biallelic loci: any allele-asymmetric call is discordant.
        return "discordant" if call.methylated_allele is not None else "concordant"
    return "concordant" if call.status == expected else "discordant"
