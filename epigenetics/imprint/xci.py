"""X-chromosome inactivation classification (PIX-5246).

Combines three lines of evidence per female sample: allele-specific
XIST promoter methylation (methylated = active X), allele-specific
XIST expression (expressed = inactive X), and escape-gene expression
dosage (balanced = normal escape). The Xi assignment from methylation
and expression must agree; disagreements are reported unresolved
rather than guessed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from epigenetics.imprint.asm import AsmConfig, call_asm
from epigenetics.imprint.cohort import XciReadout

DEFAULT_EXPRESSION_MIN_TOTAL = 5
DEFAULT_ESCAPE_RATIO_TOLERANCE = 0.35
DEFAULT_SKEW_EXPR_FRACTION = 0.9  # Xi allele must carry >= this of XIST UMIs


class XciError(ValueError):
    pass


@dataclass(frozen=True)
class XciConfig:
    asm: AsmConfig = field(default_factory=AsmConfig)
    expression_min_total: int = DEFAULT_EXPRESSION_MIN_TOTAL
    escape_ratio_tolerance: float = DEFAULT_ESCAPE_RATIO_TOLERANCE
    skew_expr_fraction: float = DEFAULT_SKEW_EXPR_FRACTION


@dataclass(frozen=True)
class XciCall:
    """XCI classification for one sample."""

    status: str  # resolved | unresolved
    xi_allele: str | None  # "pat" | "mat" | None — the inactive X
    xi_from_methylation: str | None
    xi_from_expression: str | None
    evidence_consistent: bool
    escape_ratio: float
    reason: str = ""


def _xi_from_methylation(readout: XciReadout, cfg: XciConfig) -> str | None:
    """The methylated XIST-promoter allele is the ACTIVE X, so Xi is the other."""
    call = call_asm(readout.xist_pat_counts, readout.xist_mat_counts, cfg.asm)
    if call.status == "paternal_methylated":
        return "mat"
    if call.status == "maternal_methylated":
        return "pat"
    return None


def _xi_from_expression(readout: XciReadout, cfg: XciConfig) -> tuple[str | None, bool]:
    """XIST is expressed from Xi. Returns (xi_allele, is_ambiguous)."""
    total = readout.xist_expr_pat + readout.xist_expr_mat
    if total < cfg.expression_min_total:
        return None, False
    pat_frac = readout.xist_expr_pat / total
    if pat_frac >= cfg.skew_expr_fraction:
        return "pat", False
    if pat_frac <= 1 - cfg.skew_expr_fraction:
        return "mat", False
    # Expression split between alleles -> not cleanly monoallelic.
    return None, True


def _escape_dosage_ok(readout: XciReadout, cfg: XciConfig) -> bool:
    """Escape genes should be ~biallelic; |log2 ratio| beyond tolerance is suspicious."""
    ratio = readout.escape_expr_ratio
    if ratio <= 0:
        return False
    return abs(math.log2(ratio)) <= cfg.escape_ratio_tolerance


def classify_xci(readout: XciReadout, config: XciConfig | None = None) -> XciCall:
    cfg = config or XciConfig()

    xi_meth = _xi_from_methylation(readout, cfg)
    xi_expr, expr_ambiguous = _xi_from_expression(readout, cfg)

    if xi_meth is None and xi_expr is None:
        reason = "expression_ambiguous" if expr_ambiguous else "insufficient_evidence"
        return XciCall(
            status="unresolved",
            xi_allele=None,
            xi_from_methylation=xi_meth,
            xi_from_expression=xi_expr,
            evidence_consistent=False,
            escape_ratio=readout.escape_expr_ratio,
            reason=reason,
        )

    if xi_meth is not None and xi_expr is not None and xi_meth != xi_expr:
        # Methylation and expression disagree — do not guess.
        return XciCall(
            status="unresolved",
            xi_allele=None,
            xi_from_methylation=xi_meth,
            xi_from_expression=xi_expr,
            evidence_consistent=False,
            escape_ratio=readout.escape_expr_ratio,
            reason="methylation_expression_disagree",
        )

    xi = xi_meth if xi_meth is not None else xi_expr
    if not _escape_dosage_ok(readout, cfg):
        return XciCall(
            status="unresolved",
            xi_allele=xi,
            xi_from_methylation=xi_meth,
            xi_from_expression=xi_expr,
            evidence_consistent=True,
            escape_ratio=readout.escape_expr_ratio,
            reason="escape_dosage_anomalous",
        )
    return XciCall(
        status="resolved",
        xi_allele=xi,
        xi_from_methylation=xi_meth,
        xi_from_expression=xi_expr,
        evidence_consistent=True,
        escape_ratio=readout.escape_expr_ratio,
    )


def xci_summary(calls: list[tuple[XciReadout, XciCall]]) -> dict[str, float]:
    """Fraction of females with correct, consistent Xi assignment."""
    n = len(calls)
    if n == 0:
        return {"n": 0.0, "xi_accuracy": float("nan"), "unresolved_rate": float("nan")}
    resolved = [(r, c) for r, c in calls if c.status == "resolved"]
    correct = sum(1 for r, c in resolved if c.xi_allele == r.xi_allele)
    return {
        "n": float(n),
        "resolved": float(len(resolved)),
        "xi_accuracy": correct / len(resolved) if resolved else float("nan"),
        "unresolved_rate": 1 - len(resolved) / n,
    }
