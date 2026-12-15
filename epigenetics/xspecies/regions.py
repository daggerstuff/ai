"""Region classes for per-class transfer diagnostics.

Transfer fidelity is known to differ by genomic context: promoter and
enhancer sequence->methylation couplings are comparatively conserved,
while imprinted DMRs and repeat-associated chromatin are the first to
diverge. ``classify_region`` assigns one of four classes from
per-CpG attributes so evaluation can be stratified without re-deriving
biology at report time.
"""

from __future__ import annotations

from dataclasses import dataclass

REGION_PROMOTER = "promoter"
REGION_ENHANCER = "enhancer"
REGION_IMPRINTED = "imprinted_dmr"
REGION_REPEAT = "repeat"
REGION_DISTAL = "distal"

REGION_CLASSES = (
    REGION_PROMOTER,
    REGION_ENHANCER,
    REGION_IMPRINTED,
    REGION_REPEAT,
    REGION_DISTAL,
)

_DEFAULT_PROMOTER_BP = 2000
_DEFAULT_REPEAT_FRACTION = 0.55
_DEFAULT_ENHANCER_MIN_TSS = 2000
_DEFAULT_ENHANCER_MAX_TSS = 100_000


@dataclass(frozen=True)
class RegionAttributes:
    """Per-CpG attributes used for region classification."""

    tss_distance: int
    is_imprinted: bool = False
    repeat_fraction: float = 0.0
    is_enhancer: bool = False


def classify_region(
    attrs: RegionAttributes,
    *,
    promoter_bp: int = _DEFAULT_PROMOTER_BP,
    enhancer_min_tss: int = _DEFAULT_ENHANCER_MIN_TSS,
    enhancer_max_tss: int = _DEFAULT_ENHANCER_MAX_TSS,
    repeat_threshold: float = _DEFAULT_REPEAT_FRACTION,
) -> str:
    """Assign a region class from per-CpG attributes.

    Priority order reflects interpretability: imprinted status is
    experimentally annotated and trumps sequence-based calls; low-
    complexity repeat sequence trumps position-based classes; promoter
    vs distal is a TSS-distance cutoff; enhancer is an explicit flag
    (real callers supply chromatin-state annotations) falling back to
    a mid-range TSS-distance band when unflagged.
    """
    if attrs.is_imprinted:
        return REGION_IMPRINTED
    if attrs.repeat_fraction >= repeat_threshold:
        return REGION_REPEAT
    if attrs.tss_distance <= promoter_bp:
        return REGION_PROMOTER
    if attrs.is_enhancer or enhancer_min_tss <= attrs.tss_distance <= enhancer_max_tss:
        return REGION_ENHANCER
    return REGION_DISTAL
