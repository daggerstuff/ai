"""Differentially methylated region detection benchmarking (PIX-5238)."""

from epigenetics.dmr.callers import (
    EXTERNAL_CALLERS,
    CallerOptions,
    CallerResult,
    DMRCaller,
    ExternalCallerSpec,
    ReferenceCaller,
)
from epigenetics.dmr.evaluate import evaluate_result, label_sites
from epigenetics.dmr.truth import TruthRegion, TruthSet, list_truth_sets, load_truth_set, overlaps

__all__ = [
    "EXTERNAL_CALLERS",
    "CallerOptions",
    "CallerResult",
    "DMRCaller",
    "ExternalCallerSpec",
    "ReferenceCaller",
    "TruthRegion",
    "TruthSet",
    "evaluate_result",
    "label_sites",
    "list_truth_sets",
    "load_truth_set",
    "overlaps",
]
