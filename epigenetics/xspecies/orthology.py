"""Synteny-aware orthologous window mapping via UCSC ``.chain`` files.

Wraps ``epigenetics.liftover.chain.ChainSet`` with the extra quantity
cross-species transfer needs: *how much* of a query window is actually
covered by alignment blocks. A window can lift to a single target
interval yet be mostly gap; ``coverage`` exposes that so callers can
flag unreliable transfers instead of treating every ``mapped`` result
as equally trustworthy.

Real hg38<->mm10 chain files are large ops-gated downloads; tests and
the demo use small synthetic chains in the same format.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from epigenetics.liftover.chain import Chain, ChainSet, load_chains

STATUS_MAPPED = "mapped"
STATUS_UNRELIABLE = "unreliable"
STATUS_UNMAPPED = "unmapped"


@dataclass(frozen=True)
class OrthologousWindow:
    """Result of mapping one source-species window to the target genome."""

    status: str  # "mapped" | "unreliable" | "unmapped"
    coverage: float  # fraction of the query window spanned by chain blocks
    target_chrom: str | None = None
    target_start: int | None = None  # 0-based half-open
    target_end: int | None = None
    chain_id: int | None = None
    n_candidates: int = 0


@dataclass(frozen=True)
class QueryInterval:
    """A 0-based half-open interval on the query (source) genome."""

    chrom: str
    start: int
    end: int


def _chain_query_coverage(chain: Chain, q_start: int, q_end: int) -> float:
    """Fraction of the plus-strand query interval covered by chain blocks.

    Chain segment coordinates are strand-relative on both axes, so for
    ``-`` strands the user interval is converted into the chain's query
    frame before overlap is measured (same convention as
    ``ChainSet.lift_interval``).
    """
    if chain.q_strand == "+":
        f_start, f_end = q_start, q_end
    else:
        f_start, f_end = chain.q_size - q_end, chain.q_size - q_start
    width = max(q_end - q_start, 1)
    covered = 0
    for seg in chain.segments():
        lo = max(f_start, min(seg.q_start, seg.q_end))
        hi = min(f_end, max(seg.q_start, seg.q_end))
        if hi > lo:
            covered += hi - lo
    return min(covered / width, 1.0)


def map_window(
    chain_set: ChainSet,
    chains: list[Chain],
    query: QueryInterval,
    *,
    min_coverage: float = 0.8,
) -> OrthologousWindow:
    """Map a query interval to target coordinates with a reliability call.

    ``mapped`` requires a single lifted segment *and* block coverage of
    at least ``min_coverage`` of the query window. Anything else that
    still lifts is ``unreliable``; nothing that lifts is ``unmapped``.
    """
    res = chain_set.lift_interval(query.chrom, query.start, query.end)
    if res.status == "dropped" or not res.segments:
        return OrthologousWindow(STATUS_UNMAPPED, 0.0, n_candidates=res.n_candidates)
    chain = next((c for c in chains if c.chain_id == res.chain_id), None)
    coverage = (
        _chain_query_coverage(chain, query.start, query.end)
        if chain is not None and chain.q_name == query.chrom
        else 0.0
    )
    t_chrom, t_start, t_end = res.segments[0]
    reliable = res.status == "mapped" and coverage >= min_coverage
    return OrthologousWindow(
        STATUS_MAPPED if reliable else STATUS_UNRELIABLE,
        coverage,
        target_chrom=t_chrom,
        target_start=t_start,
        target_end=t_end,
        chain_id=res.chain_id,
        n_candidates=res.n_candidates,
    )


def load_chain_set(path: str | Path) -> tuple[ChainSet, list[Chain]]:
    """Load a ``.chain`` file into the (ChainSet, raw chains) pair."""
    chains = load_chains(path)
    return ChainSet(chains), chains
