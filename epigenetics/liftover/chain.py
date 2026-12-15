"""UCSC .chain file parsing and interval liftover.

.chain format (UCSC FAQ):

    chain score tName tSize tStrand tStart tEnd qName qSize qStrand qStart qEnd id
    size dt dq
    size dt dq
    <blank line>

``tStart``/``tEnd`` are 0-based half-open on the target plus strand.
``qStart``/``qEnd`` are on the query strand axis: plus-strand positions
when ``qStrand`` is ``+``, minus-strand (reverse-complement) positions
when ``-``. Blocks always advance the target in plus-strand order.

Liftover rule (explicit, per PIX-5232):
- interval fully inside one aligned block  -> ``mapped``
- interval spanning multiple blocks        -> ``split`` (one segment per block)
- interval overlapping no aligned block    -> ``dropped``
- multiple chains cover the interval       -> highest ``score`` wins;
  ``n_candidates`` reports how many were considered (ambiguity audit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


class ChainParseError(ValueError):
    pass


_CHAIN_HEADER_FIELDS = 13
_BLOCK_GAP_FIELDS = 3


@dataclass(frozen=True)
class ChainBlock:
    """One aligned block: ``size`` bases, then ``dt``/``dq`` gaps."""

    size: int
    dt: int
    dq: int


@dataclass(frozen=True)
class AlignedSegment:
    """Plus-strand coordinate span on both genomes for one block."""

    q_start: int
    q_end: int
    t_start: int
    t_end: int


@dataclass
class Chain:
    score: int
    t_name: str
    t_size: int
    t_strand: str
    t_start: int
    t_end: int
    q_name: str
    q_size: int
    q_strand: str
    q_start: int
    q_end: int
    chain_id: int
    blocks: list[ChainBlock] = field(default_factory=list)

    def segments(self) -> list[AlignedSegment]:
        """Expand blocks into plus-strand aligned segments.

        Both query and target coordinates are strand-relative in .chain
        files; '-' strand positions are measured from the
        reverse-complemented origin and are converted here to plus-strand
        spans. Query and target advance in the same plus-strand direction
        within a block when ``q_strand == t_strand``.
        """
        segs: list[AlignedSegment] = []
        q_cur = self.q_start
        t_cur = self.t_start
        for blk in self.blocks:
            size = blk.size
            # strand-relative file coords -> plus-strand spans. Per the
            # .chain spec, '-' strand coordinates are relative to the
            # reverse-complemented sequence, so plus = size - file_end.
            if self.q_strand == "+":
                q_lo, q_hi = q_cur, q_cur + size
            else:
                q_hi = self.q_size - q_cur
                q_lo = q_hi - size
            if self.t_strand == "+":
                t_lo, t_hi = t_cur, t_cur + size
            else:
                t_hi = self.t_size - t_cur
                t_lo = t_hi - size
            segs.append(
                AlignedSegment(
                    q_start=min(q_lo, q_hi),
                    q_end=max(q_lo, q_hi),
                    t_start=min(t_lo, t_hi),
                    t_end=max(t_lo, t_hi),
                )
            )
            q_cur += size + blk.dq
            t_cur += size + blk.dt
        return segs


def parse_chains(text: str) -> list[Chain]:
    """Parse a .chain file (possibly concatenated chains) into Chain objects."""
    chains: list[Chain] = []
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        parts = line.split()
        if parts[0] != "chain" or len(parts) != _CHAIN_HEADER_FIELDS:
            raise ChainParseError(f"bad chain header: {line!r}")
        (
            _kw,
            score,
            t_name,
            t_size,
            t_strand,
            t_start,
            t_end,
            q_name,
            q_size,
            q_strand,
            q_start,
            q_end,
            chain_id,
        ) = parts
        blocks: list[ChainBlock] = []
        while i < len(lines):
            blk = lines[i].strip()
            i += 1
            if not blk:
                break
            bparts = blk.split()
            # block lines are "size dt dq"; the final block of a chain
            # carries only "size" (dt/dq implicitly end the chain)
            if len(bparts) == 1:
                blocks.append(ChainBlock(int(bparts[0]), 0, 0))
                break
            if len(bparts) != _BLOCK_GAP_FIELDS:
                raise ChainParseError(f"bad chain block: {blk!r}")
            blocks.append(ChainBlock(*(int(x) for x in bparts)))
        if not blocks:
            raise ChainParseError(f"chain {chain_id} has no alignment blocks")
        chains.append(
            Chain(
                score=int(score),
                t_name=t_name,
                t_size=int(t_size),
                t_strand=t_strand,
                t_start=int(t_start),
                t_end=int(t_end),
                q_name=q_name,
                q_size=int(q_size),
                q_strand=q_strand,
                q_start=int(q_start),
                q_end=int(q_end),
                chain_id=int(chain_id),
                blocks=blocks,
            )
        )
    return chains


def load_chains(path: str | Path) -> list[Chain]:
    return parse_chains(Path(path).read_text())


@dataclass
class LiftResult:
    """Outcome of lifting one query interval."""

    status: str  # "mapped" | "split" | "dropped"
    segments: list[tuple[str, int, int]]  # (t_name, t_start, t_end), 0-based half-open
    chain_id: int | None
    n_candidates: int


class ChainSet:
    """Indexed set of chains for one lift direction (e.g. hg19->hg38)."""

    def __init__(self, chains: list[Chain]):
        self.chains = chains
        self._by_query: dict[str, list[Chain]] = {}
        self._segs: dict[int, list[AlignedSegment]] = {}
        for c in chains:
            self._by_query.setdefault(c.q_name, []).append(c)

    @classmethod
    def from_file(cls, path: str | Path) -> ChainSet:
        return cls(load_chains(path))

    def _segments(self, chain: Chain) -> list[AlignedSegment]:
        if chain.chain_id not in self._segs:
            self._segs[chain.chain_id] = chain.segments()
        return self._segs[chain.chain_id]

    @staticmethod
    def _map_position(seg: AlignedSegment, q_pos: int, same_dir: bool) -> int:
        """Map a plus-strand query position inside a segment to target."""
        q_lo = min(seg.q_start, seg.q_end)
        q_hi = max(seg.q_start, seg.q_end)
        frac = (q_pos - q_lo) / max(q_hi - q_lo, 1)
        t_lo = min(seg.t_start, seg.t_end)
        if same_dir:
            return round(t_lo + frac * (seg.t_end - seg.t_start))
        return round(seg.t_end - frac * (seg.t_end - seg.t_start))

    def lift_interval(self, q_name: str, q_start: int, q_end: int) -> LiftResult:
        """Lift a 0-based half-open query interval to target coordinates."""
        # user interval is plus-strand; chain q_start/q_end are on the
        # query strand axis, so convert for '-' strands before filtering
        candidates = []
        for c in self._by_query.get(q_name, []):
            if c.q_strand == "+":
                f_start, f_end = q_start, q_end
            else:
                f_start, f_end = c.q_size - q_end, c.q_size - q_start
            if c.q_start <= f_start and f_end <= c.q_end:
                candidates.append(c)
        if not candidates:
            return LiftResult("dropped", [], None, 0)
        # highest score wins; ties broken by larger chain_id for determinism
        best = max(candidates, key=lambda c: (c.score, c.chain_id))
        same_dir = best.q_strand == best.t_strand
        segs = self._segments(best)
        hits: list[tuple[int, int]] = []
        for seg in segs:
            lo = max(q_start, min(seg.q_start, seg.q_end))
            hi = min(q_end, max(seg.q_start, seg.q_end))
            if lo >= hi:
                continue
            t_a = self._map_position(seg, lo, same_dir)
            t_b = self._map_position(seg, hi, same_dir)
            hits.append((min(t_a, t_b), max(t_a, t_b)))
        # merge adjacent/overlapping target segments
        hits.sort()
        merged: list[tuple[int, int]] = []
        for lo, hi in hits:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        out = [(best.t_name, lo, hi) for lo, hi in merged]
        status = "dropped" if not out else ("split" if len(out) > 1 else "mapped")
        return LiftResult(status, out, best.chain_id, len(candidates))


def lift_interval(chains: ChainSet | list[Chain], q_name: str, q_start: int, q_end: int) -> LiftResult:
    """Convenience wrapper: accepts a ChainSet or raw chain list."""
    cs = chains if isinstance(chains, ChainSet) else ChainSet(chains)
    return cs.lift_interval(q_name, q_start, q_end)
