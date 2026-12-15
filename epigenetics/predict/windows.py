"""Window extraction and sequence featurization for CpG-level prediction.

A window is ``window_bp`` of sequence centered on a CpG site. The
sequence is one-hot encoded as a (4, L) float array in A,C,G,T order.
Each observed CpG carries its index within the window so the model can
emit a per-CpG beta prediction at exactly the observed sites rather
than every position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASES = "ACGT"
BASE_INDEX = {b: i for i, b in enumerate(BASES)}
COMPLEMENT = str.maketrans("ACGT", "TGCA")


_LUT = np.full(256, -1, dtype=np.int8)
for _i, _b in enumerate(BASES):
    _LUT[ord(_b)] = _i
    _LUT[ord(_b.lower())] = _i


def one_hot_encode(seq: str) -> np.ndarray:
    """Encode a DNA string to a (4, L) float32 array. N/other -> zeros."""
    codes = _LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    arr = np.zeros((4, len(codes)), dtype=np.float32)
    valid = codes >= 0
    arr[codes[valid], np.flatnonzero(valid)] = 1.0
    return arr


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def window_coordinates(center: int, *, window_bp: int, bounds: tuple[int, int]) -> tuple[int, int]:
    """0-based half-open [start, end) window of ~``window_bp`` around ``center``.

    Clamped to ``bounds``; callers should drop windows that hit the
    boundary rather than pad, since padded sequence is not real context.
    """
    half = window_bp // 2
    start = max(center - half, bounds[0])
    end = min(center + half + (window_bp % 2), bounds[1])
    return start, end


def slice_window(seq: str, window_start: int, window_end: int, seq_offset: int = 0) -> str:
    """Extract ``seq[window_start-seq_offset : window_end-seq_offset]``."""
    return seq[window_start - seq_offset : window_end - seq_offset]


@dataclass(frozen=True)
class WindowItem:
    """One CpG observation inside an extracted sequence window."""

    chrom: str
    cpg_offset: int  # genomic offset of the CpG dinucleotide start
    window_start: int  # genomic offset of seq[0]
    seq: str  # windowed sequence (already sliced)
    cpg_index: int  # index of the CpG start within seq
    target: float  # observed beta value
    weight: float = 1.0  # coverage weight; 0 masks the site out of the loss

    @property
    def length(self) -> int:
        return len(self.seq)


class CpGWindowDataset:
    """Materialized windows -> per-CpG predictions.

    ``items`` is the full observation list; ``indices`` optionally
    restricts to a subset (e.g. one split assignment). All items in a
    batch are expected to share window length — pad or bucket upstream.
    """

    def __init__(self, items: list[WindowItem], indices: np.ndarray | None = None) -> None:
        self.items = items
        self.indices = np.arange(len(items)) if indices is None else np.asarray(indices, dtype=np.int64)
        lengths = {items[i].length for i in self.indices}
        if len(lengths) > 1:
            raise ValueError(f"mixed window lengths {sorted(lengths)}; bucket or pad upstream")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[int(self.indices[idx])]
        return {
            "one_hot": one_hot_encode(it.seq),
            "cpg_index": np.int64(it.cpg_index),
            "target": np.float32(it.target),
            "weight": np.float32(it.weight),
            "chrom": it.chrom,
            "offset": np.int64(it.cpg_offset),
        }
