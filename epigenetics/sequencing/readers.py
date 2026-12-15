"""Readers for per-site methylation call files.

Supported inputs (all produce ``MethylCall`` records):

- Bismark coverage (``coverage2cytosine`` / ``*_cov.txt``):
  ``chrom  start  end  pct_methylated  methylated_count  unmethylated_count``
  — headerless. Bismark's coverage output collapses strands, so ``strand`` is
  ``.``; context is not in the file, so callers supply ``context_map`` or
  sites stay ``unknown`` (never silently CpG).

- modkit bedMethyl (nanopore, 18 columns):
  ``chrom  start  end  mod_code  score  strand  thick_start  thick_end
  color  valid_cov  pct_modified  n_modified  n_canonical  ...`` — ``start``
  is 0-based; we store ``pos = start + 1``. The modification code (``m``,
  ``h``, ...) names the base modification, not the sequence context, so
  context comes from ``context_map`` or stays ``unknown``.

- Generic normalized TSV via ``read_generic_calls``:
  ``chrom pos context strand methylated unmethylated`` (headered).

``caller``/``aligner`` provenance is recorded by ``SequencingIngestor``,
not here — readers only parse.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from epigenetics.sequencing.calls import VALID_CONTEXTS, MethylCall

ContextResolver = Callable[[str, int], str] | dict[tuple[str, int], str] | None

_MIN_CALL_COLS = 6
_MIN_BEDMETH_COLS = 13
_SKIP_PREFIXES = ("#", "chrom")


def _resolve_context(resolver: ContextResolver, chrom: str, pos: int) -> str:
    if resolver is None:
        return "unknown"
    ctx = resolver(chrom, pos) if callable(resolver) else resolver.get((chrom, pos), "unknown")
    return ctx if ctx in VALID_CONTEXTS | {"unknown"} else "non_CpG"


def _strand(s: str) -> str:
    s = s.strip()
    return s if s in {"+", "-"} else "."


def _iter_fields(path: Path) -> Iterable[list[str]]:
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith(_SKIP_PREFIXES):
            continue
        parts = line.split("\t")
        if len(parts) < _MIN_CALL_COLS:
            parts = line.split()
        if len(parts) >= _MIN_CALL_COLS:
            yield parts


def read_bismark_coverage(
    path: str | Path,
    *,
    assay: str,
    context_map: ContextResolver = None,
    chrom_prefix: str = "",
) -> list[MethylCall]:
    """Parse Bismark coverage: chrom start end pct nM nU.

    The percentage column is redundant with the counts and is ignored; the
    counts are read from their own columns so position and percentage never
    become methylation counts.
    """
    calls = []
    for parts in _iter_fields(Path(path)):
        chrom, pos_s, _end_s, _pct_s, m_s, u_s = parts[:6]
        chrom = chrom_prefix + chrom
        pos = int(pos_s)
        calls.append(
            MethylCall(
                chrom=chrom,
                pos=pos,
                context=_resolve_context(context_map, chrom, pos),
                strand=".",
                methylated=int(float(m_s)),
                unmethylated=int(float(u_s)),
                assay=assay,
            )
        )
    return calls


def read_modkit_bedmethyl(
    path: str | Path,
    *,
    assay: str = "nanopore",
    context_map: ContextResolver = None,
    chrom_prefix: str = "",
    mod_codes: Iterable[str] | None = None,
) -> list[MethylCall]:
    """Parse modkit bedMethyl output (18-column specification).

    Columns: chrom, start, end, mod_code, score, strand, thick_start,
    thick_end, color, valid_cov, pct_modified, n_modified, n_canonical, ...
    The modification code names the modified base, so it cannot decide CpG
    vs CpH: context comes from ``context_map`` or stays ``unknown``. It is
    preserved on every call; pass ``mod_codes`` (e.g. ``{"m"}``) to keep only
    the modifications being ingested.
    """
    allowed = set(mod_codes) if mod_codes is not None else None
    calls = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith(_SKIP_PREFIXES):
            continue
        parts = line.split("\t")
        if len(parts) < _MIN_BEDMETH_COLS:
            continue
        mod_code = parts[3].strip()
        if allowed is not None and mod_code not in allowed:
            continue
        chrom = chrom_prefix + parts[0]
        pos = int(parts[1]) + 1  # bedMethyl is 0-based half-open
        calls.append(
            MethylCall(
                chrom=chrom,
                pos=pos,
                context=_resolve_context(context_map, chrom, pos),
                strand=_strand(parts[5]),
                methylated=int(float(parts[11])),
                unmethylated=int(float(parts[12])),
                assay=assay,
                mod_code=mod_code,
            )
        )
    return calls


def read_generic_calls(
    path: str | Path,
    *,
    assay: str,
    context_map: ContextResolver = None,
) -> list[MethylCall]:
    """Parse a normalized TSV: chrom pos context strand nM nU (headered)."""
    df = pd.read_csv(path, sep="\t")
    required = {"chrom", "pos", "context", "strand", "methylated", "unmethylated"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    calls = []
    for row in df.itertuples(index=False):
        r = row._asdict()
        ctx = str(r["context"])
        if ctx == "unknown":
            ctx = _resolve_context(context_map, str(r["chrom"]), int(r["pos"]))
        if ctx not in VALID_CONTEXTS | {"unknown"}:
            ctx = "non_CpG"
        calls.append(
            MethylCall(
                chrom=str(r["chrom"]),
                pos=int(r["pos"]),
                context=ctx,
                strand=_strand(str(r["strand"])),
                methylated=int(r["methylated"]),
                unmethylated=int(r["unmethylated"]),
                assay=assay,
            )
        )
    return calls


def iter_calls(paths: Iterable[str | Path], reader, **kwargs) -> list[MethylCall]:
    """Concatenate calls across files with one reader."""
    out: list[MethylCall] = []
    for p in paths:
        out.extend(reader(p, **kwargs))
    return out
