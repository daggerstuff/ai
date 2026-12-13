"""Readers for per-site methylation call files.

Supported inputs (all produce ``MethylCall`` records):

- Bismark coverage (``bismark_methylation_report`` / ``*_cov.txt``):
  ``chrom  pos  strand  methylated_count  unmethylated_count`` — headerless,
  strand is ``+``/``-``/``.``; context is not in the file, so callers supply
  ``context_map`` or sites stay ``unknown`` (never silently CpG).

- BWA-meth calls (``bwameth.py`` methylation output): same column order as
  Bismark coverage — use ``read_bismark_coverage``.

- modkit bedMethyl (nanopore):
  ``chrom  start  end  pct_modified  mod_code  coverage  n_modified
  n_unmodified  ...`` — ``start`` is 0-based; we store ``pos = start + 1``.
  ``mod_code`` MM/ML maps to CpG context; CpHpG codes map to CpH; anything
  else is ``non_CpG``.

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

_MIN_CALL_COLS = 5
_MIN_BEDMETH_COLS = 8
_SKIP_PREFIXES = ("#", "chrom")

# modkit modification codes -> context
_MODKIT_CODES = {
    "MM": "CpG",
    "ML": "CpG",
    "ML-CpHpG": "CpH",
}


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
    """Parse Bismark/bwa-meth coverage: chrom pos strand nM nU."""
    calls = []
    for parts in _iter_fields(Path(path)):
        chrom, pos_s, strand, m_s, u_s = parts[:5]
        chrom = chrom_prefix + chrom
        pos = int(pos_s)
        calls.append(
            MethylCall(
                chrom=chrom,
                pos=pos,
                context=_resolve_context(context_map, chrom, pos),
                strand=_strand(strand),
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
    chrom_prefix: str = "",
) -> list[MethylCall]:
    """Parse modkit bedMethyl output.

    Columns: chrom, start, end, %modified, mod_code, coverage,
    n_modified, n_unmodified (additional trailing columns ignored).
    """
    calls = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith(_SKIP_PREFIXES):
            continue
        parts = line.split("\t")
        if len(parts) < _MIN_BEDMETH_COLS:
            continue
        chrom = chrom_prefix + parts[0]
        mod_code = parts[4].strip()
        calls.append(
            MethylCall(
                chrom=chrom,
                pos=int(parts[1]) + 1,  # bedMethyl is 0-based half-open
                context=_MODKIT_CODES.get(mod_code, "non_CpG"),
                strand=".",
                methylated=int(float(parts[6])),
                unmethylated=int(float(parts[7])),
                assay=assay,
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
