"""Curated DMR truth sets (PIX-5238)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA_DIR = Path(__file__).resolve().parent / "data"


class TruthSetError(ValueError):
    pass


@dataclass(frozen=True)
class TruthRegion:
    """One curated differentially methylated region."""

    name: str
    chrom: str
    start: int
    end: int
    source: str = ""
    methylated_allele: str = ""
    contrast: str = ""
    direction: str = ""
    approximate: bool = False
    cpgs: int | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    @property
    def length_bp(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class TruthSet:
    """A named collection of truth regions plus provenance."""

    set_id: str
    genome_build: str
    source: str
    regions: tuple[TruthRegion, ...]

    def for_chrom(self, chrom: str) -> list[TruthRegion]:
        return [r for r in self.regions if r.chrom == chrom]


_TRUTH_FILES = {
    "imprinted": "imprinted_dmrs.yaml",
    "tissue": "tissue_dmrs.yaml",
}

_CACHE: dict[str, TruthSet] = {}


def load_truth_set(kind: str, path: str | Path | None = None) -> TruthSet:
    """Load a curated truth set by kind (``imprinted`` or ``tissue``)."""
    if kind in _CACHE and path is None:
        return _CACHE[kind]
    if kind not in _TRUTH_FILES and path is None:
        raise TruthSetError(f"unknown truth set {kind!r}; expected one of {sorted(_TRUTH_FILES)}")
    filepath = Path(path) if path is not None else DATA_DIR / _TRUTH_FILES[kind]
    data = yaml.safe_load(filepath.read_text())
    regions = tuple(
        TruthRegion(
            name=str(d["name"]),
            chrom=str(d["chrom"]),
            start=int(d["start"]),
            end=int(d["end"]),
            source=data.get("source", ""),
            methylated_allele=str(d.get("methylated_allele", "")),
            contrast=str(d.get("contrast", "")),
            direction=str(d.get("direction", "")),
            approximate=bool(d.get("approximate", False)),
            cpgs=d.get("cpgs"),
            aliases=tuple(d.get("aliases", ())),
            notes=str(d.get("notes", "")),
        )
        for d in data["dmrs"]
    )
    ts = TruthSet(
        set_id=str(data["set_id"]),
        genome_build=str(data["genome_build"]),
        source=str(data.get("source", "")),
        regions=regions,
    )
    if path is None:
        _CACHE[kind] = ts
    return ts


def list_truth_sets() -> list[str]:
    return sorted(_TRUTH_FILES)


def overlaps(region: TruthRegion, chrom: str, start: int, end: int) -> bool:
    """Half-open interval overlap test."""
    return region.chrom == chrom and region.start < end and start < region.end
