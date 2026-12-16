"""Canonical imprinted-locus panel loader (PIX-5246)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA_PATH = Path(__file__).resolve().parent / "data" / "imprinted_loci.yaml"


class PanelError(ValueError):
    pass


@dataclass(frozen=True)
class ImprintedLocus:
    """One canonical imprinted DMR with expected parent-of-origin status."""

    locus_id: str
    domain: str
    chrom: str
    dmr_start: int
    dmr_end: int
    genome_build: str
    genes: tuple[str, ...]
    imprinting: str
    methylated_allele: str  # "sperm" | "oocyte" | "biallelic"
    expression: dict[str, str]
    notes: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def length_bp(self) -> int:
        return self.dmr_end - self.dmr_start


@dataclass(frozen=True)
class XciPanel:
    """X-inactivation reference: XIST promoter window + escape genes."""

    chrom: str
    tss_start: int
    tss_end: int
    genome_build: str
    escape_genes: tuple[str, ...]
    notes: str = ""


@dataclass(frozen=True)
class Panel:
    loci: tuple[ImprintedLocus, ...]
    xci: XciPanel
    panel_id: str
    genome_build_default: str

    def locus(self, locus_id: str) -> ImprintedLocus:
        for loc in self.loci:
            if loc.locus_id == locus_id:
                return loc
        raise PanelError(f"unknown locus_id: {locus_id}")

    def by_domain(self, domain: str) -> list[ImprintedLocus]:
        return [loc for loc in self.loci if loc.domain == domain]


def _parse_locus(raw: dict) -> ImprintedLocus:
    return ImprintedLocus(
        locus_id=raw["locus_id"],
        domain=raw["domain"],
        chrom=raw["chrom"],
        dmr_start=int(raw["dmr_start"]),
        dmr_end=int(raw["dmr_end"]),
        genome_build=raw.get("genome_build", "hg19"),
        genes=tuple(raw.get("genes", ())),
        imprinting=raw.get("imprinting", "germline"),
        methylated_allele=raw["methylated_allele"],
        expression=dict(raw.get("expression", {})),
        notes=str(raw.get("notes", "")).strip(),
        aliases=tuple(raw.get("aliases", ())),
    )


def load_panel(path: str | Path | None = None) -> Panel:
    path = Path(path) if path else DATA_PATH
    doc = yaml.safe_load(path.read_text())
    if not doc or "loci" not in doc:
        raise PanelError(f"panel file missing 'loci': {path}")
    xci_raw = doc.get("xci", {})
    xist = xci_raw.get("xist", {})
    panel = Panel(
        loci=tuple(_parse_locus(r) for r in doc["loci"]),
        xci=XciPanel(
            chrom=xist.get("chrom", "chrX"),
            tss_start=int(xist.get("tss_start", 0)),
            tss_end=int(xist.get("tss_end", 0)),
            genome_build=xci_raw.get("genome_build", "hg19"),
            escape_genes=tuple(xci_raw.get("escape_genes", ())),
            notes=str(xci_raw.get("notes", "")).strip(),
        ),
        panel_id=str(doc.get("panel_id", "imprinted_loci")),
        genome_build_default=str(doc.get("genome_build_default", "hg19")),
    )
    _validate(panel)
    return panel


def _validate(panel: Panel) -> None:
    seen: set[str] = set()
    for loc in panel.loci:
        if loc.locus_id in seen:
            raise PanelError(f"duplicate locus_id: {loc.locus_id}")
        seen.add(loc.locus_id)
        if loc.dmr_end <= loc.dmr_start:
            raise PanelError(f"{loc.locus_id}: dmr_end <= dmr_start")
        if loc.methylated_allele not in {"sperm", "oocyte", "biallelic"}:
            raise PanelError(f"{loc.locus_id}: bad methylated_allele {loc.methylated_allele!r}")
