"""Pinned array manifests and probe annotation (450K / EPIC v1 / EPIC v2).

An ``ArrayManifest`` pins an assay to a specific annotation version so that
450K, EPIC v1 and EPIC v2 probes are never mixed silently. Probe annotation
is supplied as a TSV/CSV produced from the Illumina manifest by
``build_annotation`` — the canonical, versioned exclusion of cross-reactive
and SNP-overlapping probes lives in ``exclusions.py``.

Annotation file columns (output of ``build_annotation``)::

    probe_id          str   e.g. cg00000029
    design            str   "I" or "II"
    channel           str   "Grn" or "Red" (type I only; type II uses both)
    address_a         int   illumina address id
    address_b         int   illumina address id (type I only)
    chromosome        str   e.g. "chr1"
    position          int
    genome_build      str   e.g. "hg19" / "hg38"
    is_control        bool  optional, default False
    is_snp            bool  optional, default False
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Expected CpG locus counts per assay (approximate, for sanity checks).
EXPECTED_LOCUS_COUNTS = {
    "450k": 485_512,
    "epic_v1": 865_918,
    "epic_v2": 935_000,
}

REQUIRED_COLUMNS = {
    "probe_id",
    "design",
    "channel",
    "address_a",
    "address_b",
    "chromosome",
    "position",
    "genome_build",
}

_MANIFEST_AMBIGUITY_MARGIN = 0.1


class ManifestError(ValueError):
    pass


class MixedManifestError(ManifestError):
    """Raised when samples in one cohort resolve to different manifests."""


@dataclass(frozen=True)
class ArrayManifest:
    """A pinned assay/annotation pair."""

    key: str  # "450k" | "epic_v1" | "epic_v2"
    version: str  # annotation version string, e.g. "2023-09-11"
    genome_build: str  # "hg19" or "hg38"
    annotation_path: Path
    expected_loci: int = 0

    def load(self) -> pd.DataFrame:
        path = Path(self.annotation_path)
        if path.suffix in {".tsv", ".txt"}:
            df = pd.read_csv(path, sep="\t", dtype={"probe_id": str})
        else:
            df = pd.read_csv(path, dtype={"probe_id": str})
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ManifestError(f"{path}: annotation missing columns {sorted(missing)}")
        df["address_a"] = df["address_a"].astype("int64")
        df["address_b"] = df["address_b"].fillna(0).astype("int64")
        return df

    def address_set(self) -> set[int]:
        """All illumina address ids this manifest knows about."""
        df = self.load()
        addrs = set(df["address_a"]) | set(df.loc[df["design"] == "I", "address_b"])
        addrs.discard(0)
        return addrs

    def fingerprint(self) -> str:
        return f"{self.key}@{self.version}/{self.genome_build}"


def _normalize_chrom(value: str) -> str:
    """Return the ``chr``-prefixed label QC selects on (chrX, chrY, chr1)."""
    chrom = str(value).strip()
    if not chrom:
        return chrom
    if chrom.lower().startswith("chr"):
        return "chr" + chrom[3:]
    return "chr" + chrom


def build_annotation(
    manifest_rows: list[dict],
    *,
    genome_build: str,
    version: str,
    out_path: str | Path,
) -> Path:
    """Convert raw Illumina manifest rows to the pinned annotation TSV.

    ``manifest_rows`` carry Illumina column names: ``Name``,
    ``Infinium_Design_Type`` ("I"/"II" or 1/2), ``AddressA_ID``,
    ``AddressB_ID``, ``Color_Channel``, ``CHR``, ``MAPINFO`` (or
    ``chr``/``position`` aliases), ``is_control``/``is_snp`` optional.

    Channel/address resolution follows the minfi convention:

    - Type I: both addresses are read in the locus's single ``Color_Channel``;
      ``address_b`` reports the methylated signal, ``address_a`` unmethylated.
    - Type II: ``address_a`` reports methylated in the Green channel and
      unmethylated in the Red channel (channel column records "Both").
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in manifest_rows:
        design = str(r.get("Infinium_Design_Type", r.get("design", ""))).strip()
        design = {"1": "I", "2": "II", "I": "I", "II": "II"}.get(design, design)
        if design not in {"I", "II"}:
            raise ManifestError(f"{r.get('Name')}: bad Infinium_Design_Type {design!r}")
        addr_a = int(str(r["AddressA_ID"]).lstrip("0") or 0)
        addr_b_raw = r.get("AddressB_ID", "")
        addr_b = int(str(addr_b_raw).lstrip("0") or 0) if addr_b_raw not in ("", None) else 0
        color = str(r.get("Color_Channel", "")).strip()
        if design == "I":
            channel = {"Grn": "Grn", "Green": "Grn", "Red": "Red"}.get(color, color)
            if channel not in {"Grn", "Red"}:
                raise ManifestError(f"{r.get('Name')}: type I probe missing Color_Channel")
        else:
            channel = "Both"
        chr_ = r.get("CHR", r.get("chromosome", ""))
        pos = r.get("MAPINFO", r.get("position", 0))
        rows.append(
            {
                "probe_id": str(r.get("Name", r.get("probe_id", ""))),
                "design": design,
                "channel": channel,
                "address_a": addr_a,
                "address_b": addr_b,
                "chromosome": _normalize_chrom(chr_),
                "position": int(pos) if str(pos).lstrip("-").isdigit() else 0,
                "genome_build": genome_build,
                "annotation_version": version,
                "is_control": bool(r.get("is_control", False)),
                "is_snp": bool(r.get("is_snp", False)),
            }
        )
    fieldnames = list(rows[0].keys()) if rows else []
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return out


def detect_assay(
    illumina_ids: set[int],
    manifests: dict[str, ArrayManifest],
    *,
    min_overlap: float = 0.5,
) -> str:
    """Identify which manifest an IDAT pair belongs to by address overlap.

    Returns the manifest key. Raises ``ManifestError`` if no manifest reaches
    ``min_overlap`` of the IDAT ids, or if two manifests are ambiguous.
    """
    scores = {}
    for key, manifest in manifests.items():
        known = manifest.address_set()
        overlap = len(illumina_ids & known) / max(len(illumina_ids), 1)
        scores[key] = overlap
    best = max(scores, key=scores.get)
    if scores[best] < min_overlap:
        raise ManifestError(
            f"IDAT ids match no manifest above {min_overlap} (best {best}: {scores[best]:.3f}; all: {scores})"
        )
    runner_up = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0.0
    if scores[best] - runner_up < _MANIFEST_AMBIGUITY_MARGIN:
        raise ManifestError(f"ambiguous manifest match: {scores}")
    return best
