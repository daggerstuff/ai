"""Genome-build registry: per-dataset source build + liftover provenance.

``epigenetics/registry/genome_builds.yaml`` records, for every catalogued
dataset, the species, declared source build(s), target build, and the
chain file + version used for liftover. ``validate_catalog`` cross-checks
the registry against ``dataset_catalog.yaml`` so no dataset is used
without a recorded build (PIX-5232 done-when).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from epigenetics.liftover.policy import TARGET_BUILDS, canonical_build, resolve_species

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "registry" / "genome_builds.yaml"
DEFAULT_CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "research" / "epigenetics" / "dataset_catalog.yaml"
)


class RegistryError(ValueError):
    pass


@dataclass
class ChainRef:
    """A versioned liftover chain file."""

    name: str  # e.g. hg19ToHg38
    version: str  # e.g. 2024-01-01 or UCSC release tag
    source: str = ""  # download URL or local path
    sha256: str = ""


@dataclass
class DatasetBuild:
    """Recorded build provenance for one catalogued dataset."""

    dataset_id: str
    species: list[str]
    source_builds: list[str]  # as declared in the catalog
    target_builds: dict[str, str] = field(default_factory=dict)  # species -> target
    liftover_chains: dict[str, ChainRef] = field(default_factory=dict)  # "src->tgt"
    notes: str = ""

    def requires_liftover(self, species: str, source_build: str) -> bool:
        sp = resolve_species(species)
        return canonical_build(source_build) != TARGET_BUILDS[sp]


@dataclass
class BuildRegistry:
    chains: dict[str, ChainRef]
    datasets: dict[str, DatasetBuild]
    policy_version: str = "v1"

    def record_for(self, dataset_id: str) -> DatasetBuild:
        if dataset_id not in self.datasets:
            raise RegistryError(f"dataset {dataset_id!r} has no recorded genome build")
        return self.datasets[dataset_id]

    def liftover_chain(self, source_build: str, target_build: str) -> ChainRef | None:
        key = f"{canonical_build(source_build)}->{canonical_build(target_build)}"
        return self.chains.get(key)

    def validate_against_catalog(self, catalog_path: str | Path) -> list[str]:
        """Return list of problems: catalog datasets missing from registry."""
        path = Path(catalog_path)
        if not path.exists():
            return [f"catalog not found at {path} (skipped)"]
        problems: list[str] = []
        catalog = yaml.safe_load(path.read_text())
        records = catalog.get("datasets", catalog if isinstance(catalog, list) else [])
        for rec in records:
            rid = rec.get("id")
            if rid is None:
                continue
            if rid not in self.datasets:
                problems.append(f"catalog dataset {rid!r} missing from build registry")
                continue
            gb = str(rec.get("genome_build", ""))
            if not gb:
                problems.append(f"catalog dataset {rid!r} declares no genome_build")
        return problems


def _parse_chain_ref(raw: dict) -> ChainRef:
    return ChainRef(
        name=raw["name"],
        version=raw["version"],
        source=raw.get("source", ""),
        sha256=raw.get("sha256", ""),
    )


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> BuildRegistry:
    raw = yaml.safe_load(Path(path).read_text())
    chains = {k: _parse_chain_ref(v) for k, v in raw.get("chains", {}).items()}
    datasets: dict[str, DatasetBuild] = {}
    for did, rec in raw.get("datasets", {}).items():
        datasets[did] = DatasetBuild(
            dataset_id=did,
            species=list(rec.get("species", [])),
            source_builds=list(rec.get("source_builds", [])),
            target_builds=dict(rec.get("target_builds", {})),
            liftover_chains={k: _parse_chain_ref(v) for k, v in rec.get("liftover_chains", {}).items()},
            notes=rec.get("notes", ""),
        )
    return BuildRegistry(
        chains=chains,
        datasets=datasets,
        policy_version=raw.get("policy_version", "v1"),
    )
