"""Coordinate policy: canonical build names, aliases, target builds.

One target build per species. Everything else is lifted via chain files
recorded in the build registry.
"""

from __future__ import annotations

# Canonical (UCSC-style) build names per species.
TARGET_BUILDS: dict[str, str] = {
    "human": "GRCh38",
    "mouse": "GRCm39",
}

# Alternate spellings seen in dataset metadata -> canonical build name.
BUILD_ALIASES: dict[str, str] = {
    # human
    "hg19": "GRCh37",
    "hg37": "GRCh37",
    "b37": "GRCh37",
    "grch37": "GRCh37",
    "hg38": "GRCh38",
    "b38": "GRCh38",
    "grch38": "GRCh38",
    "hg39": "GRCh39",
    "grch39": "GRCh39",
    # mouse
    "mm9": "GRCm37",
    "grcm37": "GRCm37",
    "mm10": "GRCm38",
    "grcm38": "GRCm38",
    "mm39": "GRCm39",
    "grcm39": "GRCm39",
}

_SPECIES_ALIASES = {
    "homo_sapiens": "human",
    "homo sapiens": "human",
    "human": "human",
    "mus_musculus": "mouse",
    "mus musculus": "mouse",
    "mouse": "mouse",
}


def canonical_build(build: str) -> str:
    """Normalize a build string (hg19, mm10, GRCh38...) to canonical form."""
    key = build.strip().lower()
    if key in BUILD_ALIASES:
        return BUILD_ALIASES[key]
    # already canonical or unknown: return title-normalized for GRCh/GRCm
    for canon in set(TARGET_BUILDS.values()) | set(BUILD_ALIASES.values()):
        if key == canon.lower():
            return canon
    raise ValueError(f"unrecognized genome build {build!r}")


def resolve_species(species: str) -> str:
    """Normalize species labels used across the catalog."""
    key = species.strip().lower()
    if key not in _SPECIES_ALIASES:
        raise ValueError(f"unrecognized species {species!r}")
    return _SPECIES_ALIASES[key]


def is_target_build(build: str) -> bool:
    """True if ``build`` is already the target build for its species.

    Requires knowing the species; callers should compare
    ``canonical_build(build)`` against ``TARGET_BUILDS[species]``.
    """
    canon = canonical_build(build)
    return canon in TARGET_BUILDS.values()
