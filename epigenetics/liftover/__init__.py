"""Genome-build harmonization: coordinate policy, chain liftover, registry.

Policy (PIX-5232): one target build per species — GRCh38 for human,
GRCm39 for mouse. Every other build is lifted through a versioned UCSC
.chain file; the chain name/version and per-dataset source build are
recorded in ``epigenetics/registry/genome_builds.yaml``.
"""

from epigenetics.liftover.chain import Chain, ChainSet, LiftResult, lift_interval, parse_chains
from epigenetics.liftover.policy import (
    BUILD_ALIASES,
    TARGET_BUILDS,
    canonical_build,
    is_target_build,
    resolve_species,
)
from epigenetics.liftover.probes import (
    ProbeColumns,
    ProbeLiftPolicy,
    lift_probes,
)
from epigenetics.liftover.registry import BuildRegistry, load_registry

__all__ = [
    "BUILD_ALIASES",
    "TARGET_BUILDS",
    "BuildRegistry",
    "Chain",
    "ChainSet",
    "LiftResult",
    "ProbeColumns",
    "ProbeLiftPolicy",
    "canonical_build",
    "is_target_build",
    "lift_interval",
    "lift_probes",
    "load_registry",
    "parse_chains",
    "resolve_species",
]
