"""Chromatin regulator registry for perturbation response (PIX-5244).

Real CRISPRi/a knockdown datasets (e.g. ENCODE/Roadmap perturbation
screens, single-cell Perturb-seq) are ops-gated downloads; this
registry encodes the *biological prior* each family carries so the
harness can be exercised end-to-end and so family-level claims in the
report map to named regulators.

``expected_sign`` is the direction of the methylation change expected
on susceptible loci after knockdown: -1 = hypomethylation (DNMT loss,
Polycomb loss at H3K27me3-marked loci), +1 = hypermethylation (TET
loss), ~0 = weak or context-dependent (HDAC/KAT, cohesin/CTCF act
primarily on accessibility/chromatin, not directly on 5mC).
"""

from __future__ import annotations

from dataclasses import dataclass

FAMILY_DNMT = "dnmt"
FAMILY_TET = "tet"
FAMILY_POLYCOMB = "polycomb"
FAMILY_HDAC_KAT = "hdac_kat"
FAMILY_COHESIN_CTCF = "cohesin_ctcf"

REGULATOR_FAMILIES = (
    FAMILY_DNMT,
    FAMILY_TET,
    FAMILY_POLYCOMB,
    FAMILY_HDAC_KAT,
    FAMILY_COHESIN_CTCF,
)


@dataclass(frozen=True)
class Regulator:
    """One chromatin regulator with its family-level response prior."""

    name: str
    family: str
    expected_sign: float  # -1..+1 direction of methylation change
    potency: float  # knockdown efficiency, 0..1
    context_dependent: bool = False
    compensation: float = 0.0  # 0..1 paralog compensation blunting the effect
    note: str = ""


REGULATORS: tuple[Regulator, ...] = (
    Regulator("DNMT1", FAMILY_DNMT, -1.0, 0.85, note="maintenance methyltransferase"),
    Regulator("DNMT3A", FAMILY_DNMT, -1.0, 0.8, compensation=0.4, note="de novo; 3B paralog compensates"),
    Regulator("DNMT3B", FAMILY_DNMT, -1.0, 0.8, compensation=0.4, note="de novo; 3A paralog compensates"),
    Regulator("TET1", FAMILY_TET, 1.0, 0.75, context_dependent=True, note="pluripotency-enriched"),
    Regulator("TET2", FAMILY_TET, 1.0, 0.8, note="broadly expressed"),
    Regulator("TET3", FAMILY_TET, 1.0, 0.7, context_dependent=True, note="developmentally restricted"),
    Regulator("EZH2", FAMILY_POLYCOMB, -0.6, 0.8, note="H3K27me3 writer; indirect 5mC effect"),
    Regulator("EED", FAMILY_POLYCOMB, -0.6, 0.75, note="PRC2 core; EZH2 destabilized on KD"),
    Regulator("SUZ12", FAMILY_POLYCOMB, -0.6, 0.75, note="PRC2 core"),
    Regulator("HDAC1", FAMILY_HDAC_KAT, 0.0, 0.8, context_dependent=True, note="acetylation, not 5mC directly"),
    Regulator("KAT2A", FAMILY_HDAC_KAT, 0.0, 0.75, context_dependent=True, note="acetyltransferase"),
    Regulator("CTCF", FAMILY_COHESIN_CTCF, 0.0, 0.85, note="insulator; accessibility not 5mC"),
    Regulator("RAD21", FAMILY_COHESIN_CTCF, 0.0, 0.8, note="cohesin subunit"),
)

_REG_BY_NAME = {r.name: r for r in REGULATORS}


def regulator(name: str) -> Regulator:
    """Look up a regulator by name."""
    return _REG_BY_NAME[name]


def regulators_in_family(family: str) -> list[Regulator]:
    """All registry regulators belonging to ``family``."""
    return [r for r in REGULATORS if r.family == family]


def family_prior(family: str) -> tuple[float, float]:
    """(mean expected_sign, mean potency) across a family's regulators."""
    regs = regulators_in_family(family)
    if not regs:
        raise KeyError(f"unknown family: {family}")
    return (
        sum(r.expected_sign for r in regs) / len(regs),
        sum(r.potency for r in regs) / len(regs),
    )
