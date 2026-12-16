"""Concordance evaluation against the canonical imprinted-locus panel.

Runs ASM calling over a cohort and produces the per-locus concordance
table plus the failure log required by PIX-5246: unresolved loci are
counted by reason and never guessed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from epigenetics.imprint.asm import AsmCall, AsmConfig, call_asm, concordance_verdict
from epigenetics.imprint.cohort import AsmCohort, LocusReadout
from epigenetics.imprint.panel import Panel
from epigenetics.imprint.xci import XciConfig, classify_xci, xci_summary


@dataclass(frozen=True)
class LocusConcordance:
    """Per-locus concordance against panel expectations."""

    locus_id: str
    domain: str
    expected_methylated_allele: str
    n_samples: int
    n_concordant: int
    n_discordant: int
    n_unresolved: int
    unresolved_reasons: dict[str, int]
    discordant_samples: tuple[str, ...]

    @property
    def concordance_rate(self) -> float:
        resolved = self.n_concordant + self.n_discordant
        return self.n_concordant / resolved if resolved else float("nan")


@dataclass
class ConcordanceReport:
    loci: list[LocusConcordance]
    xci_calls: list[tuple]
    xci: dict[str, float]
    failure_log: list[dict] = field(default_factory=list)

    @property
    def overall_concordance(self) -> float:
        conc = sum(lc.n_concordant for lc in self.loci)
        disc = sum(lc.n_discordant for lc in self.loci)
        return conc / (conc + disc) if (conc + disc) else float("nan")

    @property
    def unresolved_rate(self) -> float:
        unres = sum(lc.n_unresolved for lc in self.loci)
        total = sum(lc.n_samples for lc in self.loci)
        return unres / total if total else float("nan")


def evaluate_asm(
    cohort: AsmCohort,
    asm_config: AsmConfig | None = None,
) -> list[tuple[LocusReadout, AsmCall]]:
    """Call ASM for every readout in the cohort."""
    cfg = asm_config or AsmConfig()
    return [(r, call_asm(r.pat, r.mat, cfg)) for r in cohort.readouts]


def locus_concordance(
    panel: Panel,
    calls: list[tuple[LocusReadout, AsmCall]],
) -> list[LocusConcordance]:
    by_locus: dict[str, list[tuple[LocusReadout, AsmCall]]] = {}
    for readout, call in calls:
        by_locus.setdefault(readout.locus_id, []).append((readout, call))

    out = []
    for locus in panel.loci:
        rows = by_locus.get(locus.locus_id, [])
        n_conc = n_disc = n_unres = 0
        reasons: Counter[str] = Counter()
        discordant: list[str] = []
        for readout, call in rows:
            verdict = concordance_verdict(locus.methylated_allele, call)
            if verdict == "concordant":
                n_conc += 1
            elif verdict == "discordant":
                n_disc += 1
                discordant.append(readout.sample_id)
            else:
                n_unres += 1
                reasons[call.reason or "unknown"] += 1
        out.append(
            LocusConcordance(
                locus_id=locus.locus_id,
                domain=locus.domain,
                expected_methylated_allele=locus.methylated_allele,
                n_samples=len(rows),
                n_concordant=n_conc,
                n_discordant=n_disc,
                n_unresolved=n_unres,
                unresolved_reasons=dict(reasons),
                discordant_samples=tuple(discordant),
            )
        )
    return out


def build_failure_log(loci: list[LocusConcordance]) -> list[dict]:
    """Failure log: loci with unresolved calls or discordance, with reasons."""
    log = []
    for loc in loci:
        if loc.n_unresolved or loc.n_discordant:
            log.append(
                {
                    "locus_id": loc.locus_id,
                    "domain": loc.domain,
                    "n_unresolved": loc.n_unresolved,
                    "unresolved_reasons": loc.unresolved_reasons,
                    "n_discordant": loc.n_discordant,
                    "discordant_samples": list(loc.discordant_samples),
                }
            )
    return log


def evaluate_cohort(
    cohort: AsmCohort,
    asm_config: AsmConfig | None = None,
    xci_config: XciConfig | None = None,
) -> ConcordanceReport:
    calls = evaluate_asm(cohort, asm_config)
    loci = locus_concordance(cohort.panel, calls)
    xci_calls = [(r, classify_xci(r, xci_config)) for r in cohort.xci]
    return ConcordanceReport(
        loci=loci,
        xci_calls=xci_calls,
        xci=xci_summary(xci_calls),
        failure_log=build_failure_log(loci),
    )
