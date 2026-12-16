"""Tests for epigenetics.imprint (PIX-5246)."""

from __future__ import annotations

import pytest

from epigenetics.dmr.truth import load_truth_set
from epigenetics.imprint.asm import (
    AlleleCounts,
    AsmConfig,
    call_asm,
    concordance_verdict,
    pool_counts,
)
from epigenetics.imprint.cohort import AsmCohortConfig, XciReadout, generate
from epigenetics.imprint.concordance import evaluate_cohort
from epigenetics.imprint.panel import PanelError, load_panel
from epigenetics.imprint.xci import classify_xci, xci_summary


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def _counts(beta_pat: float, beta_mat: float, coverage: int = 40) -> tuple[AlleleCounts, AlleleCounts]:
    return (
        AlleleCounts("pat", int(beta_pat * coverage), coverage),
        AlleleCounts("mat", int(beta_mat * coverage), coverage),
    )


class TestPanel:
    def test_loads_canonical_loci(self, panel):
        ids = {loc.locus_id for loc in panel.loci}
        assert {"h19_igf2_ig_dmr", "mest_alt_tss_dmr", "peg3_tss_dmr"} <= ids
        assert any(lc.domain == "GNAS" for lc in panel.loci)
        assert any(lc.domain.startswith("SNRPN") for lc in panel.loci)

    def test_coordinates_match_dmr_truth_set(self, panel):
        """Panel DMR coords must agree with the curated imprinted-DMR truth set."""
        truth = load_truth_set("imprinted")
        truth_by_name = {r.name: r for r in truth.regions}
        checks = [
            ("h19_igf2_ig_dmr", "H19/IGF2:IG-DMR"),
            ("peg3_tss_dmr", "PEG3:TSS-DMR"),
            ("snrpn_int1_dmr1", "SNRPN:Int1-DMR1"),
            ("snrpn_alt_tss_dmr", "SNRPN:alt-TSS-DMR"),
        ]
        for locus_id, truth_name in checks:
            loc = panel.locus(locus_id)
            t = truth_by_name[truth_name]
            assert (loc.chrom, loc.dmr_start, loc.dmr_end) == (t.chrom, t.start, t.end)

    def test_methylated_allele_matches_truth_set(self, panel):
        truth = load_truth_set("imprinted")
        truth_by_name = {r.name: r for r in truth.regions}
        for locus_id, truth_name in [
            ("h19_igf2_ig_dmr", "H19/IGF2:IG-DMR"),
            ("peg3_tss_dmr", "PEG3:TSS-DMR"),
            ("snrpn_int1_dmr1", "SNRPN:Int1-DMR1"),
        ]:
            loc = panel.locus(locus_id)
            assert loc.methylated_allele == truth_by_name[truth_name].methylated_allele

    def test_duplicate_locus_rejected(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "loci:\n"
            "  - locus_id: a\n    domain: d\n    chrom: chr1\n    dmr_start: 1\n    dmr_end: 2\n"
            "    methylated_allele: sperm\n"
            "  - locus_id: a\n    domain: d\n    chrom: chr1\n    dmr_start: 1\n    dmr_end: 2\n"
            "    methylated_allele: oocyte\n"
            "xci: {xist: {chrom: chrX, tss_start: 1, tss_end: 2}}\n"
        )
        with pytest.raises(PanelError):
            load_panel(bad)


class TestAsm:
    def test_paternal_methylated_call(self):
        pat, mat = _counts(0.9, 0.05)
        call = call_asm(pat, mat)
        assert call.status == "paternal_methylated"
        assert call.methylated_allele == "pat"

    def test_maternal_methylated_call(self):
        pat, mat = _counts(0.05, 0.9)
        call = call_asm(pat, mat)
        assert call.status == "maternal_methylated"
        assert call.methylated_allele == "mat"

    def test_biallelic_methylated(self):
        pat, mat = _counts(0.8, 0.75)
        call = call_asm(pat, mat)
        assert call.status == "biallelic_methylated"
        assert call.methylated_allele is None

    def test_missing_parental_info_unresolved(self):
        call = call_asm(None, AlleleCounts("mat", 30, 40))
        assert call.status == "unresolved"
        assert call.reason == "missing_parental_info"

    def test_low_coverage_unresolved(self):
        pat, mat = _counts(0.9, 0.05, coverage=3)
        call = call_asm(pat, mat, AsmConfig(min_coverage=10))
        assert call.status == "unresolved"
        assert call.reason == "low_coverage"

    def test_pool_counts(self):
        pat, mat = pool_counts(
            [
                (AlleleCounts("pat", 8, 10), AlleleCounts("mat", 1, 10)),
                (AlleleCounts("pat", 9, 10), AlleleCounts("mat", 2, 10)),
            ]
        )
        assert (pat.methylated, pat.total) == (17, 20)
        assert (mat.methylated, mat.total) == (3, 20)

    def test_concordance_verdicts(self):
        pat, mat = _counts(0.9, 0.05)
        call = call_asm(pat, mat)
        assert concordance_verdict("sperm", call) == "concordant"
        assert concordance_verdict("oocyte", call) == "discordant"
        assert concordance_verdict("biallelic", call) == "discordant"
        unres = call_asm(None, None)
        assert concordance_verdict("sperm", unres) == "unresolved"


@pytest.fixture(scope="module")
def cohort_report(panel):
    cohort = generate(panel, AsmCohortConfig(seed=0, n_samples=40))
    return cohort, evaluate_cohort(cohort)


class TestCohortAndConcordance:
    def test_cohort_generates_all_loci(self, cohort_report):
        cohort, _ = cohort_report
        assert len(cohort.readouts) == len(cohort.samples) * len(cohort.panel.loci)
        assert len(cohort.xci) > 0  # female samples present

    def test_high_concordance_on_resolved_loci(self, cohort_report):
        _, rep = cohort_report
        resolved = [lc for lc in rep.loci if lc.n_concordant + lc.n_discordant > 0]
        assert resolved, "expected some resolved calls"
        rates = [lc.concordance_rate for lc in resolved]
        assert min(rates) > 0.8  # planted anomalies are a minority

    def test_unresolved_documented_not_guessed(self, cohort_report):
        _, rep = cohort_report
        # missing-parental + low-coverage samples must surface in the log
        assert rep.unresolved_rate > 0
        assert rep.failure_log, "failure log must not be empty"
        reasons = set()
        for entry in rep.failure_log:
            reasons.update(entry["unresolved_reasons"])
        assert {"missing_parental_info", "low_coverage"} & reasons

    def test_loi_detected_as_discordant(self, cohort_report):
        cohort, rep = cohort_report
        loi_samples = {s.sample_id for s in cohort.samples if s.loi_loci}
        if not loi_samples:
            pytest.skip("no LOI planted at this seed")
        discordant = {sid for lc in rep.loci for sid in lc.discordant_samples}
        assert discordant & loi_samples

    def test_xci_resolves_for_females(self, cohort_report):
        _, rep = cohort_report
        assert rep.xci["resolved"] > 0
        assert rep.xci["xi_accuracy"] > 0.9


class TestXci:
    def test_classify_consistent_evidence(self):
        cohort_panel = load_panel()
        cohort = generate(cohort_panel, AsmCohortConfig(seed=1, n_samples=10))
        readout = cohort.xci[0]
        call = classify_xci(readout)
        assert call.status == "resolved"
        assert call.xi_allele == readout.xi_allele
        assert call.xi_from_methylation == call.xi_from_expression

    def test_methylation_expression_disagree_unresolved(self):
        # pat methylated (=> Xi=mat) but expression says Xi=pat
        r = XciReadout(
            sample_id="x",
            xi_allele="pat",
            xist_pat_counts=AlleleCounts("pat", 34, 40),
            xist_mat_counts=AlleleCounts("mat", 3, 40),
            xist_expr_pat=40,
            xist_expr_mat=1,
            escape_expr_ratio=1.0,
            skewed=False,
        )
        call = classify_xci(r)
        assert call.status == "unresolved"
        assert call.reason == "methylation_expression_disagree"

    def test_summary_handles_empty(self):
        s = xci_summary([])
        assert s["n"] == 0.0
