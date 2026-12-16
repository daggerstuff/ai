"""Synthetic allele-specific methylation cohort (PIX-5246).

Generates per-sample, per-locus allele-resolved bisulfite counts with
known parent-of-origin truth plus planted failure modes (missing
parental info, low coverage, LOI) so concordance evaluation has
ground truth. Real ASM cohorts (parental trios, phased genomes) are
ops-gated per ``dataset_catalog.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epigenetics.imprint.asm import AlleleCounts
from epigenetics.imprint.panel import Panel

COHORT_LOI_SAMPLE_PROB = 0.5
SKEWED_XI_PAT_PROB = 0.8
FAIR_XI_PAT_PROB = 0.5


@dataclass(frozen=True)
class AsmCohortConfig:
    n_samples: int = 60
    n_cpgs_per_locus: int = 30
    mean_coverage: int = 30
    methylated_beta_mean: float = 0.85
    unmethylated_beta_mean: float = 0.08
    beta_sd: float = 0.08
    frac_missing_parental: float = 0.10
    frac_low_coverage: float = 0.10
    frac_loi: float = 0.05
    low_coverage_reads: int = 4
    female_fraction: float = 0.5
    skewed_xci_fraction: float = 0.25  # of females
    seed: int = 0


@dataclass(frozen=True)
class AsmSample:
    """One synthetic individual."""

    sample_id: str
    sex: str  # "XX" | "XY"
    has_parental_info: bool
    low_coverage: bool
    loi_loci: frozenset[str]  # locus_ids where imprinting is lost


@dataclass(frozen=True)
class LocusReadout:
    """Allele-resolved counts for one sample at one imprinted DMR."""

    sample_id: str
    locus_id: str
    pat: AlleleCounts | None
    mat: AlleleCounts | None
    truth_methylated_allele: str  # expected call's allele: "pat" | "mat" | None(biallelic)
    is_loi: bool = False


@dataclass(frozen=True)
class XciReadout:
    """X-inactivation evidence for one female sample."""

    sample_id: str
    xi_allele: str  # "pat" | "mat" — which X carries XIST
    xist_pat_counts: AlleleCounts
    xist_mat_counts: AlleleCounts
    xist_expr_pat: int
    xist_expr_mat: int
    escape_expr_ratio: float  # pat/mat expression ratio of escape genes (~1.0)
    skewed: bool


@dataclass
class AsmCohort:
    samples: list[AsmSample]
    readouts: list[LocusReadout]
    xci: list[XciReadout]
    panel: Panel
    config: AsmCohortConfig = field(default_factory=AsmCohortConfig)

    def readouts_for(self, locus_id: str) -> list[LocusReadout]:
        return [r for r in self.readouts if r.locus_id == locus_id]


def _beta(rng: np.random.Generator, mean: float, sd: float) -> float:
    b = np.clip(rng.normal(mean, sd), 0.01, 0.99)
    return float(b)


def _counts(rng: np.random.Generator, beta: float, coverage: int) -> tuple[int, int]:
    methylated = int(rng.binomial(coverage, beta))
    return methylated, coverage


def generate(panel: Panel, config: AsmCohortConfig | None = None) -> AsmCohort:
    cfg = config or AsmCohortConfig()
    rng = np.random.default_rng(cfg.seed)

    samples: list[AsmSample] = []
    for i in range(cfg.n_samples):
        sex = "XX" if rng.random() < cfg.female_fraction else "XY"
        has_info = rng.random() >= cfg.frac_missing_parental
        low_cov = rng.random() < cfg.frac_low_coverage
        # each sample loses imprinting at ~frac_loi loci (planted LOI)
        n_loi = max(1, round(cfg.frac_loi * len(panel.loci))) if rng.random() < COHORT_LOI_SAMPLE_PROB else 0
        loi_idx = set(rng.choice(len(panel.loci), size=min(n_loi, len(panel.loci)), replace=False).tolist())
        loi_loci = frozenset(panel.loci[j].locus_id for j in loi_idx)
        samples.append(
            AsmSample(
                sample_id=f"syn_{i:03d}",
                sex=sex,
                has_parental_info=has_info,
                low_coverage=low_cov,
                loi_loci=loi_loci,
            )
        )

    readouts: list[LocusReadout] = []
    for sample in samples:
        coverage = cfg.low_coverage_reads if sample.low_coverage else int(rng.poisson(cfg.mean_coverage))
        for locus in panel.loci:
            is_loi = locus.locus_id in sample.loi_loci
            if locus.methylated_allele == "biallelic":
                pat_beta = _beta(rng, 0.05, cfg.beta_sd)  # unmethylated control
                mat_beta = _beta(rng, 0.05, cfg.beta_sd)
                truth = None
            else:
                methylated_is_pat = locus.methylated_allele == "sperm"
                hi, lo = cfg.methylated_beta_mean, cfg.unmethylated_beta_mean
                if is_loi:
                    # LOI: both alleles adopt the methylated state
                    pat_beta = _beta(rng, hi, cfg.beta_sd)
                    mat_beta = _beta(rng, hi, cfg.beta_sd)
                elif methylated_is_pat:
                    pat_beta, mat_beta = _beta(rng, hi, cfg.beta_sd), _beta(rng, lo, cfg.beta_sd)
                else:
                    pat_beta, mat_beta = _beta(rng, lo, cfg.beta_sd), _beta(rng, hi, cfg.beta_sd)
                # truth is the panel-expected allele; LOI samples will
                # (correctly) come back discordant — that is the signal.
                truth = "pat" if methylated_is_pat else "mat"
            if sample.has_parental_info:
                pat_m, pat_t = _counts(rng, pat_beta, coverage)
                mat_m, mat_t = _counts(rng, mat_beta, coverage)
                pat_c, mat_c = AlleleCounts("pat", pat_m, pat_t), AlleleCounts("mat", mat_m, mat_t)
            else:
                pat_c = mat_c = None
            readouts.append(
                LocusReadout(
                    sample_id=sample.sample_id,
                    locus_id=locus.locus_id,
                    pat=pat_c,
                    mat=mat_c,
                    truth_methylated_allele=truth,
                    is_loi=is_loi,
                )
            )

    xci = _generate_xci(samples, cfg, rng)
    return AsmCohort(samples=samples, readouts=readouts, xci=xci, panel=panel, config=cfg)


def _generate_xci(
    samples: list[AsmSample],
    cfg: AsmCohortConfig,
    rng: np.random.Generator,
) -> list[XciReadout]:
    out: list[XciReadout] = []
    for sample in samples:
        if sample.sex != "XX":
            continue
        skewed = rng.random() < cfg.skewed_xci_fraction
        if skewed:
            xi_allele = "pat" if rng.random() < SKEWED_XI_PAT_PROB else "mat"
        else:
            xi_allele = "pat" if rng.random() < FAIR_XI_PAT_PROB else "mat"
        # XIST promoter: unmethylated on Xi (expressed), methylated on Xa
        if xi_allele == "pat":
            pat_m, pat_t = _counts(rng, 0.06, cfg.mean_coverage)
            mat_m, mat_t = _counts(rng, 0.85, cfg.mean_coverage)
            xist_pat_expr, xist_mat_expr = int(rng.poisson(40)), int(rng.poisson(1))
        else:
            pat_m, pat_t = _counts(rng, 0.85, cfg.mean_coverage)
            mat_m, mat_t = _counts(rng, 0.06, cfg.mean_coverage)
            xist_pat_expr, xist_mat_expr = int(rng.poisson(1)), int(rng.poisson(40))
        # escape genes: biallelic -> balanced expression with noise
        ratio = float(np.clip(rng.normal(1.0, 0.15), 0.6, 1.6))
        out.append(
            XciReadout(
                sample_id=sample.sample_id,
                xi_allele=xi_allele,
                xist_pat_counts=AlleleCounts("pat", pat_m, pat_t),
                xist_mat_counts=AlleleCounts("mat", mat_m, mat_t),
                xist_expr_pat=xist_pat_expr,
                xist_expr_mat=xist_mat_expr,
                escape_expr_ratio=ratio,
                skewed=skewed,
            )
        )
    return out
