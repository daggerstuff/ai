# Epigenetics program glossary and claim-strength rubric (PIX-5233)

This document defines the vocabulary and the grading rubric used by every
Phase 1–4 deliverable. It exists so that "epigenetic" claims are graded
consistently before Phase 4 reads them — grading is meaningless if the grades
are defined after the claims.

All research docs in `docs/research/epigenetics/` use the claim-strength tags
defined below. Phase 4 tickets must cite this file when assigning grades.

---

## 1. Glossary

### Epigenetic / epigenomic

- **Epigenetic** (adjective): a heritable change in gene activity that does not
  involve a change in DNA sequence. Usage requires a stated mechanism and a
  stated timescale — "epigenetic" with neither is folklore-grade vocabulary.
- **Epigenomic** (adjective/noun): the genome-wide map of epigenetic marks
  (methylation, histone modifications, accessibility, 3D architecture) in a
  defined sample set. Descriptive of data, not of mechanism.

The literature uses "epigenetic" for at least four distinct things: (a) mitotically
or meiotically inherited chromatin states, (b) reversible regulatory marks that
are reset each generation, (c) correlations between marks and phenotype without
inheritance, (d) metaphorical "soft inheritance" claims with no molecular
substrate. Every use in this program must say which it means.

### Imprint

Parent-of-origin-specific monoallelic expression controlled by differentially
methylated regions (DMRs) established in gametes and protected from the
preimplantation demethylation waves. An imprint is a *mechanism class*, not a
single mark: it requires a DMR, a germline methylation event, and maintenance
through development. Loss of imprinting (LOI) is a distinct, graded claim.

### Metastable epiallele (ME)

A genomic locus whose methylation state is established stochastically in the
very early embryo (before or around implantation), is then mitotically
maintained across all descendant tissues of the individual, and shows systemic
interindividual variation. MEs are *not* imprints: they are not
parent-of-origin specific in the same way and their establishment window is
earlier and more plastic. Canonical examples: the *Agouti* viable yellow
allele (*A<sup>vy</sup>*) in mouse, and the ~687 human MEs catalogued by
Kessler et al. (Sci Adv 2018). MEs are the program's main route for testing
whether early-embryo epigenetic states carry phenotype consequences.

### DMR (differentially methylated region)

A region showing statistically significant methylation difference between two
defined groups (tissues, alleles, conditions, timepoints). DMR calls are
assay- and threshold-dependent: a DMR at 10% FDR in RRBS may not survive in
WGBS or array data. Every DMR claim in this program must state: assay,
coverage floor, statistical test, FDR, and genome build.

### TEI (transgenerational epigenetic inheritance)

Transmission of an epigenetic state across generations *without* changes in
the DNA sequence of the gametes. Grading note: TEI claims are the most
over-claimed class in the literature. A TEI claim requires that the reported
generation had **no direct exposure** to the original environment, that the
transmitted state is demonstrated in the germline, and that confounders
(genetic variants in coupling, microbiome, maternal effects) were excluded.
Which generation that is depends on the exposure route, so every TEI claim must
name it: gestational exposure of an F0 dam directly exposes the F1 fetus and
its F2 germ cells, so **F3** is the first unexposed generation; paternal or
other preconception F0 exposure exposes the gamete that becomes F1, so **F2**
is the first unexposed generation. "Persists past F2" is therefore not a
universal requirement — apply the route-specific floor. Direct exposure
effects (F0 mother → F1 fetus) do not count as TEI.

### Clock

A multivariate model mapping a methylation profile (array beta values or
sequencing-derived CpG sets) to a biological age or related quantity. "Clock"
claims must specify: training cohort, CpG set size, platform (27K / 450K /
EPIC / sequencing), and whether the output is *chronological-age prediction*
or a validated *biological-age* correlate. Horvath/Hannum clocks predict
chronological age with high accuracy; claims that they measure "biological
age" or "aging rate" in a causal sense are graded separately and usually
lower.

### Drift

Age-related stochastic divergence of methylation patterns between individuals
(or between cells within an individual, epipatchy drift). Drift claims require
a longitudinal or large-cross-sectional design; a single timepoint cannot
distinguish drift from cohort effects. "Epigenetic drift" in cancer or aging
literature is often just differential variability, not directed change.

---

## 2. Claim-strength rubric

Every claim about epigenetic mechanism, inheritance, or function is graded on
four levels. The grade describes the *evidentiary state of the claim*, not its
plausibility.

### `replicated`

**Definition:** the core claim has been reproduced by at least two independent
efforts — different labs, different cohorts, or different assay modalities —
with concordant direction and effect size within an order of magnitude.

**Evidence requirements:**

- ≥2 independent primary studies (not two analyses of the same cohort).
- Independence means: different biological samples, different labs, and
  ideally a different assay. A second analysis of GSE40279 does not replicate
  a finding from GSE40279.
- Perturbation evidence (knockout, knockdown, pharmacological) preferred over
  pure correlation, but not required if the association is very strong and
  consistent.
- No unresolved contradictory primary study of comparable quality.

### `single-study`

**Definition:** supported by exactly one primary study (or one consortium
release), not yet independently reproduced.

**Evidence requirements:**

- One primary study with adequate sample size and controls.
- Not contradicted by existing data, but also not confirmed.
- Claims resting on a single dataset (e.g., "DMRs at X distinguish disease Y"
  from one GEO series) default here.

### `contested`

**Definition:** primary studies conflict — replication attempts disagree on
direction, magnitude, or existence of the effect.

**Evidence requirements:**

- ≥2 primary studies with contradictory results at comparable methodological
  quality.
- Common sources of pseudo-contention that do NOT qualify: different genome
  builds, different probe sets without harmonization, different cell-type
  composition, different statistical thresholds. These are *methodological*
  disagreements, not biological ones — the claim is `single-study` until the
  methodological confound is resolved.
- True contested claims name the specific axis of disagreement (species,
  tissue, developmental window, assay).

### `folklore`

**Definition:** widely repeated in reviews and secondary sources, but lacking
primary experimental support or resting on a single unreplicated observation
that has been laundered through citations.

**Evidence requirements:**

- Tracing citations leads to reviews citing each other, not to primary data.
- Or: a single early observation (often pre-genomic-era, e.g., a candidate-
  gene methylation study with n<20) propagated without replication.
- Folklore claims are not "false" — they are *unpriced*. Phase 4 outputs must
  never present folklore as established.

---

## 3. Calibration examples

Two claims graded now so later tickets grade consistently.

### Example 1 — "DNA methylation clocks predict chronological age"

**Grade: `replicated`.**

- Hannum clock trained on GSE40279 (656 whole-blood 450K samples); Horvath
  clock trained on ~8,000 arrays across 30+ tissues. Multiple independent
  cohorts, different labs, different platforms (27K/450K/EPIC).
- Caveat preserved: the grade applies to *chronological-age prediction*, not
  to "biological age" or causal aging claims, which grade lower.

### Example 2 — "Prenatal famine exposure causes persistent DNA methylation
changes at IGF2 DMR in humans six decades later"

**Grade: `contested`.**

- Heijmans et al. (PNAS 2008) reported IGF2/H19 DMR hypomethylation in
  periconceptional-famine-exposed adults; subsequent cohorts (e.g., larger
  replication attempts) have produced mixed or null results at the same loci.
- The disagreement is biological (exposure timing, tissue, cohort), not merely
  methodological — this is true `contested`, not `single-study`.
- Phase 4 translational claims built on " famine → IGF2 methylation → disease"
  must carry the contested flag.

### Example 3 — "Loss of imprinting at 11p15 causes Silver–Russell syndrome"

**Grade: `replicated` (for the DMR–disease association), with mechanism
`single-study` in model systems.**

- Clinical genetics: multiple independent cohorts link **ICR1** loss of
  methylation (H19/IGF2) to the Silver–Russell phenotype — replicated. ICR2
  loss of methylation (KCNQ1OT1/CDKN1C) belongs to Beckwith–Wiedemann
  syndrome, an overgrowth disorder, and is not SRS evidence.
- **Locus discipline:** MEST is a different locus (7q32), not an 11p15 gene; it
  is a candidate for the maternal-uniparental-disomy-7 subtype of SRS. The
  11p15 replication cannot be transferred to a MEST-specific LOI claim, which
  stays `single-study` until its own primary studies are independently
  replicated.
- The specific molecular mechanism by which 11p15 LOI produces growth
  restriction is supported mainly by mouse models and expression studies —
  `single-study` until independent mechanistic replication.

This example shows grades are per-claim-component *and per-locus*: the same
syndrome can be `replicated` for one locus's association, `single-study` for
another's, and `single-study` for mechanism.

---

## 4. Usage rules

1. Every claim in Phase 4 deliverables carries exactly one grade from
   {`replicated`, `single-study`, `contested`, `folklore`} per claim
   component (association, mechanism, translational relevance graded
   separately).
2. Grades cite the primary studies counted toward independence.
3. A `folklore` grade requires showing the citation trail dead-ends —
   "no primary support found" is not sufficient; state what was searched.
4. When in doubt between `single-study` and `contested`, default to
   `contested` only if a contradictory primary study exists; otherwise
   `single-study`.
5. This rubric is versioned: changes to grading rules bump the `version`
   field and require a changelog entry.

version: 1
