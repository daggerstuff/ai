# 02 — Reprogramming waves, imprinting, and X-inactivation in early embryogenesis

**Issue:** PIX-5224 · **Milestone:** Epigenetics Phase 1, 1.1 Landscape & catalog
**Companion doc:** `01-machinery.md` (enzymatic writers/readers this document
references)

This document maps the three places where **parental origin or nuclear dosage —
not sequence — decides expression**: the genome-wide demethylation/remethylation
waves of early development, the germline differentially methylated regions
(GDMRs) that carry imprints, and X-chromosome inactivation. It names each wave,
its enzymes, the assay evidence, and the open disagreements, and ends with the
locus list handed to Phase 4 for validation.

---

## 1. The reprogramming waves

Mammalian development runs two near-complete erasures of DNA methylation, each
followed by lineage-specific re-establishment. The waves are asymmetric between
species and between germline and soma — treat "the" demethylation wave as three
distinct events.

### 1.1 Wave map

| Wave | Where / when | Direction | Enzymes implicated | Evidence |
|---|---|---|---|---|
| **W1 — PGC demethylation** | Two phases: bulk genome-wide loss during PGC specification and migration (~E7.25–E11.5, ~90% of 5mC); imprint (ICR) erasure lags until after gonadal entry, completing ~E13.5 | Demethylation | TET1/TET2 (major), TDG/BER minor; replication-coupled dilution; UHRF1 nuclear exclusion; PRDM14-driven chromatin opening | Whole-genome bisulfite + 5hmC profiling of sorted PGCs (Hackett et al., *Nature* 2013; Seisenberger et al., *Nature* 2012), which separates bulk demethylation during migration from delayed ICR erasure after gonadal entry; Tet1/Tet2 DKO PGCs retain methylation and fail erasure (Hackett et al., *Science* 2013) |
| **W2 — preimplantation demethylation** | Sperm-derived methylation erased passively after fertilization; maternal genome protected initially, then demethylated by ~E3.5–4.5 blastocyst | Demethylation | Passive dilution + TET3 oxidation of paternal genome; DNMT1 exclusion from nucleus; TET3 dominant, TDG dispensable | Sperm vs. pronucleus 5mC/5hmC IF and BS-seq (Wossidlo et al., *Nat Genet* 2011; Gu et al., *Nature* 2011); Tet3-null zygotes retain paternal methylation (Guo et al., *Cell* 2014) |
| **W3 — de novo remethylation** | Post-implantation epiblast (~E4.5→E6.5+) and somatic lineages; imprints escape via ZFP57/KAP1 protection | Methylation | DNMT3A/3B de novo wave; DNMT3L in germline only; ZFP57–TRIM28 protects ICRs | Dnmt3a/3b DKO post-implantation embryos lack de novo methylation (Okano et al., *Cell* 1999); Zfp57-KO loses imprint methylation in somatic cells (Li et al., *Development* 2008) |

### 1.2 Zygotic genome activation (ZGA) and the maternal-to-zygotic transition

- ZGA (~late 1-cell / early 2-cell mouse) is the first major transcriptional
  event and is gated by **chromatin accessibility**, not just transcription
  factor availability: UHRF1/DNMT1 must be excluded from the zygotic nucleus or
  LINE1 silencing and heterochromatin reduce accessibility and block ZGA
  (*Cell Discovery* 2026 work on Nlrp14/Uhrf1 nuclear exclusion).
- The **maternal-to-zygotic transition (MZT)** clears maternal transcripts and
  remodels chromatin; maternally deposited H3K27me3 and H3K9me3 establish early
  repression before zygotic writers take over.
- **Known:** DNA methylation reprogramming is replication-coupled and
  TET-assisted; DNMT1 is the sole maintenance enzyme for imprints.
- **Contested:** the relative contribution of active (TDG/BER) vs. passive
  demethylation in each wave differs by assay and locus; zygotic demethylation
  proceeds normally in Tdg-KO, so TDG cannot be the only route.
- **Contested:** whether UHRF1's role in ZGA is purely via methylation or via
  direct chromatin compaction (the DKO-rescue experiments suggest both).

---

## 2. Imprinting: germline DMRs and the canonical panel

Imprinted loci carry **parent-of-origin methylation** and are protected through
the waves by ZFP57/KAP1. Two classes matter, and they differ in when the
methylation is laid down:

- **Germline DMRs (gDMRs)** — methylated on one parental allele in gametes,
  maintained in soma. The canonical panel:

| Locus | gDMR | Parent-of-origin expression | Gene product / role | Validation note for Phase 4 |
|---|---|---|---|---|
| **H19/IGF2** | IG-DMR upstream of H19 | H19 maternal, IGF2 paternal | Reciprocal imprinted lncRNA / growth factor; Beckwith–Wiedemann/Silver–Russell when disrupted | Most-studied imprint; IG-DMR methylation status is diagnostic-grade |
| **MEST (PEG1)** | Promoter/exon1 gDMR | Paternal | Intracellular signaling; growth regulation | Commonly used as a methylation imprinted-locus control |
| **PEG3 (ZIM2)** | gDMR in PEG3 promoter region | Paternal | Zinc-finger transcriptional repressor; growth | Own PEG3/ZIM2 domain (human 19q13.43; mouse proximal chr7); **not** part of DLK1-DIO3 (14q32.2) |
| **SNRPN (PWS/AS locus)** | PWS-IC gDMR | Paternal | Prader–Willi/Angelman syndrome locus; C/D box snoRNA host | Clinical diagnostic locus; PWS-IC deletion is the classic test |
| **GNAS** | A/B transcript–specific gDMRs | Complex: Gsα biallelic, NESPAS/NESP55/XLαS imprinted | G-protein signaling; Albright hereditary osteodystrophy / pseudohypoparathyroidism when disrupted | Most complex imprint locus — multiple transcripts, multiple DMRs |

- **Secondary imprinted DMRs (somatic DMRs)** — established after fertilization
  under the control of a primary gDMR, yet still allele- and parent-of-origin-
  specific (e.g. the paternal Gtl2/MEG3-DMR, methylated between E3.5 and E6.5).
  These are genuine imprinted readouts, not generic tissue DMRs. Generic somatic
  DMRs (adult liver, brain) carry no parent-of-origin signal; Phase 4 must keep
  the two apart instead of discarding every post-fertilization DMR.

### 2.1 What is known / correlative / contested

- **Known:** ZFP57–TRIM28 (KAP1) is required to protect germline ICRs through
  the demethylation waves; Zfp57-KO embryos lose imprint methylation.
- **Known:** ~100–150 imprinted loci in mouse/human; the canonical panel above
  is the stable core.
- **Correlative:** parent-of-origin *expression* follows methylation but is
  also shaped by CTCF-dependent enhancer blocking (H19/IGF2 insulator model,
  Bell & Felsenfeld, *Nature* 2000) — methylation alone does not explain the
  reciprocal pattern.
- **Contested:** the number and identity of imprinted loci is still being
  revised (tissue-specific and strain-specific imprints); "the imprintome" is
  not a fixed list.

---

## 3. X-chromosome inactivation

XCI is the dosage-compensation solution to sex-chromosome imbalance and the
cleanest example of a **nuclear-counting** epigenetic switch.

### 3.1 Mechanism map

| Component | Role | Evidence |
|---|---|---|
| **Xist** | ~17–24 kb spliced lncRNA coating the future inactive X in cis; recruits silencing complexes | Xist-KO: no XCI, embryonic lethal in females (Penny et al., *Nature* 1996); Xist is necessary and largely sufficient to initiate silencing |
| **Tsix** | Antisense lncRNA overlapping Xist; represses Xist on the future active X | Tsix-KO: stochastic/ skewed XCI choice (Lee & Jaenisch, *Cell* 1996) |
| **RNF12 / RLIM** | X-linked E3 ubiquitin ligase; dose-dependent Xist activator, required to initiate **imprinted** XCI; its role in random XCI is context-dependent | Rnf12-KO: imprinted XCI fails; epiblast cells lacking RLIM still undergo random XCI with full embryogenic potential (Shin et al., *Nature* 2014), so RLIM is not the sole random-XCI counting sensor (Jonkers et al., *Nat Genet* 2009; Chureau et al., *PLoS Genet* 2011) |
| **XACT** | X-active specific transcript; antagonizes Xist, proposed to mark the active X | Expression correlates with the active X; functional necessity **contested** |
| **PRC1/PRC2 + macroH2A** | Propagate and stabilize the silent state | Ezh2/Eed perturbations disrupt XCI maintenance; macroH2A enrichment on Xi (see 01-machinery) |
| **Escape genes** | ~15–25% of X-linked genes escape XCI and remain bi-allelically expressed | Escape is tissue- and species-specific; list is annotation-dependent |

### 3.2 Timing modes

- **Random XCI** — somatic cells with more than one X (XX embryos, and XX cells
  in chimeras) post-implantation; stochastic choice of Xa vs. Xi per cell. XY
  cells keep their single X active and do not undergo random XCI.
- **Imprinted XCI** — extraembryonic tissues (trophectoderm, primitive
  endoderm) silence the **paternal** X. The maternal Xist allele is repressed by
  an oocyte-derived **H3K27me3** imprint at the Xist promoter, not a DNA gDMR;
  removing maternal H3K27me3 derepresses maternal Xist and initiates maternal
  XCI (Inoue et al., *Science* 2017). This is the reason blastocyst-stage XCI
  differs by lineage.
- **Reactivation** — the inactive X is reactivated in PGCs (part of W1) before
  the next cycle of random XCI in the next generation — an essential
  transgenerational reset.

### 3.3 Known / correlative / contested

- **Known:** Xist coating → gene silencing is causal (transgenes, deletions).
  RNF12/RLIM is required for imprinted XCI; random XCI proceeds without RLIM in
  the epiblast (Shin et al., *Nature* 2014), so its counting role in random XCI
  stays **correlative**.
- **Correlative:** XACT as a functional antagonist — expression pattern fits,
  loss-of-function data are thin.
- **Contested:** the molecular "counting" mechanism beyond RLIM dose (whether
  a diffusible factor counts X's or a chromatin-based mechanism counts active
  X's); escape-gene lists vary by assay and annotation.

---

## 4. Phase 4 handoff: loci worth validating

Explicit list for the translational/biological-readout phase. Each entry is a
place where parent-of-origin or dosage decides expression and where a model
claim would live or die.

### Imprinting validation panel (gDMRs)

1. **H19/IGF2 IG-DMR** — methylation status vs. reciprocal expression;
   Beckwith–Wiedemann / Silver–Russell reference phenotypes.
2. **MEST promoter gDMR** — clean single-transcript imprinted control.
3. **PEG3 gDMR** — growth-regulatory imprinted repressor.
4. **SNRPN / PWS-IC** — clinical diagnostic locus; Prader–Willi/Angelman.
5. **GNAS A/B DMRs** — multi-transcript locus; pseudohypoparathyroidism
   reference.

### X-inactivation validation panel

1. **Xist/Tsix locus** — dosage and antisense balance.
2. **RNF12/RLIM** — dose-response to Xist induction.
3. **XACT** — contested; validate before relying on it.
4. **Canonical escape genes** (e.g., KDM6A/UTX, DDX3X, KDM5C) — tissue-specific
   escape status; do not hard-code a single escape list.
5. **Xi reactivation in PGCs** — transgenerational reset; required for any
   inheritance claim.

### Reprogramming-wave checkpoints

- PGC W1 erasure completeness (TET1/2-dependent): bulk loss by ~E11.5, imprints
  only by ~E13.5 — do not sample before the imprint phase completes.
- Preimplantation W2 paternal-genome erasure (TET3-dependent).
- Post-implantation W3 de novo methylation (DNMT3A/3B-dependent) with ICR
  protection (ZFP57/KAP1).

---

## 5. Open disagreements to carry forward

1. Active vs. passive demethylation contribution per wave and per locus.
2. Whether UHRF1's ZGA role is methylation-dependent, chromatin-structural,
   or both.
3. The molecular counting mechanism of XCI beyond RLIM dose-sensing.
4. The true size and tissue-specificity of the imprinted and X-escape gene
   sets.
5. Whether XACT is a functional antagonist or a marker.

## References (primary / canonical)

- Hackett JA, et al. *Nature* 2013 — PGC demethylation dynamics.
- Seisenberger S, et al. *Nature* 2012 — PGC methylome reprogramming.
- Hackett JA, et al. *Science* 2013 — Tet1/Tet2 in PGC erasure.
- Wossidlo M, et al. *Nat Genet* 2011; Gu TP, et al. *Nature* 2011 — preimplantation demethylation.
- Guo JU, et al. *Cell* 2014 — TET3/TDG zygotic demethylation.
- Okano M, et al. *Cell* 1999 — de novo methylation wave.
- Li X, et al. *Development* 2008 — ZFP57/KAP1 imprint protection.
- Bell AC, Felsenfeld G. *Nature* 2000 — CTCF insulator at H19/IGF2.
- Penny GD, et al. *Nature* 1996 — Xist-KO abolishes XCI.
- Lee JT, Jaenisch R. *Cell* 1996 — Tsix and XCI choice.
- Jonkers I, et al. *Nat Genet* 2009; Chureau C, et al. *PLoS Genet* 2011 — RNF12/RLIM dosage sensing.
- Costanzi C, Pehrson J. *EMBO J* 1998 — macroH2A on Xi.
- Recent *Cell Discovery* work (2026) — UHRF1/DNMT1 nuclear exclusion gates ZGA.
- Inoue A, et al. *Science* 2017 — maternal H3K27me3 imprints Xist independent of DNA methylation.
- Shin J, et al. *Nature* 2014 — RLIM is dispensable for random XCI in the epiblast.
- Gtl2 secondary-DMR study (PMC3359488) — paternal allele-specific methylation acquired between E3.5 and E6.5.
