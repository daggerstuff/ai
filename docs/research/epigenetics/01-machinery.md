# 01 — DNA methylation and histone machinery in mammalian development

**Issue:** PIX-5223 · **Milestone:** Epigenetics Phase 1, 1.1 Landscape & catalog
**Scope:** the enzymatic writers, erasers, and readers that every later benchmark
and model in this program will implicitly assume. Each mark is graded
**known** (causal, perturbation-backed), **correlative** (association without
causal isolation), or **contested** (active disagreement in the literature), and
each claim links at least one perturbation study.

This document is a working assumptions sheet, not a review article. Where the
field is unsettled we say so explicitly — the Phase 2+ harness must not encode
folklore as ground truth.

---

## 1. The 5mC oxidation cycle

Mammalian DNA methylation is essentially one mark — 5-methylcytosine (5mC),
~70–80% of CpGs in somatic cells — embedded in a four-state oxidation ladder:

```
C ──DNMT3A/3B(+3L)──▶ 5mC ──TET1/2/3──▶ 5hmC ──▶ 5fC ──▶ 5caC ──TDG/BER──▶ C

Maintenance (a separate reaction, not part of the oxidation ladder):
hemimethylated CpG after replication (5mC on the template strand, C on the new strand)
    ──DNMT1 + UHRF1──▶ symmetrically methylated CpG (5mC on both strands)
```

### 1.1 Writers

| Enzyme | Role | Evidence tier | Key perturbation evidence |
|---|---|---|---|
| DNMT3A / DNMT3B | De novo methylation during gametogenesis and early development; DNMT3B also maintains methylation at specific repeats in somatic cells | **Known** for de novo establishment; **correlative** for adult tissue-specific roles | Dnmt3a/Dnmt3b double-KO embryos show complete loss of de novo methylation and die ~E9.5 (Okano et al., *Cell* 1999); Dnmt3a single-KO mice are viable at birth but runted and die by ~4 weeks (Okano et al., *Cell* 1999) |
| DNMT3L | Catalytically inactive regulator that stimulates DNMT3A/3B in germ cells | **Known** in germline; somatic role unclear | Dnmt3l-null oocytes fail to establish maternal imprints (Bourc'his et al., *Curr Biol* 2001); somatic Dnmt3l deletion has no reported phenotype |
| DNMT1 | Maintenance methylation of hemimethylated CpGs after replication | **Known** — the most causally established mark in the field | Dnmt1-null embryos lose methylation globally and die ~E8.5 (Li et al., *Cell* 1992); maternal+zygotic Dnmt1 deletion erases all assayed imprints in blastocysts (Li et al., *Dev Cell* 2008) |
| UHRF1 | Obligate DNMT1 recruiter; binds hemimethylated CpG via SRA domain, ubiquitinates H3 | **Known** for maintenance recruitment; **contested** as a standalone de novo factor | Oocyte-specific Uhrf1-KO embryos lose CG methylation and die maternally (Rugg-Gunn et al., *PLoS Genet* 2010); UHRF1/DNMT1 nuclear exclusion in zygotes is required for ZGA (*Cell Discovery* 2026, s41421-026-00896-3): Nlrp14 maternal-KO drives both proteins into the pronucleus, blocks demethylation and arrests embryos at 2-cell; Uhrf1/Nlrp14 maternal-DKO rescues ZGA and 2-cell arrest although heavy DNA methylation persists; Dnmt1/Nlrp14 maternal-DKO restores passive demethylation and most ZGA genes yet still arrests at 2-cell with 12.9% of maternal and 18.5% of paternal ZGA genes unrecovered |

**Contested point:** whether UHRF1 has methylation-independent functions in chromatin
compaction and ZGA gating. Treat "UHRF1 = only a DNMT1 recruiter" as an
oversimplification in any model that reasons about early embryos.

### 1.2 Oxidation and demethylation

| Enzyme | Role | Evidence tier | Key perturbation evidence |
|---|---|---|---|
| TET1/2/3 | Fe(II)/2OG dioxygenases oxidizing 5mC → 5hmC → 5fC → 5caC | **Known** as oxidases; their *demethylation* function is **contested** in scope | TET1 shown to produce 5hmC in mESCs and brain (Tahiliani et al., *Science* 2009); TET2 loss drives myeloid malignancies in humans and mice (Langemeijer et al., *NEJM* 2016); TET3 is the dominant zygotic demethylase but Tdg deletion does not block zygotic demethylation, implying parallel pathways (Guo et al., *Cell* 2014) |
| TDG + BER | Excises 5fC/5caC from hemimodified DNA; base excision repair completes demethylation | **Known** for 5fC/5caC excision; **minor role** overall in cycling cells | Tdg-null iPS cells accumulate 5caC but not 5hmC (He et al., *Science* 2011); genome-wide 5fC/5caC accumulation in TDG-depleted mESCs mapped by fC/caC-seq |
| Passive dilution | Oxidized bases are poor DNMT1 substrates; replication without remethylation erases marks | **Known** mechanism; debated quantitative contribution vs. active repair | In vitro: DNMT1 activity on hemi-5hmC is ~12–50× reduced vs. hemi-5mC; transfected 5hmC plasmids nonetheless retain methylation in some contexts, so passive dilution is necessary but not always sufficient (Hashimoto et al. 2012; Otani et al. 2013) |

**Contested points:**

- The claimed **5caC decarboxylase** activity in mESCs (Schiesser et al., 2012)
  has no identified human ortholog and is not widely replicated — do not model
  a dedicated decarboxylation step.
- Whether 5hmC is primarily a *demethylation intermediate* or a *stable
  epigenetic mark* (abundant in brain, depleted in cancer) is unresolved.
  Both readings appear in the literature; Phase 3 models should not assume
  5hmC ≡ "demethylation in progress."

---

## 2. Histone marks: writers, erasers, readers

| Mark | Writer | Eraser | Reader / effector | Genomic context | Developmental role | Tier |
|---|---|---|---|---|---|---|
| **H3K4me3** | MLL/SET1 complexes (WDR5, RBBP5, ASH2L) | KDM5/JARID1 family (me2/me3); LSD1/KDM1A only on me1/2 | TAF3/PHD fingers, chromatin remodelers | Active promoters, CpG islands, bivalent promoters in ESCs | Poised/active promoter specification; Mll-KO homeotic defects | **Known** writer; reader causality **correlative** in vivo |
| **H3K27ac** | p300/CBP (HATs) | HDACs (class I/II), SIRT6 (context) | BET family (BRD4), enhancer RNA machinery | Active promoters and **active enhancers**; mutually exclusive with PRC marks | Enhancer activation during differentiation; enhancer priming→activation model | **Known** as activation mark; causal enhancer requirement **contested** per-locus |
| **H3K27me3** | PRC2 (EZH2/EZH1 catalytic, EED, SUZ12) | KDM6A/B (UTX/JMJD3), JMJD3-independent routes | PRC1 recruitment, PHF readers | Broad repressive domains; developmental gene silencing; bivalent with H3K4me3 in pluripotent cells | Lineage restriction; Ezh2-null embryos fail gastrulation (O'Carroll et al., *EMBO J* 2001); maternal Eed-KO abolishes H3K27me3 imprinting (Nat Commun-era work, 2018) | **Known** |
| **H3K9me3** | SUV39H1/H2 (SETDB1 at euchromatic repeats) | KDM4/JMJD2 family (me2/me3); PHF8 and LSD enzymes act only on me1/2 | HP1α/β/γ, CDYL | Constitutive heterochromatin: pericentric satellites, telomeres, some repeats | Silencing of transposable elements; Suv39h1/2 double-KO loses pericentric H3K9me3 and shows chromosome instability (Peters et al., *Mol Cell* 2001) | **Known** |
| **H3K36me2** | NSD1/NSD2/NSD3 (and ASH1L at selected loci) | KDM2A/B, KDM4/JMJD2 family | PWWP-domain readers (LEDGF/PSIP1), MRG15 | Broad intergenic domains plus NSD3/ASH1L peaks at active promoters and enhancers | Intergenic chromatin organization; NSD1 loss depletes intergenic H3K36me2 | **Known** writer; downstream function **correlative** |
| **H3K36me3** | SETD2 (co-transcriptional, RNAPII-coupled) | KDM4/JMJD2 family | MRG15, splicing factors, LEDGF | Gene bodies of transcribed genes | Co-transcriptional chromatin; splicing regulation; Setd2 loss → intron retention defects | **Known** writer; splicing causality **correlative-to-known** |
| **H2A.Z** | SRCAP/p400, TIP60/p400 complexes | ANP32E/ANP32E-family chaperones | SWR1-related remodelers | Nucleosome-depleted/−variant at promoters and enhancers | Promoter-proximal chromatin fluidity; developmental gene activation timing | **Correlative** genome-wide; perturbation phenotypes are context-specific |
| **H3.3** | HIRA (euchromatic), ATRX/DAXX (heterochromatic repeats/ALT) | N/A (variant, not modified state) | Readers of variant-containing nucleosomes | Active genes, regulatory elements; pericentric heterochromatin via DAXX | Developmentally regulated variant exchange; H3.3-G34 mutations drive pediatric gliomas | **Known** deposition routes; functional necessity per-locus **correlative** |
| **macroH2A** | (histone variant, not enzyme-written) | — | Polycomb-associated readers | X-inactivated chromosome, senescence-associated heterochromatin | Stabilizes Xi; macroH2A enrichment on the inactive X is among the oldest characterized variant asymmetries (Costanzi & Pehrson, *EMBO J* 1998) | **Correlative** for Xi function; causality in dosage compensation **contested** |

### 2.1 Cross-cutting caveats

- **Bivalency** (H3K4me3 + H3K27me3 on the same promoter, Bernstein et al.,
  *Cell* 2006) is real and reproducible in ESCs, but its *function* — poised
  activation vs. leaky repression vs. transcriptional noise filter — is
  actively contested. Do not treat bivalent promoters as a single functional
  class.
- **Writer→mark→reader chains are rarely fully causal in vivo.** Most
  perturbation evidence is KO/knockdown of the writer; reader necessity is
  usually inferred from reader-domain mutations with pleiotropic effects.
  The table's "reader" column is therefore descriptive, not causal.
- Histone marks are **cell-type and stage specific**. An ESC ChIP-seq pattern
  must not be extrapolated to differentiated tissues without re-measurement —
  this is the single most common silent assumption in downstream modeling.

---

## 3. CpG density classes and promoter-state prediction

Standard UCSC/Illumina definitions (per CpG-island track conventions):

| Class | Definition | Typical methylation | Expression association |
|---|---|---|---|
| **CpG island (CGI)** | ≥200 bp, GC >50%, observed/expected CpG >0.6 | Usually unmethylated at active promoters; hypermethylation at silenced loci (incl. cancer CIMP) | Strongest positive association with high, housekeeping-leaning expression |
| **Shore** | 0–2 kb flanking a CGI | Intermediate, dynamic | Anti-correlated with expression at gene-associated shores (Illingworth & Bird, *PLoS Genet* 2009; T-lymphocyte 450k analysis) |
| **Shelf** | 2–4 kb flanking a CGI | Higher, more stable methylation | Weak or inconsistent expression correlation — do **not** treat as shore |
| **Open sea** | All other CpGs | ~70–80% methylated in somata | Gene-body and intergenic methylation tracks transcription; MAPLE-style analyses find expression of open-sea genes is *more* methylation-sensitive than CGI genes (contrary to naive expectation) |

**Known:** CGI hypomethylation ↔ active promoters is among the most
reproduced associations in epigenomics (Deaton & Bird, *Nat Rev Genet* 2011;
Illingworth & Bird 2009).

**Correlative:** shore methylation as a *regulatory* signal — consistent
anti-correlation with expression but causal perturbation is sparse.

**Contested:**

- Whether promoter CGI methylation *causes* silencing or *reports* it. Cancer
  meta-analyses find CIMP-hypermethylated promoters often correspond to
  already-low-expression genes, weakening the simple causal model
  (Hansen et al.-era TCGA meta-analysis, *Oncotarget* 2015).
- "Ravines" — CGIs with methylated shores/shelves and high expression
  (EPACTS consortium, *Epigenetics Chromatin* 2014) — show the density-class
  model is incomplete; methylation *patterns* matter as much as levels.
- Gene-body methylation's role (splicing fidelity vs. transcriptional
  elongation coupling) is unresolved.

---

## 4. Mark → context → developmental role (summary table)

| Mark | Typical genomic context | Developmental role | Perturbation anchor |
|---|---|---|---|
| 5mC (CG) | CpG-rich promoters unmethylated; gene bodies/intergenic methylated | Genome stability, imprinting, TE silencing, lineage memory | Li et al. 1992 (Dnmt1); Okano et al. 1999 (Dnmt3a/3b) |
| 5hmC / 5fC / 5caC | Active demethylation intermediates; enriched at enhancers in brain | Demethylation chemistry; 5hmC as stable mark in neurons | Tahiliani et al. 2009; He et al. 2011 (TDG) |
| H3K4me3 | Active/poised promoters, CGIs | Transcriptional competence, developmental priming | MLL/KMT2 perturbations; bivalency literature |
| H3K27ac | Active promoters + enhancers | Enhancer activation during differentiation | p300/CBP and BET perturbations; enhancer deletion studies |
| H3K27me3 | Repressed developmental loci, broad domains | Lineage restriction, imprinting (oocyte) | O'Carroll et al. 2001 (Ezh2); maternal Eed-KO studies |
| H3K9me3 | Pericentric/constitutive heterochromatin | TE and repeat silencing, chromosome stability | Peters et al. 2001 (Suv39h DKO) |
| H3K36me2 | Broad intergenic domains, active promoters and enhancers | Intergenic chromatin organization | NSD1/NSD2/NSD3 knockout studies |
| H3K36me3 | Gene bodies of transcribed genes | Co-transcriptional chromatin, splicing | SETD2 perturbations |
| H2A.Z / H3.3 | Promoters, enhancers, active genes | Chromatin fluidity, variant exchange timing | SRCAP/HIRA/ATRX-DAXX deposition studies |
| macroH2A | Xi, senescence heterochromatin | X-inactivation stabilization (proposed) | Xi enrichment; causality contested |

---

## 5. What this means for the program

1. **Model 5mC as a four-state chemistry problem**, not a binary methylated/
   unmethylated feature — but flag 5hmC interpretation as contested.
2. **Histone marks are stage- and cell-type-conditional.** Any benchmark that
   pools ESC and differentiated ChIP-seq without stratification will learn
   artifacts, not biology.
3. **CpG class is a prior, not a truth.** Shores/shelves behave differently
   from islands; ravines break the simple model.
4. **Prefer perturbation-backed claims.** Where the doc says "correlative,"
   downstream work should treat the association as hypothesis-generating only.
5. **Known unknowns to carry forward:** UHRF1's non-DNMT1 roles, TET's
   catalytic-independent functions, bivalency's function, macroH2A's causal
   role in XCI, and the 5caC decarboxylase question.

## References (primary / canonical)

- Li E, Bestor TH, Jaenisch R. *Cell* 1992 — Dnmt1 null embryonic lethality.
- Okano M, et al. *Cell* 1999 — Dnmt3a/3b DKO, absent de novo methylation.
- Jackson-Grusby L, et al. *Nat Genet* 2001 — conditional Dnmt1 loss and p53-dependent apoptosis.
- Bourc'his D, et al. *Curr Biol* 2001 — Dnmt3l and imprint establishment.
- Li J, et al. *Dev Cell* 2008 — maternal+zygotic Dnmt1 and imprints.
- Rugg-Gunn FJ, et al. *PLoS Genet* 2010 — oocyte-specific Uhrf1-KO.
- Tahiliani M, et al. *Science* 2009 — TET1 produces 5hmC.
- Guo JU, et al. *Cell* 2014 — TET/TDG in zygotic demethylation.
- He YF, et al. *Science* 2011 — TDG excises 5fC/5caC.
- Maiti A, Drohat AC. *JBC* 2011 — TDG glycosylase mechanism.
- Schiesser S, et al. *Cell* 2012 — claimed 5caC decarboxylase (contested).
- Hashimoto H, et al. 2012; Otani J, et al. 2013 — DNMT1 on hemi-5hmC.
- O'Carroll D, et al. *EMBO J* 2001 — Ezh2 null early lethality.
- Bernstein BE, et al. *Cell* 2006 — bivalent chromatin in ESCs.
- Peters AHFM, et al. *Mol Cell* 2001 — Suv39h DKO heterochromatin loss.
- Costanzi C, Pehrson J. *EMBO J* 1998 — macroH2A on Xi.
- Illingworth RS, Bird AP. *PLoS Genet* 2009 — CpG shores.
- Deaton AM, Bird A. *Nat Rev Genet* 2011 — CpG methylation function review.
- Lien WH, et al. *Epigenetics Chromatin* 2014 — ravines / ultrastable methylation.
- Hansen KD, et al. *Oncotarget* 2015 — TCGA promoter methylation–expression meta-analysis.
- Langemeijer SM, et al. *NEJM* 2016 — TET2 in myeloid malignancy.
- Blackledge NP, et al. *Mol Cell* 2020 — PRC1/PRC2 mechanisms review.
- Jang HS, Luciani MR. *Cell Mol Life Sci* 2018 — TET review (PMC7216820).
- Wu H, Zhang Y. *Nat Rev Mol Cell Biol* 2017 — TET-mediated demethylation review.
- *Cell Discovery* 2026 — NLRP14-dependent UHRF1/DNMT1 nuclear exclusion gates ZGA (s41421-026-00896-3).
- *Genome Biol* 2024 — systematic K36MT knockout mapping of H3K36me2/me3 (s13059-024-03415-3).
