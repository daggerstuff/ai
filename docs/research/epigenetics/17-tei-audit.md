# Transgenerational epigenetic inheritance claims audit (PIX-5249)

TEI is the program's highest-risk claim class: intuitively appealing,
frequently asserted in reviews, and narrowly supported in mammals. This
audit separates evidence classes, grades each claim on the program
rubric (`00-glossary-and-rubric.md`), and states explicitly what is
*demonstrated* versus *inferred*. Generation floors follow the rubric:
for gestational F0 exposure, F3 is the first unexposed generation; for
paternal/preconception F0 exposure, F2 is.

---

## Evidence classes

### Class A — Metastable epialleles in mouse (demonstrated, but not "exposure TEI")

| Locus | What was measured | Germline transmission demonstrated? | Grade |
|-------|-------------------|--------------------------------------|-------|
| *A<sup>vy</sup>* (*Agouti* viable yellow) | Methylation at the intracisternal A-particle (IAP) retrotransposon upstream of *Agouti*; variegated coat color and obesity phenotype track methylation state | Yes — the epiallele is *inherited through the germline* as a metastable state: offspring of *A<sup>vy</sup>* mothers show shifted methylation and phenotype distributions (Whitelaw & Martin 2001; Morgan et al. 1999). This is genuine non-sequence transmission in mice | **replicated** (mouse) |
| *Axin1<sup>Fu</sup>* | IAP methylation upstream of *Axin1*; kinked-tail phenotype tracks methylation | Yes — same mechanism class; transmission shown through breeding studies (Rakyan et al. 2003) | **replicated** (mouse) |
| ~100+ additional mouse IAP/metastable loci (Kessler-era screens, Walter et al.) | Genome-wide methylation variants (MVRs) in isogenic mice | Partial — metastable methylation variants are abundant and heritable *within* isogenic lines, but most are not shown to respond to environmental exposures | **replicated** (existence of MEs); **single-study** for exposure-response links at most loci |

**Important distinction:** MEs demonstrate that the *machinery* for
non-sequence inheritance exists in mammals. They do **not** demonstrate
that environmental exposures write heritable marks — that is a separate
claim graded under Classes B and C. Reviews routinely launder ME
existence into exposure-TEI plausibility; this audit does not.

### Class B — Rodent exposure models (contested)

| Claim | What was measured | Germline transmission? | Confounders remaining | Grade |
|-------|-------------------|------------------------|------------------------|-------|
| Vinclozolin → sperm epimutations → F3 phenotype (Skinner lab series, 2005–) | Sperm DNA methylation at candidate loci; metabolic/reproductive phenotypes in F1–F3 | Claimed yes (F3 = first unexposed for gestational exposure) | Strain dependence, dose orders of magnitude above environmental exposure, no blinding in early studies, **independent labs report null transmission**, no consensus epimutation set | **contested** |
| BPA → transgenerational effects | Similar design | Claimed | Same issues plus rapid BPA clearance making exposure reconstruction poor | **contested** |
| Pesticide mixtures / jet fuel / herbicide claims | Candidate-locus methylation | Claimed | Overwhelmingly single-lab; dose relevance disputed | **contested** |
| Endocrine disruptor → *Agouti*/*Axin1* epiallele modulation | ME methylation shifted by maternal exposure | Demonstrated for *A<sup>vy</sup>*: maternal diet/genistein shifts offspring methylation and phenotype (Waterland & Jirtle 2003; Dolinoy et al. 2006) | This is **intergenerational** (F0 dam → F1 fetus), not transgenerational — F1 was directly exposed in utero | **replicated** for intergenerational ME modulation; TEI grade does not apply |

The single robust finding in Class B is that *maternal* environment
shifts ME states in the directly-exposed offspring — real biology,
wrong generation for TEI.

### Class C — Human cohort observations (associations, not TEI)

| Cohort | Exposure | What was measured | Generation actually exposed | Grade |
|--------|----------|-------------------|------------------------------|-------|
| Överkalix (Pembrey et al. 2006; Kaati et al.) | Grandpaternal food supply in mid-childhood → grandchild mortality/metabolic markers | Historical registry + mortality/metabolic endpoints; **no molecular marks measured in the claimed generations** | The putative TEI claim is grandparental (F0) → grandchild (F2): for paternal-line preconception exposure F2 *is* unexposed, so the generation floor is met — but | **contested** — the molecular evidence is absent; the epidemiological association is real but cannot distinguish epigenetic from genetic/behavioral/cultural transmission |
| Dutch Hunger Winter (Heijmans et al. 2008; later follow-ups) | Periconceptional famine 1944–45 → *IGF2*, *GNAS*, *MEG3* methylation ~6 decades later | Adult methylation at specific DMRs, sibling controls | F0 = fetus exposed in utero (F1-equivalent); measured generation was **directly exposed**, so this is intergenerational exposure effect, **not** TEI | **single-study** for persistent methylation differences (see `16-environment-evidence.md` row 2); TEI grade n/a |
| ALSPAC / Generation R / birth-cohort EWAS | Maternal smoking, nutrition, stress → offspring cord-blood methylation | Offspring methylation shortly after birth | Offspring directly exposed in utero — intergenerational | **replicated** as exposure→offspring-mark associations; TEI grade n/a |

**No human study has demonstrated transgenerational epigenetic
inheritance.** Every human "TEI" result to date measures either the
directly-exposed generation or an exposed descendant; none has shown a
germline-transmitted mark in a generation with no direct or indirect
exposure, with confounders excluded.

---

## What would constitute convincing human TEI evidence

The bar, stated precisely so it is not moved later:

1. **A measured molecular mark** — not just phenotype or mortality —
   differing between exposed-lineage and unexposed-lineage descendants
   of the *same* genetic background (impossible in humans; approximated
   by within-family designs).
2. **The mark must be in the germline** of the transmitting generation
   (sperm or oocyte methylation/chromatin state), demonstrated
   directly — not inferred from soma.
3. **The measured generation must have zero exposure** to the original
   environment — including via the maternal line (grandmaternal
   exposure confounds F2 in humans because the F1 mother's own
   in-utero exposure alters her oocyte environment).
4. **Confounders excluded**: genetic variants in coupling, microbiome
   inheritance, cultural/behavioral transmission, and — the killer —
   *the exposed parent's own phenotype* altering the child's
   environment (social transmission is indistinguishable from
   epigenetic transmission in observational human data).
5. **Independent replication** in a second cohort or lineage.

Why this is hard in humans: criterion 3 fails structurally for the
maternal line (every human F2 descends from an F1 who was herself
exposed in utero if exposure was gestational), criterion 4 cannot be
randomized, and criterion 1 requires germline sampling that is rarely
ethically available across generations. Paternal-line designs (F0
father's preconception exposure → F2 grandchildren) come closest — the
Överkalix design — but still cannot exclude genetic or cultural
transmission without molecular marks in the F1 germline, which were
never collected.

## Demonstrated vs inferred — the bottom line

- **Demonstrated:** mammalian cells *can* transmit epigenetic states
  through the germline (mouse MEs); maternal environment shifts
  offspring epiallele states (intergenerational); specific exposures
  leave measurable marks in directly-exposed descendants (EWAS).
- **Inferred, not demonstrated:** that any environmental exposure in
  humans produces germline-transmitted epigenetic states surviving to
  unexposed generations; that rodent TEI models translate to humans at
  environmentally relevant doses.
- **Repeated-in-reviews is not evidence.** Every TEI claim entering a
  Phase 4 deliverable must carry its class (A/B/C) and grade from this
  audit; claims that cannot name their evidence class are folklore by
  default.
