# Environment-to-epigenome evidence grading (PIX-5248)

Strength-of-evidence table for environmental exposures and epigenetic
marks, graded on the program rubric (`00-glossary-and-rubric.md`):
`replicated` / `single-study` / `contested` / `folklore`. Every row
states whether the evidence supports **association** or **causation** —
the distinction this document exists to keep visible. Grades apply to
the *claim as stated in the row*, not to the exposure in general.

Rows were graded from primary literature; reviews were used only to
locate primaries, never as evidence. "Independent cohorts" means
different biological samples and, where possible, different assays.

---

## Summary table

| # | Exposure | Mark / loci | Evidence base | Replication | Confounder handling | Grade | Association vs causation |
|---|----------|-------------|---------------|-------------|---------------------|-------|--------------------------|
| 1 | Cigarette smoking | 5mC at *AHRR* cg05575921, *F2RL3* cg03636183 | Dozens of EWAS across cohorts, platforms, tissues | Replicated across many independent cohorts; effect reversible after cessation (decline over ~30 y) | Mostly adjusted for age/sex/cell composition; residual confounding by correlated exposures possible | **replicated** (association) | Strong, dose-responsive, exposure-timed association; causal interpretation supported by known smoke→DNMT/AHRR biology but no human perturbation trial — graded as near-causal association, not proven mechanism |
| 2 | Periconceptional famine (Dutch Hunger Winter) | *IGF2* DMR hypomethylation ~5% persisting ≥6 decades | Heijmans et al. 2008 PNAS (n≈120 exposed vs siblings); replicated direction in independent analyses of same cohort | **single-study** for the persistent-change claim — the famine is one event; "replication" attempts reuse the same exposed individuals | Sibling controls control genetics; cannot control all famine-correlated factors (stress, infection, selection) | **single-study** | Association between prenatal famine and adult *IGF2* methylation; causation plausible but unprovable — no second famine cohort exists |
| 3 | Folate / one-carbon supplementation | Line-1 and *IGF2* methylation in cord blood / RCTs | Small RCTs (e.g. folate supplementation trials), mostly underpowered for DMR-level claims | Mixed; some trials show small effects within noise of assay variation | RCT design controls confounding but samples are small and timing windows differ | **contested** | Causal claim at specific loci is contested — trials disagree on magnitude and even sign at some loci; do not cite as established |
| 4 | BPA exposure | *IGF2*/*H19*, *PEG3* methylation; rodent germline transmission | Human: mostly cord-blood associations, small n, exposure misclassification (single spot urine). Rodent: vinclozolin/BPA transgenerational claims (Skinner lab) | Human claims **single-study** at best; rodent TEI claims **contested** — independent labs fail to reproduce transmission beyond F2/F3 | Human: urine BPA has short half-life, poor exposure reconstruction; rodent: strain/dose/route dependence, no independent replication of transgenerational methylation marks | **contested** (TEI claims); **single-study** (cord-blood associations) | Association in humans; causation unproven. TEI-grade claims in rodents have not survived independent replication — treat as contested, not folklore, because primary disputes are documented |
| 5 | Vinclozolin (anti-androgenic fungicide) | Rodent sperm epimutations, *H19*/*Igf2*, Kit epialleles | Skinner-lab rodent series (2005–present) | **contested** — multiple independent groups report failure to detect transmitted epimutations or phenotypes; strain and dose dependence documented | Poor blinding in early studies; dose far above environmental relevance; no human data | **contested** | Causation in exposed rodents at high dose is plausible; transgenerational claims are contested — do not propagate as established |
| 6 | Early-life stress / adversity (humans) | *NR3C1* (GR) promoter methylation, *FKBP5*, *SLC6A4* | Candidate-gene studies (Meaney rodent mechanism → human translation); larger EWAS now exist | Human *NR3C1* claim: **contested** — large cohorts and meta-analyses find weak/inconsistent effects vs the strong rodent signal | Retrospective exposure recall, childhood adversity clusters with many correlated risks; cell-type composition rarely controlled in candidate-gene work | **contested** (human *NR3C1*); rodent mechanism **replicated** within rodent models | Rodent: causal mechanism demonstrated (maternal care → GR methylation → HPA axis). Human: association only, contested magnitude — the rodent mechanism must not be cited as proven in humans |
| 7 | Assisted reproduction (IVF/ICSI, embryo culture) | Imprinting-disorder risk: Beckwith-Wiedemann syndrome, Silver-Russell, Angelman/PWS-spectrum | Registry and cohort studies across multiple countries; absolute risks small | **replicated** association: multiple independent cohorts show ~2–4× relative risk for BWS after ART, though absolute risk remains ~1/1,000–1/13,000 | Confounding by parental subfertility itself (also associated with imprinting disorders) is the key unresolved confounder — partly controlled by comparing IVF vs ICSI vs frozen embryos | **replicated** (association); causation **contested** | Association is real and replicated; whether the *procedure* causes it vs shared parental factors is unresolved — the honest claim is "ART is associated with modestly increased imprinting-disorder risk" |
| 8 | Maternal smoking → offspring methylation | *AHRR*, *GFI1*, *MYO1G* in cord blood / child blood | Multiple birth cohorts (ALSPAC, Generation R, MoBa, Norwegian Mother–Child) | **replicated** — consistent direction across cohorts and platforms, persists into childhood | Cell composition adjustment standard; paternal smoking controls strengthen specificity | **replicated** | Strong association with exposure timing; causation supported by dose-response and known biology — among the strongest exposure→mark links in the field |

---

## Row notes

### Row 1 — Smoking (the reference standard)

This is the exposure signature the field should be measured against.
*AHRR* cg05575921 demethylation is among the largest and most
reproducible exposure effects known (Δβ up to ~0.2 in heavy smokers),
replicated across 450K/EPIC arrays, sequencing, and multiple tissues.
The grade applies to the *methylation mark as an exposure biomarker*.
Claims that smoking methylation changes *cause* disease are a separate,
lower-graded claim — the mark is a dosimeter, not a mechanism.

Key citations: Zeilinger et al. 2013 *Molecular Psychiatry* (AHRR);
Knopfs et al. / multi-cohort replication series; ITMAT/AHRR review
literature for dose-response and reversibility.

### Row 2 — Dutch Hunger Winter

The canonical "natural experiment." Heijmans et al. (PNAS 2008)
reported ~5% *IGF2* DMR hypomethylation in adults prenatally exposed to
the 1944–45 famine, with sibling controls. Subsequent analyses of the
same cohort (e.g., *IGF2* DMR persistence, *GNAS*, *MEG3*) remain
**single-study** grade for the persistent-change claim: the exposure
is one historical event, so there is no second independent famine
cohort. The association is credible; causal certainty is structurally
unavailable. Any Phase 4 use must say "associated with prenatal famine
exposure" — not "caused by famine."

### Rows 4–5 — Endocrine disruptors and TEI claims

These rows exist because they are the most-quoted and least-replicated
corner of the field. The honest position:

- Human BPA/cord-blood methylation associations are real but small-n
  and exposure-misclassified — `single-study`.
- Rodent transgenerational claims (vinclozolin, BPA, pesticide
  mixtures) are `contested`: the primary literature is dominated by
  one laboratory lineage, effect sizes are strain/dose dependent, and
  independent attempts have produced null or contradictory results.
  This is documented contradiction at comparable quality, which is
  exactly the rubric's `contested` definition — not `folklore`, because
  the dispute is in the primary literature, not in citation laundering.

### Row 6 — Stress: the rodent/human split

Meaney's maternal-care → *NR3C1* → HPA-axis mechanism is `replicated`
**in rodents** (cross-fostering experiments are true perturbations).
Human translation is `contested`: the largest EWAS and meta-analyses
find effect sizes far smaller than the rodent signal and inconsistent
directions across cohorts. The rubric's species axis applies — grade
the claim per species, never merge them.

### Row 7 — ART: replicated association, unresolved mechanism

Multiple independent national cohorts (Netherlands, Denmark, Australia,
Sweden) show increased BWS risk after ART — enough for `replicated` on
the association. The causation question (procedure vs parental
subfertility, which is itself a risk factor) is genuinely unresolved;
the field's best analyses partially separate these by comparing
different ART modalities. Grade claims accordingly.

---

## Grading rules applied

1. No row is `replicated` without ≥2 independent cohorts/labs.
2. Historical-natural-experiment claims (famine, war) cannot exceed
   `single-study` for the *persistent-change* claim — the exposure
   happened once.
3. Species is an explicit axis: rodent mechanism and human association
   are graded separately.
4. Association and causation are stated per row; nothing here is
   licensed for causal language beyond what the row states.
5. Exposure-biomarker marks (smoking) are distinguished from
   mechanism marks — a dosimeter is not a pathway.
