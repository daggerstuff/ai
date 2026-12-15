# Clock coefficient table provenance

Coefficient tables vendored from `perishky/meffonym` (R package,
https://github.com/perishky/meffonym), which distributes the published
model coefficients verbatim. The coefficients themselves are facts from
the cited publications; meffonym is used here only as a convenient,
inspectable distribution point.

| File | Clock | Publication | Probes |
|---|---|---|---|
| `horvath2013.csv` | Horvath pan-tissue age | Horvath S, Genome Biology 14:R115 (2013), doi:10.1186/gb-2013-14-10-r115 | 353 CpGs + intercept |
| `hannum2013.csv` | Hannum blood age | Hannum et al., Molecular Cell 49:359-367 (2013), doi:10.1016/j.molcel.2012.10.016 | 71 markers (69 `cg*` + 2 legacy `ch.*`) |
| `phenoage2018.csv` | PhenoAge | Levine et al., Aging 10:573 (2018), doi:10.18632/aging.101414 | 513 CpGs + intercept |
| `grimage2019.csv` | GrimAge (biolearn merged DNAm surrogates) | Lu et al., Aging 11:604 (2019), doi:10.18632/aging.101684 | ~1030 CpGs + `age`/`female` covariates |

Notes:

- `hannum2013.csv` has no intercept row in the source table; the loader
  uses intercept 0 (matching DNAmAgeMini's treatment).
- `grimage2019.csv` is the biolearn merged form: the nine DNAm surrogate
  models (DNAmADM, DNAmB2M, DNAmCystatinC, DNAmGDF15, DNAmLeptin,
  DNAmPACKYRS, DNAmPAI1, DNAmTIMP1, DNAmlogCRP/logA1C composites) are
  already collapsed into a single CpG coefficient vector, with `age`
  and `female` retained as covariates exactly as `meffonym.grimage()`
  uses them.
- Only the `anti.trafo` piecewise transform (Horvath 2013, adult pivot
  20y) is applied post-prediction, matching the reference
  implementations; Hannum/PhenoAge/GrimAge outputs are used raw.
