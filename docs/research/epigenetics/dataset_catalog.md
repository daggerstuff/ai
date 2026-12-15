# Epigenetics dataset catalog — rendered table (PIX-5225)

Source of truth: [`dataset_catalog.yaml`](dataset_catalog.yaml). This table is
rendered for review; keep it in sync when records change.

| ID | Study | Accession | Assay | Species | Stage | Build | Access |
|---|---|---|---|---|---|---|---|
| smallwood_2011_cgi_landscape | Smallwood 2011, Nat Genet | PRJEB2547 / ERP000689 | RRBS, ChIP-seq, RNA-seq | mouse | germ cells → E3.5 blastocyst | mm9 | open |
| smith_2012_unique_regulatory_phase | Smith 2012, Nature | GSE34864 / SRP010119 | RRBS | mouse | gametes → post-implantation | mm9 | open |
| smallwood_2014_scbs_seq | Smallwood 2014, Nat Methods | GSE56879 / SRP041257 | scWGBS | mouse | oocytes, ESCs, zygotes | mm9 (CpG.txt) / mm10 (cov.txt) | open |
| scrrbs_2013_single_cell_methylomes | Smallwood 2013, Genome Biol | GSE47343 / SRP023116 | scRRBS | mouse | mESCs, gametes, zygotes | mm9 | open |
| argelaguet_2019_scnmt_gastrulation | Argelaguet 2019, Nature | GSE121708 / PRJNA498124 | scNMT-seq (WGBS+NOMe accessibility+RNA) | mouse | E4.5–E7.5 gastrulation; 1,105 cells (986 methylation, 864 accessibility) | mm10 | open |
| guo_2014_human_early_embryos | Guo 2014, Nature | GSE49828 / SRP028804 | RRBS, WGBS, RNA-seq | human | gametes → post-implantation | hg19 | open |
| zhu_2018_human_preimplantation_sc | Zhu 2018, Nat Genet | GSE81233 / SRP074598 | scWGBS, RNA-seq | human | preimplantation | hg19 | open |
| encode | ENCODE Consortium | ENCSR* (portal) | ChIP-seq, ATAC, WGBS, RRBS, RNA-seq | human, mouse | cell lines, tissues, timecourses | hg38/mm39 (hg19/mm9 legacy) | mixed |
| roadmap_epigenomics | Roadmap Epigenomics Consortium | GEO Roadmap listings + EIDs; Release 9 | HM450K, WGBS, ChIP-seq, RNA-seq, DHS | human | adult tissues + stem cells | hg19 | mixed |
| ihec | IHEC member projects | ihec-epigenomes.org | WGBS, HM450K, ChIP-seq, ATAC-seq | human | reference epigenomes | per member | open |
| four_dn | 4D Nucleome | data.4dnucleome.org | Hi-C, Micro-C, ChIA-PET | human, mouse | pluripotent + differentiated | hg38/mm10 | mixed |
| gtex | GTEx Consortium | dbGaP phs000424; GSE213478 (processed matrix) | HM450K, EPIC | human | adult, 49 tissues (GSE213478: nine) | hg19 | mixed |
| tcga | TCGA / GDC | GDC project IDs | HM450K, EPIC, WGBS (subset) | human | adult tumors + normals | hg19/hg38 | mixed |
| hannum_2013_gse40279 | Hannum 2013, Mol Cell | GSE40279 / PRJNA173415 | HM450K | human | adult blood, 19–101y | hg19 | open |
| horvath_clock_cohorts | Horvath 2013, Genome Biol | multi-cohort GEO + dbGaP FHS | 27K, HM450K, EPIC | human | multi-tissue lifespan | hg19 | mixed |

## Access flags

- **GTEx**: the processed DNAm matrix (`GSE213478`, 987 samples / 424 donors, nine
  tissues) is open; only the raw IDATs (`phs000424`, AnVIL/dbGaP) need a
  controlled-access application. Do not discard the processed cohort.
- **mixed**: Roadmap (raw data partly under dbGaP; Release 9 processed tracks open),
  ENCODE (per-experiment), 4DN (per-file), TCGA (per-file), Horvath cohorts
  (per-cohort; FHS subset controlled).
- **open**: all developmental methylome records above resolve to GEO/ENA
  accessions downloadable without application; the scNMT accessibility layer is
  NOMe (GpC), so ingest GpC calls rather than ATAC fragments.

## Suggested Phase-1 ingestion order

1. `smallwood_2011_cgi_landscape`, `smith_2012_unique_regulatory_phase` (mouse preimplantation)
2. `guo_2014_human_early_embryos`, `zhu_2018_human_preimplantation_sc` (human preimplantation)
3. `argelaguet_2019_scnmt_gastrulation` (mouse gastrulation multi-omics)
4. `hannum_2013_gse40279` (array age-clock cohort)

Access review required before ingestion: GTEx, Roadmap raw files, Horvath
cohorts, TCGA per-file flags.
