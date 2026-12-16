# Imprinting & X-inactivation validation at canonical loci (PIX-5246)

Synthetic allele-specific cohort (`synthetic_asm_v1`): 80
samples x 8 canonical imprinted DMRs = 640
allele-resolved ASM readouts, seed 0, plus
39 female XCI samples. Real parental/phased ASM data is
ops-gated (`dataset_catalog.yaml`); the cohort encodes known
parent-of-origin truth with planted failure modes.

Panel: `imprinted_loci_v1` — H19/IGF2 IG-DMR, MEST, PEG3, SNRPN (x2),
GNAS (x3 incl. the biallelic Gs-alpha control), plus the XIST/XCI
reference. DMR coordinates agree with the curated `imprinted_dmrs_v1`
truth set (verified in tests).

## Per-locus concordance

| locus | domain | expected | concordant | discordant | unresolved | rate |
|---|---|---|---|---|---|---|
| h19_igf2_ig_dmr | H19/IGF2 | sperm | 64 | 2 | 14 | 0.970 |
| mest_alt_tss_dmr | MEST | oocyte | 64 | 2 | 14 | 0.970 |
| peg3_tss_dmr | PEG3 | oocyte | 63 | 3 | 14 | 0.955 |
| snrpn_int1_dmr1 | SNRPN (Prader-Willi/Angelman) | oocyte | 63 | 3 | 14 | 0.955 |
| snrpn_alt_tss_dmr | SNRPN (Prader-Willi/Angelman) | oocyte | 60 | 6 | 14 | 0.909 |
| gnas_nesp_tss_dmr | GNAS | sperm | 61 | 5 | 14 | 0.924 |
| gnas_as1_tss_dmr | GNAS | oocyte | 59 | 7 | 14 | 0.894 |
| gnas_ab_tss_dmr | GNAS | oocyte | 64 | 1 | 15 | 0.985 |

Overall concordance on resolved calls:
**0.945**; unresolved rate
**0.177** (documented in the failure log below,
never guessed).

## X-inactivation

Female samples: 39 total, 33
resolved, Xi-allele accuracy **1.000**,
unresolved rate 0.154. Classification
requires agreement between XIST promoter methylation (methylated =
active X) and allele-specific XIST expression (expressed = inactive X),
plus balanced escape-gene dosage.

## Failure log

| locus | unresolved | reasons | discordant samples |
|---|---|---|---|
| h19_igf2_ig_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_053, syn_073 |
| mest_alt_tss_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_020, syn_054 |
| peg3_tss_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_013, syn_065, syn_074 |
| snrpn_int1_dmr1 | 14 | low_coverage×12, missing_parental_info×2 | syn_037, syn_040, syn_063 |
| snrpn_alt_tss_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_007, syn_014, syn_017, syn_034, syn_046, syn_051 |
| gnas_nesp_tss_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_009, syn_012, syn_023, syn_062, syn_077 |
| gnas_as1_tss_dmr | 14 | low_coverage×12, missing_parental_info×2 | syn_004, syn_018, syn_019, syn_031, syn_047, syn_057 |
| gnas_ab_tss_dmr | 15 | low_coverage×12, missing_parental_info×2, not_significant×1 | syn_067 |

## Interpretation

- Concordant loci reproduce the panel's expected parent-of-origin
  methylation — the pipeline recovers known imprinting status where
  allele-resolved data exists.
- Discordant calls are dominated by planted LOI samples; on real data
  a discordant call is a candidate imprinting-disorder signal, not
  noise to be smoothed over.
- Unresolved calls cluster on missing parental/phased information and
  low coverage — exactly the loci a real cohort must document rather
  than guess.
