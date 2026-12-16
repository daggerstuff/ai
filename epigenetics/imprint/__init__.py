"""Imprinting and X-inactivation validation at canonical loci (PIX-5246).

Modules:

- ``panel``: canonical imprinted-locus panel (H19/IGF2, MEST, PEG3,
  SNRPN, GNAS) with expected parent-of-origin methylation/expression,
  plus the XCI reference (XIST promoter window, escape genes).
- ``asm``: allele-specific methylation calling from parental/phased
  allele-resolved counts, with explicit unresolved reasons — the
  failure log required by the issue's done-when.
- ``cohort``: synthetic ASM/XCI cohort generator with known truth and
  planted failure modes (missing parental info, low coverage, LOI).
- ``xci``: X-inactivation classification combining XIST promoter
  methylation, allele-specific XIST expression, and escape-gene dosage.
- ``concordance``: per-locus concordance table against the panel and
  the aggregated failure log.
"""
