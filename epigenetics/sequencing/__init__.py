"""Sequencing-based methylation ingestion: WGBS / RRBS / nanopore (PIX-5227).

Normalizes per-site methylation calls from Bismark coverage output,
bwa-meth output, and nanopore modkit bedMethyl into one schema. Coverage
policy is per-assay and explicit; CpG, CpH and other non-CpG contexts are
kept distinct, and strand is preserved as provenance rather than collapsed.
"""
