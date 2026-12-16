# Epigenetics provenance → training-data governance proposal (PIX-5251)

**Status: proposal, pending Data Governance & Audit acceptance.**

This document proposes how epigenetics datasets are registered in the
training-data governance framework *before* any epigenetics feature or
derived artifact enters Pixelated Empathy training or evaluation data.
It is deliberately written as a proposal: the done-when requires
acceptance by the governance owner, and this document does not assume
it.

---

## 1. Why this exists

The Phase 1 catalog (`dataset_catalog.yaml`) records accession,
assay, species, stage, tissue, sample count, genome build, license,
download route, and access level for 16 public datasets. If any
epigenetics-derived feature ever enters a training corpus — e.g., a
methylation-clock output as a user attribute, a DMR score as an eval
label, a deconvolution estimate as a covariate — its provenance and
consent scope must be governed identically to every other dataset.
Retro-fitting governance after ingestion is how consent violations
happen.

## 2. Proposed registration schema

Each epigenetics dataset registers with the following fields, mapped
from the catalog:

| Governance field | Catalog source | Notes |
|---|---|---|
| `dataset_id` | `id` | Stable slug (e.g. `smallwood_2011_cgi_landscape`) |
| `accession` | `accession` | GEO/ENA/SRA/ENCODE accession(s); ENCODE records per-experiment |
| `source` | `consortium_or_study` + `citation` | Provenance chain to publication |
| `assay` | `assay` | List; determines which derived features are legal |
| `species` | `species` | Human data carries stricter consent rules than model-organism data |
| `stage` / `tissue_or_cell_type` | same | Context required for any derived feature's interpretation |
| `genome_build` | `genome_build` | Required for coordinate-level reuse |
| `license` | `license` | As stated by the repository; "public (GEO)" is not a licence — the registry should record the actual terms-of-use URL where one exists |
| `access_level` | `access` | `open` / `controlled` / `mixed` per catalog definition |
| `consent_scope` | *(new field, see §3)* | What the consent permits: research-use, commercial-use, no-individual-level |
| `allowed_use` | *(new field, see §3)* | `aggregate_only` / `model_training` / `eval_only` / `none` |
| `retention` | *(new field)* | How long derived aggregates may be retained |
| `catalog_version` | `version` + `updated` | Pins the catalog state at registration time |

### New fields the catalog does not yet carry

The catalog records *access* but not *consent scope* or *allowed use*
in governance terms. Two options, for the governance owner to choose:

- **(a)** Extend `dataset_catalog.yaml` with `consent_scope` and
  `allowed_use` per record (preferred — single source of truth), or
- **(b)** Keep the catalog descriptive and maintain consent/use in the
  governance registry only, with `dataset_id` as the join key.

Either way, the registry — not the catalog — is authoritative for
training-data eligibility.

## 3. Consent scope defaults (proposal)

Until the governance owner assigns per-dataset scopes, the proposed
defaults are:

| Access level | Proposed `consent_scope` | Proposed `allowed_use` |
|---|---|---|
| `open` (public repository terms) | `research_use` | `aggregate_only` — derived cohort-level statistics only; no individual-level profiles enter any corpus |
| `mixed` | `research_use` per-file; controlled files excluded entirely | `aggregate_only`, open files only |
| `controlled` (e.g. dbGaP, GTEx) | `controlled_access` — requires the dataset's own data-access agreement | `none` until a signed agreement exists AND governance approves |

Human datasets default to `aggregate_only` regardless of access level:
epigenetic marks are modifiable, context-dependent, and individually
identifying; individual-level methylation profiles must not enter any
Pixelated training corpus under any consent scope currently contemplated.

## 4. Refusal rule (proposed)

> **Any epigenetics dataset — or any feature, label, or aggregate
> derived from one — that lacks a recorded `license`, `access_level`,
> `consent_scope`, and `allowed_use` in the governance registry is
> refused entry into training or evaluation data.** Absence of a field
> is a refusal, not a default-permit. `controlled` datasets are refused
> outright until their data-access agreement is on file and governance
> has approved the specific use.

This rule mirrors the catalog's own access flags: `controlled` means
"do NOT assume usable" — the registry enforces the same posture
mechanically.

## 5. Mapping summary: catalog → registry

The 16 catalog records map as follows (access levels verified against
`dataset_catalog.yaml`):

- **8 `open` records** (mouse developmental methylomes, scNMT-seq
  gastrulation, organogenesis atlas, etc.): eligible for
  `aggregate_only` research use once registered; no individual-level
  human data exists in this set.
- **8 `mixed` records** (ENCODE, Roadmap/EID, 4DN, GTEx-flagged,
  TCGA-flagged, etc.): open files eligible for `aggregate_only`;
  controlled files excluded; human records additionally require
  consent-scope review before any derived feature is used.
- **0 `controlled` records** currently in the catalog — but GTEx and
  similar are flagged `mixed` precisely because parts are controlled;
  any future controlled accession is refused by default.

## 6. What this proposal does NOT do

- It does not ingest any data. Registration is metadata-only.
- It does not grant any use. `allowed_use` values are ceilings, not
  permissions — each use still needs its own approval.
- It does not cover non-epigenetics datasets; the governance registry
  schema is assumed to exist and this proposal only defines the
  epigenetics-specific fields and join key.
- It does not resolve the open question of whether epigenetics-derived
  features *should* enter Pixelated Empathy training at all — that is
  a product decision for the governance owner and program lead, informed
  by `18-translational-readiness.md`'s non-claims.

## 7. Acceptance checklist (for Data Governance & Audit)

- [ ] Registry schema accepts the §2 fields (or an equivalent mapping)
- [ ] Consent-scope defaults in §3 accepted, amended, or replaced
- [ ] Refusal rule in §4 written into governance documentation verbatim
      or with amendments
- [ ] `dataset_id` join key confirmed stable across catalog versions
- [ ] Decision recorded on whether `consent_scope`/`allowed_use` live
      in the catalog (option a) or registry-only (option b)
