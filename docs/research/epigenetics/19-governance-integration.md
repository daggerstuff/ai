# Epigenetics provenance → training-data governance proposal (PIX-5251)

**Status: accepted by the governance owner (Chad, 2026-12-16).**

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

The governance registry already exists: `CorpusSource` records in
`data/synthetic/model.py`, gated by `build_governance_report` in
`data/synthetic/governance.py` (missing `registry_path` or
`rights_status` of `unknown`/`restricted` already block release). The
proposal is therefore a *mapping* onto that schema, not a new registry.

| `CorpusSource` field | Catalog source | Notes |
|---|---|---|
| `source_id` | `id` | Stable slug (e.g. `smallwood_2011_cgi_landscape`) |
| `locator` | `download_route` | Public accession URL; `provenance["registry_path"]` carries the `s3://` mirror when one exists |
| `source_type` | `assay` | Determines which derived features are legal |
| `stage` | `stage` + `tissue_or_cell_type` | Context required for any derived feature's interpretation |
| `rights_status` | `access` | See mapping below |
| `license_status` | `license` | As stated by the repository; "public (GEO)" is not a licence — record the actual terms-of-use URL where one exists |
| `provenance_status` | *(new)* | `catalogued` once registered; `verified` once licence/consent reviewed |
| `allowed_lanes` / `default_lane` | *(derived)* | Epigenetics sources default to no training lane; aggregate-only research use is not a corpus lane |
| `benchmark_role` | *(derived)* | `not_eligible` for individual-level data; aggregate eval labels possible after review |
| `inventory_decision` | *(derived)* | `defer` until consent scope is recorded |
| `provenance` | `accession`, `genome_build`, `citation`, `consent_scope`, `allowed_use`, `retention`, `catalog_version` | JSON bag; dedicated schema fields are a follow-up if volume justifies it |

### `access` → `rights_status` mapping

| Catalog `access` | Proposed `rights_status` | Rationale |
|---|---|---|
| `open` | `cleared` — *only after* licence terms are verified; otherwise `review_required` | "public (GEO)" states availability, not licence terms |
| `mixed` | `review_required` | Open files eligible after review; controlled files excluded entirely |
| `controlled` | `restricted` | Requires the dataset's own data-access agreement |

### Fields the catalog does not yet carry

`consent_scope`, `allowed_use`, and `retention` have no catalog fields
today. They are carried in `CorpusSource.provenance` at registration;
adding them as first-class catalog fields is a reasonable follow-up but
is not required for the registry join (`source_id` is the key).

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

- [x] Registry schema identified: existing `CorpusSource` records in
      `data/synthetic/model.py`; catalog fields mapped in §2
- [x] Consent-scope defaults in §3 accepted by the governance owner (Chad, 2026-12-16)
- [x] Refusal rule in §4 enforced in the governance gate itself:
      `data/synthetic/governance.py` → `_epigenetics_gate_issues`
      (missing licence/`consent_scope`/`allowed_use` blocks release;
      `individual_level` provenance is always prohibited)
- [x] `source_id` join key confirmed stable across catalog versions
- [x] Decision recorded: `consent_scope`/`allowed_use`/`retention` live
      in `CorpusSource.provenance` (no catalog schema change required)
