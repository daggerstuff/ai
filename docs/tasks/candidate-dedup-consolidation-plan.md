# Post-#701 Duplicate-Module Consolidation Plan

> **UPDATE 2026-12-05T05:10Z — re-measured at `8f30abaa`, the current `origin/staging` tip.**
> The census base below (`fa23ae11`) is **historical**: #703 (`ec830a43`), #704
> (`5eb898511fa6eafc85d35f5bdfbed6c7baf4f5b5`) and #705 (`8f30abaa4cec4340ae4a6a439c37cde201f0407d`)
> have all landed since, so `origin/staging` is no longer at `afa4c0ef` or `fa23ae11`.
> `fa23ae11` itself is **not** an ancestor of `origin/staging` (verified); #704 was
> squash-merged, so its content lives in `5eb89851`. What changed at the tip, measured:
> the **terminal duplicate state is unchanged** (0 duplicate groups / 0 redundant
> instances, `generatedAt` `2026-12-03T16:03:19Z`), the tree has **2,744 `.py`** (up 1 from
> 2,743 — the +1 is `scripts/ci/regress96.py` itself), and the **mirror census is
> unchanged** (221 suffixes / 443 files, 16 root-pair signatures, 0 byte-identical)
> because #704/#705 touched no mirror tree. The two big corrections recorded in this pass
> are §2.2/§6.2 (the frozen baseline and promoted guard **are now in the repository**) and
> §7.2 (fresh import/content measurements supersede the "31 vs 37" figures).
> **The uncorrected figures below are *not* deleted**; they remain as the `fa23ae11`
> measurement record, each re-tagged where this pass re-confirmed it.

**Repository:** `daggerstuff/pixelated`, `ai` python submodule
**Authoritative base for measurements (historical):** `fix/s21-journal-commandhandler-repoint`
@ `fa23ae11` (2026-12-04 05:47:04 +0000) — 3 commits ahead of `origin/staging` @ `afa4c0ef`,
which is the #701 squash-merge, whose tree is **byte-identical** to
`chore/dedup-s14-unreferenced-copies` @ `e08353d0` (verified: `git diff --quiet e08353d0 afa4c0ef`
is clean). PR #701 = 227 files, +290 / −30,461; branch `1c53e956`(S14)…`e08353d0`(S20),
103 `.py` deleted / 124 modified, ≈ −24,800 lines. **Superseded as "the tip" by #703 —
#704 — #705; the current `origin/staging` tip is `8f30abaa` (see the note above).**
**Upstream plan:** `ai-dedup-plan.md` (§6 strategy, §7 staged plan, §12 stale-partition trap).
**Status of this document:** plan for the work that follows #701 landing. Nothing here is
executed yet.

> **State change detected while writing (2026-12-04).** This document was authored against
> `e08353d0`; two commits landed mid-session (`162a6dc7` journal repoint, `fa23ae11` youtube
> shim repoint), both of which implement §6.1's fixes (a) and (b). All census figures were
> **re-measured at `fa23ae11`** — see §2.8. §6.1 is now recorded as *applied*, with the
> residual breakage it did not fix recorded at §6.1.

---

## 1. Purpose and scope

### 1.1 Purpose

`ai-dedup-plan.md` §6/§7 defined a ten-stage plan to eliminate duplicate Python modules
across the `ai` submodule, using a delete-and-repoint strategy with no compatibility shims.
PR #701 (`1c53e956`…`e08353d0`, S14–S20) executed the bulk of that plan: 103 modules
deleted, 124 repointed. This document re-derives the *remaining* work from the tip of #701,
because the source plan's inventory (§3) and stage list (§7 stages 1–10) were measured at
`62de0df9` — before #701 — and a large majority of the families they name no longer exist.

**The biggest risks, corrected by measurement.** The source plan (§1) names as the single
biggest risk the **37 mirror groups that differ by more than 100 changed lines, 16 of
them in `monitoring/`↔`qa/reports/` where the median drift is 547 lines**. The sampling
audit S21 (delivered 2026-12-04) measured the same surface at `origin/staging` and both
halves of that claim are **superseded**:

- **There are 16 groups in the `>100` bucket in total** (of 217 mirror groups / 438
  files), not 37.
- **Only one of those 16 is the `monitoring/`↔`qa/reports/` pair** — `observability.py`
  at 686 changed / 515 code-only lines of drift. The remaining 15 are led by
  `api.py` (908/790, `inference/services`↔`research`),
  `dataset_validation.py` (783/658, `qa/validation`↔`tools/scripts`) and
  `youtube/processor.py` (480/389).
- The largest drift in the whole census is 908 lines, and no 547-line median is
  recorded for any bucket or family.

**The audit's verdict split over all 217 groups — the operative ranking for every stage
below:**

| Verdict | Groups | What it means for a stage |
|---|---:|---|
| SAFE-TO-COLLAPSE | 139 | collapse candidates without further evidence |
| NEEDS-OWNER-DECISION | 62 | an owner ruling is required before any collapse |
| DIVERGENT-DO-NOT-COLLAPSE | 16 | excluded from collapse candidates entirely |
| **total** | **217** | |

All 16 DIVERGENT groups sit in the `>100` bucket and every one has a different blob on
each side, so neither side may be deleted as "the duplicate." Note in particular that
`infrastructure/`↔`receipts/` `persistence.py` is 392 lines apart with
`same_blob=False` — `infrastructure/` participates in a live DO-NOT-COLLAPSE pair and is
not dead weight (consistent with the §1.3 KEEP rule, which this measurement supports for
a second reason). Two of the 16 (`api/techdeck_integration/aut…`,
`api_authentication.py`) are three-way mirrors, so "keep one, delete one" does not
apply to them either.

**Consequence for this plan:** the stage decomposition below names families, but the
per-group verdict split is what actually gates a deletion. The 139 SAFE-TO-COLLAPSE
groups are the only ones a stage may treat as mechanical; the 62 NEEDS-OWNER-DECISION
groups need a ruling first.

### 1.2 What is in scope

- Per-family canonical-direction decisions for the mirror groups that survive at `e08353d0`.
- The per-stage gate definition applied to every deletion.
- The re-measurement protocol that prevents the stale-partition trap (§12 of the source plan).
- Two import breakages that are **in scope for PR #701 itself**, not follow-up work.
- Follow-up commitments that cannot land inside a duplicate-deletion stage.
- Open decisions that require an owner ruling before a stage can be proposed.

### 1.3 What is out of scope (explicit non-goals)

These are prohibited by ratified owner decisions and must not appear in any stage:

1. **Splitting PR #701.** The owner decided one PR. S14–S20 are already cohesive; no stage
   below proposes reopening them.
2. **Deleting `infrastructure/`.** `infrastructure/` is KEEP (79 `.py` files at `e08353d0`).
   It has **zero** participating root-pair signatures in the mirror census — see §2.3. The
   source plan's "stage 7: infrastructure → inference/deployment" is void at this tip.
   `inference/deployment/` is the DELETE side (8 `.py` files).
   > **Hard rule: if any stage proposes deleting `infrastructure/`, STOP and report. Do not
   > execute the stage.**

3. **Re-pinning the guard baseline with `--update`.** Superseded by the owner's decision (§2.2).

---

## 2. Current verified state (post-#701, measured at `fa23ae11`) — re-tagged 2026-12-05

All figures in this section are **measured this session** in a detached worktree at
`fa23ae11` (`/home/vifi/pixelated/.qfixwt/priv/gcdoc-fa23ae11`), cross-checked against
`e08353d0`. Where the two differ, the `fa23ae11` figure is given. The guard's own
declared setup is treated as ground truth where it is a flag; every count below is
from an independent script.

> **Re-measurement at the tip (2026-12-05T05:10Z, at `8f30abaa`).** Every figure below was
> re-confirmed there **unless flagged**. Re-confirmed at `8f30abaa`: the blob census
> (**1,913 non-vendored, non-`__init__` `.py` considered; 0 duplicate groups; 0 redundant
> instances**), the terminal baseline (`groupCount` **0** / `len(groups)` **0** /
> `generatedAt` `2026-12-03T16:03:19Z`), the mirror census (**221 suffixes / 443 files,
> 0 byte-identical, drift buckets `>100` 14 / `21–100` 15 / `7–20` 38 / `1–6` **154**,
> 16 root-pair signatures led by `pipelines/data_processing ↔ sourcing` 130 and
> `pkg_mera/core ↔ tools/utilities` **46**), and the per-root `.py` population
> (`tools/utilities` **119**, `pkg_mera/core` **89**, `training` **463**,
> `infrastructure` **79**, `monitoring` **4**, `inference/deployment` **8**).
> The mirror figures are unchanged **by construction**: #704 and #705 touched no mirror
> tree (all three of their `.py` diffs are `scripts/ci/` plus journal/eval imports).
>
> **Changed at the tip:** total `.py` in tree **2,744**, up 1 from 2,743 — the single
> addition is `scripts/ci/regress96.py` (223 lines), shipped by #705.
>
> **NOT re-measured at `8f30abaa`, so left as-is and flagged here rather than deleted:**
> §2.3's guard-census line "`git ls-tree -r HEAD` vs `git ls-files` | identical, 4,416
> entries, clean status" (at the tip `git ls-tree -r` returns **4,418** entries; the
> non-vendored `.py` figure quoted above is a strict subset and was re-measured);
> §2.4's "`.py` files in tree 1,912" (that is the non-vendored, non-`__init__` subset —
> the whole tree is 2,744 at the tip); §5's ruff findings (**8,122** at `e08353d0`,
> 8,125 at `fa23ae11`, not re-run at the tip — a whole-tree ruff run was not performed in
> this pass); §5's external-importer counts (`pkg_mera/core` 31 / `tools/utilities` 37,
> superseded by §7.2's correction); and every §6.4 orphan-suite/conftest figure
> (re-measured against neither #704's nor #705's tree).

### 2.1 Branch and ref state

| Item | Value | Source |
|---|---|---|
| Campaign branch | `chore/dedup-s14-unreferenced-copies` @ `e08353d0` | given |
| PR #701 merge commit on `origin/staging` | `afa4c0ef` (2026-12-03 21:15:28 −0500), **1 commit ahead of `e08353d0`, byte-identical tree** | measured |
| Current tip used for measurements | `fix/s21-journal-commandhandler-repoint` @ `fa23ae11` (2026-12-04 05:47:04 +0000), 3 commits ahead of `e08353d0` | measured |
| PR | #701 — 227 files, +290 / −30,461, MERGEABLE, CI green, cursor APPROVED | given |
| Commits | `1c53e956`(S14) … `e08353d0`(S20) | given |
| Deleted `.py` | 103 | given |
| Modified `.py` | 124 | given |
| Lines removed | ≈ 24,800 | given |
| Newest ref in the repository | `fa23ae11` — nothing newer exists *(as measured 2026-12-04; superseded — `8f30abaa` now exists, see the §2 note above)* | measured |

### 2.1.1 State change that occurred during authoring

Two commits landed while this document was being written, both implementing findings in
§6.1 below:

| SHA | Date (UTC) | Subject | Effect |
|---|---|---|---|
| `162a6dc7` | 2026-12-04 05:43:09 | `fix(journal): repoint CommandHandler import to the surviving canonical module` | §6.1 fix (a) — 1 file, +1/−1 |
| `fa23ae11` | 2026-12-04 05:47:04 | `fix(youtube): repoint the three legacy processor shims to the canonical youtube modules` | §6.1 fix (b) — 3 files, +9/−15 |

`fa23ae11`'s parent is `162a6dc7`, whose parent is `afa4c0ef`. Both fixes match this plan's
prescriptions exactly, including the `models`/`api` split for all three youtube shims
(§6.1(b)) — confirming that the `pkg_mera/core/__init__.py` aliasing (§4.2.2) makes the
"three distinct fixes" reading unworkable, and that the uniform split is the correct one.
Both are reflected in the re-measured §2.8.

### 2.2 Guard state at the tip — vacuous, and the ratified plan to keep it non-vacuous

Measured, exactly as CI invokes it (`.github/workflows/ci.yml`, no arguments — at the
`fa23ae11` base that was line 68; at `8f30abaa` the same `check_duplicate_python_modules.py`
call is line 68 of a 71-line file, followed by `regress96.py` at line 71 — see the SHIPPED
block at the end of this section):

```
$ python3 scripts/ci/check_duplicate_python_modules.py
New duplicate groups: 0; known groups seen at HEAD: 0
(exit 0)
```

Baseline blob at the tip (`git show e08353d0:scripts/ci/duplicate_python_modules_baseline.json`)
*(the file's content is unchanged at `8f30abaa` — `groupCount` 0 / `generatedAt`
`2026-12-03T16:03:19Z` / 0 groups, re-verified at the tip)*:

| Field | Value |
|---|---|
| `groupCount` | **0** |
| `generatedAt` | `2026-12-03T16:03:19Z` |
| `groups` array length | 0 |

The pre-branch baseline (`4968cbac`) held **96** groups. Measured with the independent
guard `ds/regress96.py`, run against the **pre-branch** baseline at the branch head:

```
$ python3 regress96.py <repo> 4968cbac e08353d0
=== GUARD at e08353d0 using PRE-BRANCH (4968cbac) baseline ===
stdout: New duplicate groups: 0; known groups seen at HEAD: 0
exit code: 0

=== DISPOSITION of the 96 pre-branch known groups at HEAD ===
  fully-deleted      4
  shrunk-to-1        92

=== STILL-DUPLICATE groups: 0 ===
```

**Owner decision (ratified, binding on this plan):** the baseline stays at `groupCount: 0`
as the terminal state. **Do not run `check_duplicate_python_modules.py --update`.** The
guard at HEAD is vacuous by design — both a "new group" and a "known group" signal require a
non-empty baseline. Ship `ds/regress96.py` (99 lines, `python3 regress96.py <repo> <base> <head>`)
as the *real* regression guard: it re-installs the pre-branch baseline into a throwaway
worktree at the branch head and re-runs the guard there, so the gate keeps its teeth
without mutating the committed baseline.
*(The 99-line throwaway-worktree form was superseded by the promoted form and **shipped in
#705** as a 223-line `scripts/ci/regress96.py` that creates no worktree — see the SHIPPED
block below and §6.2. The "follow-up commitment" status quoted next is likewise spent.)*

**Placement:** `scripts/ci/` in the `ai` submodule, wired into `.github/workflows/ci.yml`
with `base` pinned to `4968cbac` (or, once #701 merges, to `origin/staging` at merge time).
This is a follow-up commitment, not a dedup stage — see §6.2.
*(DONE: wired into `ci.yml` at #705 with `--baseline scripts/ci/frozen_baseline.json` — the
pre-#701 `4968cbac` baseline — so the 96-group regression check runs on every CI run.)*

**The regress96 design is now RATIFIED and promoted (2026-12-04).** The design described
above — and the throwaway-worktree form of it — is superseded by the promoted form. What
was ratified:

1. **The tracked baseline stays at `groupCount: 0` as the terminal state and is never
   regenerated with `--update`.** `scripts/ci/duplicate_python_modules_baseline.json` is
   the terminal record, not a working artifact. Confirmed at `origin/staging`:
   `groupCount` 0, `generatedAt` `2026-12-03T16:03:19Z`, `groups` length 0.
2. **The pre-#701 96-group baseline is committed as an immutable file beside the script.**
   The frozen file carries **`groupCount` 96 / 202 paths / `generatedAt`
   `2026-12-03T07:25:36Z`** and is the pre-#701 baseline exactly. `regress96.py` reads it
   and never rewrites it; it also never passes `--update` to the guard.
3. **The guard runs with `--root . --baseline <frozen>`, in CI, with no worktree needed.**
   The promoted script invokes
   `python3 scripts/ci/check_duplicate_python_modules.py --root <repo> --baseline <frozen>`
   and reads HEAD from `git ls-tree -r HEAD` (falling back to a working-tree walk when
   git cannot describe HEAD), so a shallow `actions/checkout` materialization works.
   `--root` and `--baseline` are real flags of the guard — verified at `origin/staging`.
4. **The two forbidden calls are stripped.** The old worktree-hygiene commands
   (`git worktree prune`, `git worktree remove`) are gone from the promoted script —
   confirmed by grep: the only remaining `worktree` mentions are the docstring, the
   `(worktree)` fallback label and the `worktree_paths()` walker. The promoted script
   creates no worktree, prunes none and deletes nothing.
5. **Policy is BOTH regression-only on every CI run AND a re-pin at each milestone.**
   Regression-only: every CI run checks HEAD against the frozen pre-#701 baseline, so a
   reintroduced duplicate group fails the build. Re-pin at each milestone: the frozen file
   is re-issued when the campaign reaches a milestone, as an explicit new file, never by
   `--update`. The gate passes when `New duplicate groups: 0` (measured **4 fully-deleted /
   92 shrunk-to-1 / 0 still-duplicate / 0 new** at the branch head).

**SHIPPED — superseded by PR #705 (2026-12-05T04:37:57Z, commit
`8f30abaa4cec4340ae4a6a439c37cde201f0407d`).** The frozen baseline and the promoted
`regress96.py` are now committed in the repository at `origin/staging`, so the paragraph
that previously stood here ("Not yet committed to the repository…") is false and is
retained only as history. Verified at `8f30abaa`:

| Path under `scripts/ci/` | Present | Size | Blob |
|---|---|---|---|
| `regress96.py` | yes | 10,143 B | `13b55c79a077` |
| `frozen_baseline.json` | yes | 20,979 B | `c64d5c3e7c23` |
| `check_duplicate_python_modules.py` | yes | 7,944 B | `3d4c57e744aa` |
| `duplicate_python_modules_baseline.json` | yes | 79 B | `a66ae6fc4cc0` |

`frozen_baseline.json` measures `groupCount` 96 / `generatedAt` `2026-12-03T07:25:36Z` /
96 groups / 202 paths — the pre-#701 baseline exactly. The terminal
`duplicate_python_modules_baseline.json` is `groupCount` 0 / `generatedAt`
`2026-12-03T16:03:19Z`. `.github/workflows/ci.yml` is 71 lines and the
`duplicate-modules` job runs both steps in order:

```yaml
- name: Refuse new duplicate Python modules
  run: python3 scripts/ci/check_duplicate_python_modules.py
- name: Refuse reintroduced duplicate Python modules
  run: python3 scripts/ci/regress96.py
```

`git log --diff-filter=A` shows `scripts/ci/regress96.py` was added by exactly one commit,
`8f30abaa` (#705). The durable working copies at `/home/vifi/ds/build/`
(`frozen-baseline.json`, md5 `37eadc281928329de158c39b645f2e4d`;
`regress96_promoted.py`, md5 `ac4de76ce19e4d942ac0479a604cffda`) match the shipped blobs and
remain the reference copies for any re-pin.

### 2.3 What #701 actually left behind — independent blob census

Measured with a guard-equivalent script over `git ls-tree -r -z HEAD` (guard's
grouping rules, `__init__.py` excluded, vendored `tools/DataDesigner/` excluded):

| Metric | Value at `e08353d0` |
|---|---|
| `.py` files in tree | **1,912** |
| Distinct content blobs | 1,912 |
| Duplicate groups | **0** |
| Redundant instances | 0 |
| `git ls-tree -r HEAD` vs `git ls-files` | identical, 4,416 entries, clean status |

So *byte-identical* duplication is fully gone. Everything remaining under the plan's
definition is **drifted**: same relative path under two or more package roots, different
bytes.

Same-relative-suffix census ("mirror" groups), `.py`-only, `__init__.py` excluded,
vendored tree excluded, roots matched longest-first:

| Metric | Value |
|---|---|
| Mirror suffixes | **221** |
| Files in mirror groups | **443** |
| Byte-identical mirror groups remaining | **0** |
| Drift buckets | `>100` lines: **14**, `21–100`: **15**, `7–20`: **38**, `1–6`: **154** |

Distinct root-pair signatures (a group whose members sit under these root sets):

| Signature | Groups |
|---|---|
| `pipelines/data_processing ↔ sourcing` | **130** |
| `pkg_mera/core ↔ tools/utilities` | **46** |
| `memory ↔ research` | **13** |
| `qa/testing ↔ tests` | **12** |
| `evals ↔ qa/validation` | **5** |
| `monitoring ↔ qa/reports` | **3** |
| `configs ↔ tools/scripts` | **2** |
| `configs ↔ triggers` | **2** |
| `qa/validation ↔ safety` | 1 |
| `inference/services ↔ research` | 1 |
| `qa/validation ↔ tools/scripts` | 1 |
| `pkg_mera/core ↔ tools/utilities ↔ training` | 1 |
| `annotation/api ↔ inference/services` | 1 |
| `pkg_mera/core ↔ training` | 1 |
| `annotation/api ↔ cli` | 1 |
| `cli ↔ training` | 1 |

`infrastructure/` participates in **none** of them. Consistent with KEEP.

### 2.4 Per-root `.py` population (identical at `e08353d0` and `fa23ae11`)

Zero-`.py` roots are listed explicitly because the source plan's stages are built on them.

| Root | `.py` files | Notes |
|---|---:|---|
| `pipelines/data_processing` | **317** | |
| `training` | **463** | grew from the source plan's 379 |
| `tools/utilities` | **119** | |
| `sourcing` | **180** | |
| `research` | **115** | |
| `qa/testing` | **99** | |
| `tools/scripts` | **93** | |
| `pkg_mera/core` | **89** | |
| `qa/reports` | **76** | |
| `infrastructure` | **79** | **KEEP** — zero mirror participation |
| `tests` | **51** | |
| `qa/validation` | **41** | |
| `inference/api` | **143** | |
| `inference/services` | **12** | |
| `cli` | **21** | |
| `memory` | **16** | |
| `inference/deployment` | **8** | DELETE side; source plan §3 said 77 |
| `evals` | **8** | |
| `configs` | **8** | |
| `monitoring` | **4** | source plan said 37 |
| `triggers` | **3** | |
| `annotation/api` | **5** | |
| `safety` | **1** | |

Roots with **zero `.py` files** at the tip — all of these appear as stages in the
source plan and are now complete:
`core/`, `tools/utilities/core/`, `api/`, `deployment/`, `services/`, `dataset_pipeline/`,
`lab/tests/`, `research/experiments/tests/`, `annotation_api/`.

Total `.py` excluding vendored `tools/DataDesigner/`: **2,136** (2,743 including it)
*at `fa23ae11`. At `8f30abaa` the same totals are **2,137 / 2,744** — the +1 is
`scripts/ci/regress96.py`.*

### 2.5 External-importer counts (re-measured at `fa23ae11`) — numbers UNCHANGED

Files outside the root containing a static `from`/`import` of it, `ai.` prefix stripped.
These are the numbers the canonical-direction rule reads.

| Root | Importing files | Import lines |
|---|---:|---:|
| `pipelines/data_processing` | **110** | 177 |
| `tools/utilities` | 37 | 51 |
| `qa/validation` | 34 | 43 |
| `pkg_mera/core` | 31 | 35 |
| `research` | 30 | 50 |
| `qa/reports` | 12 | 19 |
| `training` | 16 | 29 |
| `configs` | 9 | 13 |
| `annotation/api` | 7 | 12 |
| `tools/scripts` | 2 | 6 |
| `inference/api` | 19 | 35 |
| `inference/services` | 3 | 4 |
| `monitoring` | 3 | 3 |
| `infrastructure` | 3 | 3 |
| `inference/deployment` | 2 | 2 |
| `memory` | 2 | 2 |
| `sourcing` | **5** | 8 |
| `safety` | 1 | 1 |
| `api` | 1 | 1 |
| `core` | 2 | 6 |

**The single most consequential number in this plan:** `pipelines/data_processing` is
imported by **110** files; `sourcing` by **5**. The 130-group `data_processing ↔ sourcing`
mirror family is therefore one-directional on the static evidence — see §4.2 and §7.1.

### 2.6 Lint posture at the tip

Measured with the pinned ruff, whole tree, in the worktree:

| Metric | Value |
|---|---|
| `ruff check .` findings | **8,122** |
| Fixable without `--unsafe-fixes` | 196 |
| Ruff version | 0.16.4 |

Per-root findings, relevant totals for the surviving families:

| Root | findings |
|---|---:|
| `training` | 1,050 |
| `pipelines/data_processing` | 1,117 |
| `sourcing` | 553 |
| `qa/reports` | 684 |
| `tools/utilities` | 452 |
| `inference/api` | 426 |
| `infrastructure` | 400 |
| `research` | 364 |
| `tests` | 370 |
| `qa/testing` | 594 |
| `pkg_mera/core` | 291 |
| `qa/validation` | 154 |
| `cli` | 109 |
| `memory` | 106 |
| `inference/deployment` | 52 |
| `tools/scripts` | 21 |
| `monitoring` | 26 |
| `configs` | 22 |
| `inference/services` | 32 |
| `evals` | 67 |
| `safety` | 6 |
| `annotation/api` | 0 |

Ruff findings attributable to the 443 mirror-member files: **2,016 across 301 files**.
That is the lint debt a full consolidation could touch; the drift distribution above means
most of it cannot be removed by deletion, because the surviving copies differ.

The `ai` submodule has **no ruff gate in CI at all** (source plan §11.5, confirmed
unchanged at `fa23ae11`). §11 findings other than the baseline re-pin are carried as
follow-ups (§6.3).

### 2.8 Re-measurement at `fa23ae11` (post-D1-fix baseline) — historical

Everything the two D1 fix commits could change was re-measured at `fa23ae11`. The import
repairs touched 4 files and 12 import lines; nothing structural moved.

| Metric | `e08353d0` | `fa23ae11` | Note |
|---|---:|---:|---|
| Guard, as CI runs it | `New 0; known 0`, exit 0 | `New 0; known 0`, exit 0 | unchanged |
| Baseline `groupCount` / `generatedAt` | 0 / `2026-12-03T16:03:19Z` | 0 / `2026-12-03T16:03:19Z` | untouched |
| Per-root `.py` counts (all 31 roots) | — | **identical** | §2.4 |
| Mirror suffixes / files | 221 / 443 | **221 / 443** | unchanged |
| Byte-identical mirror groups | 0 | 0 | unchanged |
| Drift buckets | 14 / 15 / 38 / 154 | **identical** | unchanged |
| Root-pair signatures (16 distinct) | — | **identical** | §2.3 |
| `pkg_mera/core` external importers | 31 | 31 | *superseded — see §7.2's dated correction (measured **9 files / 9 sites** at `8f30abaa`, test files and the root's own tree excluded; an interim 13/20 claim was wrong and is retracted there)* |
| `tools/utilities` external importers | 37 | 37 | *superseded — see §7.2's dated correction (measured **27 files / 39 sites** at `8f30abaa`, test files and the root's own tree excluded)* |
| `pipelines/data_processing` external importers | 110 (177 lines) | **111 (183 lines)** | +1 from the journal repoint |
| `sourcing` external importers | 5 (8 lines) | **4 (6 lines)** | −1 from the journal repoint |
| `research` external importers | 30 | 30 | |
| `qa/validation` external importers | 34 | 34 | |
| Ruff, whole tree | 8,122 | **8,125** | +3: the fixes split import blocks and slightly restructured the shims |
| Ruff, mirror members | 2,016 / 301 files | 2,019 / 301 files | +3, same cause |

**Conclusion:** the D1 repairs were import-line-only and did not perturb the duplication
surface at all. The stage decomposition in §4 is therefore valid against either ref, and
§4.2.1's `110 vs 5` importer ratio is now **111 vs 4** — the direction argument is
unaffected, in fact stronger.

### 2.9 Test-suite state at the tip (from the sibling report, both refs identical)

| Metric | Value | Note |
|---|---|---|
| Orphaned test files | **15 files / 25 import lines / 15 distinct missing paths** | source plan's "30 / 44" **not** confirmed |
| Hard orphans (unresolvable, no escape hatch) | **7 files / 9 lines** | 4 `ai.data.raw.*` resolve via the main checkout's editable finder; 8 in `try/except ImportError` collect cleanly |
| Test files (excl. vendored) | **493** | source plan's "952" **not** reproduced |
| Test files (incl. vendored) | 714 | |
| Duplicated test basenames / redundant | **69 / 75** (excl. vendored) | source plan's "226 / 374" **not** confirmed |
| `qa/testing/legacy_tests/` | **deleted** by `97bdb06f` (47 paths: 44 `test_*.py` + 3 `__init__.py`) | nothing outside `pytest.ini` ever imported it |
| conftest files | **5, not 3** | |

---

## 3. Re-measurement protocol (anti stale-partition trap)

Source plan §12 rule, restated as an executable gate. Every stage below runs this
*before* computing its deletion list, and stops on mismatch.

### 3.1 The rule

A file list computed at ref A goes stale the moment the branch moves. A stage whose
deletion list was derived from a census taken at an earlier commit will silently delete a
file whose twin was already deleted, or miss a file that a parallel commit created.

### 3.2 The procedure

1. **Recompute the census at the tip the deletion will be based on.** Not
   `origin/staging`, not the last milestone, not the census used to *plan* the stage.
   Resolve the tip with `git rev-parse HEAD` inside a **detached worktree at that exact SHA**.
2. **Recompute the group list from blobs, not from any cached artifact.** The
   `mirror`/`group` script must read `git ls-tree -r -z HEAD` at that SHA. Any file list
   that is not blob-derived at the same SHA is inadmissible.
3. **Compare the recomputed group list against the list the stage was planned from.**
   Every group must match on: member paths, member count, and drift bucket.
4. **On any count mismatch, STOP.** Do not shrink the deletion list to match. Do not
   proceed on "the difference is only one file." Report:
   - the planned group,
   - the recomputed group,
   - the SHA difference between them,
   - which side changed.
   The stage waits for an owner ruling.
5. **Record the exact SHA** the deletion is based on in the commit message. A stage
   whose commit message does not carry the census SHA is not reviewable against this plan.

### 3.3 Why this is a gate and not a habit

PR #701's own history is the argument: eight stages landed on one branch over a long
window, and the census moved under them. Source plan §3's inventory is already stale
(measured at `62de0df9`). A stage that trusts a stale partition deletes on false evidence.

### 3.4 Concurrency constraint

A parallel Claude session (PID 2181207) is working in this repository. Every census runs in
a **private detached worktree** under `/home/vifi/pixelated/.qfixwt/priv/`. Never in the
main checkout. Never `git worktree prune`. Never commit or checkout in the main checkout;
read-only git there. Report immediately if any ref newer than `e08353d0` appears.
*(The `e08353d0` freshness tripwire is historical — the tip is now `8f30abaa`, five commits
past it. The worktree and worktree-prune rules are unchanged and still apply. See §3.4's
note: as of 2026-12-05T06:30Z the main checkout is on
`fix/journal-test-drift-and-lint-debt` @ `83b35a6c184e2d31936e0f5ddc0de25bc6b46d1f` with a
**clean** tree and is **8 commits ahead of `origin/staging`** — leave it alone, do not
stage, reset, stash or check out in it. *(A live moving target: the same note recorded
`894fc22b` + "clean tree" at 2026-12-05T05:10Z and `b349c93664c0e282b5279ffd4c3e6491b691c754`
+ DIRTY (` M training/run_wandb_paired_eval.py`) / 6 ahead mid-session; the branch advanced
again while this pass ran. All three readings are retained rather than deleted — re-probe
with `git -C <ai> rev-parse HEAD` and `git status --porcelain` before trusting any of
them.)*

---

## 4. Stage decomposition

### 4.1 How these stages differ from the source plan

The source plan's stages 1–10 were built on the §3 inventory at `62de0df9`. Measured at
`e08353d0`, **nine** of the roots those stages name have zero `.py` files:
`core/`, `tools/utilities/core/`, `api/`, `deployment/`, `services/`, `dataset_pipeline/`,
`lab/tests/`, `research/experiments/tests/`, `annotation_api/`. Those stages are **complete
and must not be reopened.** The stages below are derived solely from the 16 surviving
root-pair signatures (§2.3).

**There are 8 stage families, not 10.**

### 4.2 Stage list

| Stage | Family | Groups | Files | Drift `>100` / `21–100` / `7–20` / `1–6` | Canonical direction | Gate level |
|---|---|---:|---:|---|---|---|
| **S1** | `pipelines/data_processing ↔ sourcing` | 130 | 130 | see §4.2.1 | **`pipelines/data_processing`** (110 external importers vs 5) | heavy |
| **S2** | `pkg_mera/core ↔ tools/utilities` | 46 | 47 | 1 / 3 / 4 / 38 | **undecided** — see §7.2 | heavy |
| **S3** | `memory ↔ research` | 13 | 13 | 0 / 2 / 2 / 9 | **undecided** — see §7.3 | heavy |
| **S4** | `qa/testing ↔ tests` | 12 | 12 | 2 / 1 / 0 / 9 | **`qa/testing`** (relocation, 19 files per source plan §12) | medium |
| **S5** | `evals ↔ qa/validation` | 5 | 5 | 1 / 0 / 0 / 4 | **`qa/validation`** (34 external importers) | medium |
| **S6** | `monitoring ↔ qa/reports` | 3 | 3 | 1 / 1 / 0 / 1 | **undecided** — source plan excluded this family entirely; re-check §7.4 | medium |
| **S7** | `configs ↔ tools/scripts` + `configs ↔ triggers` | 4 | 8 | 1 / 1 / 0 / 2 | **undecided** | heavy |
| **S8** | Cross-family singletons (§2.3 bottom) | 6 | 6 | 3 / 0 / 0 / 3 | **undecided** — owner ruling required first | heavy |
| **S9** | `inference/deployment` residual | 0 | 8 | n/a | **DELETE** `inference/deployment/` (8 `.py`, 2 external importers) | heavy |

**Which of these are already shipped (measured 2026-12-04).** PR #701
(`afa4c0efb4a1c5c35b3c5277a4de3412d4b4d8f2`, squash-merged 2026-12-04T02:15:29Z) shipped
**S14 through S20 of the source plan's numbering** in one PR: **103 deleted `.py` + 124
modified, ≈ −24,800 lines** across 227 files. The stage identifiers in the table above
(S1–S9) are *this document's* re-derivation of the remaining work and are **not** the
source plan's S-numbers — do not read "S14–S20 shipped" as "S1–S9 rows above are
shipped." Nothing in the table above has shipped.

**The stages that remain are S1, S2, S3, S4, S5, S6, S7, S8 and S9** — every row of the
table, gated on the §7 decisions listed against each. Per §12 of the source plan and §3
of this document, the stale-partition trap still applies to each of them: the deletion
file-list must be recomputed at the tip the deletion will actually be based on, from a
blob-derived census at that exact SHA, and never carried over from this document's
`fa23ae11` figures. The re-measurement protocol in §3 is therefore still a gate on every
remaining stage, not a historical note.

`training` appears in 3 mirror groups (`utils/s3_dataset_loader.py`,
3-way `utils/ngc_resources.py`, `cli/tests/conftest.py`↔`training/tests/conftest.py`) but
the source plan states `training/` "will not be re-pointed." That is now a contradiction —
see §7.5. These three groups are **excluded from S1–S8 pending a ruling** and are listed
under §7.5 instead.

### 4.2.1 Stage S1 detail — `pipelines/data_processing ↔ sourcing`

The dominant family: 130 of 221 groups, 130 of 443 files, 473 + 468 = 941 of the 2,016
mirror-member ruff findings as measured at `e08353d0` (2,019 at `fa23ae11`).

**Why the direction is settled by the evidence:** `pipelines/data_processing` is imported by
**111** files tree-wide at `fa23ae11` (183 import lines); `sourcing` by **4** (6 lines).
At `e08353d0` it was 110 vs 5. Repointing importers onto
`pipelines/data_processing` is a 111-file change; onto `sourcing` it is a 4-file change
and would break 111.

**Conflict with the source plan:** source plan §8 lists `sourcing` vs
`pipelines/data_processing` as an **open, undecided** question. Measured importer counts
settle it on the static evidence. This plan proposes `pipelines/data_processing` as
canonical and flags the discrepancy in §7.1 rather than silently adopting either side.

**Named heavy groups in S1** (drift `>100`, require manual canonical selection, not
mechanical deletion):

| Suffix | Drift | Copies |
|---|---:|---|
| `youtube/processor.py` | 449 | `pipelines/data_processing`, `sourcing` |
| `journal/cli/config.py` | 220 | `pipelines/data_processing`, `sourcing` |
| `journal/mcp/server.py` | 49 | `pipelines/data_processing`, `sourcing` |
| `dataset_adapters/bbrd_adapter.py` | 86 | `pipelines/data_processing`, `sourcing` |
| `tests/test_bbrd_adapter.py` | 47 | `pipelines/data_processing/tests`, `sourcing/tests` |

### 4.2.2 Stage S2 detail — `pkg_mera/core ↔ tools/utilities`

46 groups / 47 files / 495 mirror-member findings. Drift distribution skews small
(38 of 46 groups are in the 1–6 bucket), which makes this the most mechanical family.
Both roots have zero-`.py` sub-roots remaining (`tools/utilities/core/` is empty).

**Critical aliasing hazard, measured:** `ai.pkg_mera/core/__init__.py` rewrites
`sys.modules["ai.pkg_mera.core.sourcing"]` to point at `ai.sourcing`. So
`ai.pkg_mera.core.sourcing.youtube.processor` **is** `ai.sourcing.youtube.processor` at
runtime — importing via the `pkg_mera` path executes the `sourcing` copy's source, not the
file at the `pkg_mera` path. Any deletion in this family that assumes path-equivalence is
wrong. Re-measure the actual `__file__` of every module before deleting (see §5.4).

### 4.2.3 Stage S3 detail — `memory ↔ research`

13 groups / 13 files / 207 findings. Undecided direction (§7.3). Measured importer counts:
`research` 30 files / 50 lines, `memory` 2 files / 2 lines — which nominally favours
`research`, but the source plan lists `memory/` vs `research/` as explicitly undecided and
the importer distribution may reflect an accident of history rather than a layout decision.
Owner ruling required.

### 4.2.4 Stage S4 detail — `qa/testing ↔ tests`

12 groups / 12 files / 166 findings, both sides almost entirely test files. This is a
**relocation** per source plan §12 (19 files into `qa/testing/`), not a deletion of
behaviour. The `qa/testing` side is the CI pytest scope
(`training/tests/ qa/testing/ tests/training/ --ignore=<4 files> -v --cov=.`), so the
canonical side is the one CI actually exercises.

Two of the 12 groups are conftest-related and are **blocked** — see §6.4 and §7.6:
`cli/tests/conftest.py`↔`training/tests/conftest.py` (196 lines of drift) and
`tests/conftest.py` as a suffix.

**PII evidence for this family (measured 2026-12-04).** The source plan's PIX-4240
warning is about the `pii_scrubber` family, not this one, but the measured state of that
family belongs beside the stage list because it is the concrete case where a deletion
direction silently drops a shipped safety rule. At `origin/staging` there are **four**
`pii_scrubber` paths — three module copies and one test — and **no two of the three
module copies share a blob**:

| path | lines | PIX-4240 hits | hit lines |
|---|---:|---:|---|
| `pkg_mera/core/pipelines/processing/pii_scrubber.py` | **483** | **2** | 13, 139 |
| `training/pii_scrubber.py` | 259 | 0 | — |
| `inference/services/security/pii_scrubber.py` | 130 | 0 | — |
| `qa/testing/safety/test_pii_scrubber_overlap.py` | 224 | 0 | — |

The two hits in the 483-line copy are the shipped rule itself — the URL-with-identifying-path
extension (line 13 is its docstring entry, line 139 its implementation comment) — not
incidental mentions. So the longest copy is the one carrying the rule, and the 130-line and
259-line copies carry none: collapsing onto either of those would silently drop the
PIX-4240 URL-with-path rule. Across the whole tree `PIX-4240` appears on 15 lines in 7
files, so this is the only `pii_scrubber`-family occurrence of the rule.

**The source plan's own figures for this pair (463-line copy carries it, 438-line copy
lacks it) are superseded** — the paths it measured (`pkg_mera/core/…`, `core/…`,
`tools/utilities/core/…`, `tools/utilities/…`) have since been deleted or collapsed by
#701, and no surviving copy is 463 or 438 lines. The *behaviour* the warning predicted
is confirmed; the numbers are stale. Whichever direction any future collapse takes, the
rule must survive it.

### 4.2.5 Stage S9 detail — `inference/deployment`

8 `.py` files, 2 external importers (`qa/testing/test_inference_integration.py`,
`tests/inference/test_pre_launch_validator_compliance.py`). The source plan §3 recorded 77;
the ratified decision is DELETE. Both importers are themselves in the `pytest.ini`
ignore list, which is the CI-parity reason this can land without a test regression — but
see §5.2: CI parity must be re-measured, not assumed.

**`infrastructure/` is not in this table.** 79 `.py` files, zero mirror participation, KEEP.

---

## 5. Gate definition (applies to every stage)

A stage is not complete until all six gates pass. Gates run in this order; a failure at
gate N blocks gate N+1.

### Gate 1 — Duplicate-module guard

```
python3 scripts/ci/check_duplicate_python_modules.py
```

Expect `New duplicate groups: 0`. Because the committed baseline is at `groupCount: 0`
(terminal, owner-ratified), this guard is **vacuous and cannot fail**. It is run for the
record only.

**The real gate is `regress96.py`:**

```
python3 regress96.py <repo> 4968cbac <branch-head>
```

Expect exit 0, `New duplicate groups: 0`, and a disposition of the 96 pre-branch groups
that is a superset of the measured `fully-deleted: 4 / shrunk-to-1: 92 / still: 0`.
**Any group that is `STILL-DUPLICATE`, or any group whose disposition is `grown`, fails
the gate.** Never run the guard with `--update`.

### Gate 2 — CI-parity pytest run

Use the CI scope exactly (`.github/workflows/ci.yml`, invokes pytest at line 49–54):

```
env -u NVIDIA_API_KEY -u LLM_API_KEY -u MUSE_API_KEY <timeout> \
  pytest training/tests/ qa/testing/ tests/training/ \
  --ignore=<4 files> -v --cov=. --cov-report=lcov
```

Measured baseline at the branch tip: **3,788 collected / 5 pre-existing errors**, with the
byte-identical pre-branch (`4968cbac`) state being 3,810 / 5. The 5 errors are pre-existing
environment breakage, not dedup fallout — selectolax, trl, a missing
`docs/training/…jsonl`, `flask_jwt_extended`, ebooklib.

**Pass condition:** collected count and error count both match the expected post-stage
values, and the error set is exactly these five. A bare `pytest` collects 5 test trees and
is **not** a valid substitute; it will measure the wrong collection surface.

### Gate 3 — Frozen ruff

```
uv run --frozen ruff check <changed paths>
```

Frozen only. Do not let ruff resolve a different version than the lockfile — CI and a
locally-resolved ruff disagree on isort order and the pre-commit hook's `ruff --fix` has
silently reverted CI-conforming edits (source plan §11.5 and repo history).

**Pass condition:** no new findings on the changed paths. The full tree is at 8,122
findings; the target is "no growth attributable to this stage," not zero findings.
`ai` has no ruff gate in CI, so this is a stage-local gate, not a CI gate.

### Gate 4 — D1 import-line gate

Static: every `from`/`import` line that named a deleted module must name a live module.
Verified by the isolated import probe — an `ai` symlink into the worktree plus a
`sitecustomize` that strips editable-install finders from `sys.meta_path`, with an explicit
assertion that `os.path.realpath(ai.__path__[0])` equals the worktree.

The editable-install finder hazard is not optional to work around: it maps `ai` to the
**main checkout**, and `data/raw/*` exists only there (gitignored, `.gitignore:177`), so a
non-isolated probe reports imports as healthy that are broken in a clean tree.

**Pass condition:** zero `ModuleNotFoundError` / `ImportError` on the touched import
surface. Measured stage-relevant failures at the tip are listed in §6.1 and must be zero
before the stage's final commit.

### Gate 5 — Dynamic-import and `patch()` grep (BEFORE any deletion)

Source plan §6: no file is deleted on a "no importer" verdict until the dynamic-import
sites are grepped. This runs **before** the deletion, not after.

```
grep -rn 'importlib\|__import__\|import_module\|mock\.patch\|patch(' \
  --include='*.py' <target paths>
```

The source plan records **91** dynamic-import sites tree-wide (**superseded — see
below**). Additionally `unittest.mock.patch` targets a module by *string path*, so a
textual importer search returns a false "no importers" for any patched module.

**Measured (sampling audit S21, delivered 2026-12-04).** The census of all six dynamic
import constructs (`importlib.import_module`, `__import__`, `importlib.reload`,
`importlib.util.find_spec`, `importlib.util.spec_from_file_location`,
`importlib.util.module_from_spec`) returns **100 records** — the source plan's **91
sites** figure is a differently-scoped, earlier count and is superseded. Of those 100,
**7 are `ai`-internal** and **every one of the 7 resolves to a module that exists** at
the tip (`INTERNAL-UNRESOLVED: 0`), so no dedup deletion has stranded an
`importlib`/`__import__` caller. The `computed` class (37 records) and
`file-path-load` (3 records) remain by construction unresolvable statically.

The string-target `patch` surface measures **251 sites** (`patch` 245 +
`monkeypatch.setattr` 6, all internal), of which only **25 targets begin with `ai.`**
— the source plan's **262** string-target figure counts that wider surface and is
superseded. Per-site verdicts: `BOUND-BUT-NOT-DEFINED-HERE` 148 /
`IMPLEMENTATION` 82 / `ABSENT` 21. A re-export-aware re-tally buckets the same 251 as
`reexported` 136 / `defined` 91 / `absent` 24 — a 3-site discrepancy confined to the
ABSENT bucket that the artifacts cannot resolve. **The 136 re-exported targets are the
operational hazard:** more than half of all internal patch sites bind a name only
reachable through an `__init__.py` (or module body) re-export, so collapsing or
deleting a re-exporting module turns those patches into no-ops against the wrong
object or a collection-time failure. Any collapse touching a re-exporting
`__init__.py` must be accompanied by repointing those 136 sites.

**Pass condition:** every dynamic-import site and every `patch()` string path that names
the deletion candidate is enumerated and re-pointed, or the candidate is removed from
the stage. Against the measured census: a deletion candidate is only clear when it is
not named by any of the 7 `ai`-internal dynamic-import records, the 25 `ai.`-prefixed
patch targets, or the 136 re-exported patch targets.

**Pass condition:** every dynamic-import site and every `patch()` string path that names
the deletion candidate is enumerated and re-pointed, or the candidate is removed from the
stage.

### Gate 6 — Blob/twin verification (the S2 aliasing gate)

Measured at this tip: `pkg_mera/core/__init__.py` rewrites
`sys.modules["ai.pkg_mera.core.sourcing"]` → `ai.sourcing`. Consequently
`ai.pkg_mera.core.sourcing.youtube.processor.__file__` is
`sourcing/youtube/processor.py`, **not** the file at the `pkg_mera` path.

**Pass condition:** for every module a stage deletes, the module is imported in the
isolated probe and its `__file__` is asserted to equal the path being deleted. If
`__file__` disagrees, the stage is deleting the wrong file and must STOP.

---

## 6. Follow-up commitments

### 6.1 Two import breakages to fix on THIS branch, now (in scope for #701)

> **STATUS: APPLIED.** `162a6dc7` fixed (a); `fa23ae11` fixed (b). Both landed
> mid-session (§2.1.1). The content below is retained as the record of what was found,
> what was verified, and what remains broken. See §2.8 for the post-fix measurements.

These are not follow-ups. They are live breakages at `e08353d0`, measured with the
isolated probe, and PR #701's own D1 gate (103/98 import lines verified clean on the
101 `e08353d0`-side touched by #701).

**Measured, in the isolated probe at `e08353d0`:**

| Module | Failure |
|---|---|
| `ai.pipelines.data_processing.journal.api` | `ImportError: cannot import name 'CommandHandlerService' from partially initialized module 'ai.pipelines.data_processing.journal.api.services.command_handler_service' (most likely due to a circular import)` |
| `ai.pipelines.data_processing.journal.api.services.command_handler_service` | `ModuleNotFoundError: No module named 'ai.pipelines.data_processing.journal.api.models.responses'` |
| `ai.pipelines.data_processing.journal.api.routers.training` | `ModuleNotFoundError: No module named 'ai.pipelines.data_processing.journal.api.models.responses'` |
| `ai.sourcing.journal.api` | same circular-import `ImportError`, via the `pipelines` copy |
| `ai.sourcing.journal.api.main` | `ModuleNotFoundError: ai.pipelines.data_processing.journal.api.models.responses` |
| `ai.sourcing.journal.api.services.command_handler_service` | `ModuleNotFoundError: No module named 'ai.sourcing.journal.cli.commands'` |
| `ai.sourcing.journal.cli.commands` | `ModuleNotFoundError` — module does not exist (`sourcing/journal/cli/` holds only `README.md`, `__init__.py`, `config.py`) |

#### Fix (a) — repoint `sourcing/journal/api/services/command_handler_service.py:22`

Current line 22:

```
from ai.sourcing.journal.cli.commands import CommandHandler
```

`ai.sourcing.journal.cli.commands` does not exist. `CommandHandler` is defined at
`pipelines/data_processing/journal/cli/commands.py:35` (verified by reading the file).
Repoint to:

```
from ai.pipelines.data_processing.journal.cli.commands import CommandHandler
```

Note this file already imports from the `pipelines` tree elsewhere (line 14,
`ai.pipelines.data_processing.journal.api.websocket.manager`; line 15,
`ai.pipelines.data_processing.journal.models.dataset_models`), so the repoint is
consistent with the file's existing direction.

#### Fix (b) — the three `sourcing/youtube/processor.py` shims

All three copies exist and are byte-identical in shape:
`pkg_mera/core/sourcing/youtube/processor.py`, `sourcing/youtube/processor.py`,
`tools/utilities/sourcing/youtube/processor.py` (2.9 KB each).

Their `_load_core_processor()` imports **both** `ChannelHunterConfig` and
`ChannelQualityThresholds` from `ai.pipelines.data_processing.youtube.models`.
`ChannelQualityThresholds` is defined there (`models.py:132`, a `BaseModel`);
`ChannelHunterConfig` is **not** — it is a `@dataclass` at
`pipelines/data_processing/youtube/api.py:164`. Measured: forcing the lazy loader in all
three copies fails identically with
`ImportError: cannot import name 'ChannelHunterConfig' from 'ai.pipelines.data_processing.youtube.models'`.

Required fix, two import blocks instead of one:

```
from ai.pipelines.data_processing.youtube.models import ChannelQualityThresholds
from ai.pipelines.data_processing.youtube.api import ChannelHunterConfig
```

**Applied by `fa23ae11`** — exactly this split, to all three copies, verified by re-probe:
`ai.sourcing.youtube.processor`, `ai.pkg_mera.core.sourcing.youtube.processor`, and
`ai.tools.utilities.sourcing.youtube.processor` all now import cleanly. Note
`162a6dc7` also repointed `pkg_mera/core/sourcing/youtube/processor.py`'s lazy target from
`ai.sourcing.youtube.processor` to `ai.pipelines.data_processing.youtube.processor` and
updated the two stale error/docstring strings — which is the right treatment given the
aliasing in §4.2.2 makes the `pkg_mera` copy's own source unreachable.

**Contradiction to the given ground truth — reported, not silently applied.** The brief
described the `pkg_mera/core/` copy as pointing at `ai.sourcing.journal.cli.commands`-style
split sources ("`ChannelHunterConfig` from `ai.pipelines.data_processing.youtube.models`,
`ChannelHunterConfig` from `ai.pipelines.data_processing.youtube.api`") and described the
copy as needing a split distinct from the other two. Measurement shows:

1. The `pkg_mera/core/` copy's source at its own path does read
   `from ai.sourcing.youtube.models import (...)` — but that module never executes, because
   `pkg_mera/core/__init__.py` aliases `ai.pkg_mera.core.sourcing` to `ai.sourcing`. In the
   isolated probe, `ai.pkg_mera.core.sourcing.youtube.processor.__file__` resolves to
   `sourcing/youtube/processor.py`, and its `_load_core_processor` source reads
   `from ai.pipelines.data_processing.youtube.models import (ChannelHunterConfig, ChannelQualityThresholds)`.
2. Therefore **all three copies fail at the same missing symbol**, and the fix is the same
   split for all three. The plan applies (b) uniformly. If the owner intended the
   `pkg_mera` copy to have a distinct fix, the aliasing in `pkg_mera/core/__init__.py` must
   be removed first — that is an owner decision, listed in §7.7.
3. Note the target path in the probe resolves through the `ai` symlink, so the failing
   module path reported by Python is the `pipelines/data_processing` one even when the
   offending source statement is the one at the `sourcing` path. This is §5 Gate 4's
   reason for existing.

### 6.2 Guard preservation (from §2.2)

**Status: RATIFIED and promoted (2026-12-04); SHIPPED 2026-12-05T04:37:57Z in PR #705
(`8f30abaa4cec4340ae4a6a439c37cde201f0407d`) — there is no remaining work.**

> **CORRECTION 2026-12-05T05:10Z.** The 2026-12-04 text below recorded
> `ds/regress96.py` (99 lines) as "to be shipped" and the frozen baseline as "absent from
> the repository at `origin/staging`". **Both statements are now false.** The promoted
> form shipped exactly as ratified: `scripts/ci/regress96.py` is **223 lines** at the tip
> and **creates no git worktree, prunes none and deletes nothing** (grep-confirmed: the
> only `worktree` mentions are the docstring, the `(worktree)` fallback label and the
> `worktree_paths()` walker), and `scripts/ci/frozen_baseline.json` is committed beside it
> with **`groupCount` 96 / `len(groups)` 96 / 202 paths / `generatedAt`
> `2026-12-03T07:25:36Z`** — the pre-#701 baseline at `4968cbac`, exactly as §2.2
> described. `.github/workflows/ci.yml` is now **71 lines** and the `duplicate-modules`
> job runs the guard then the regress guard in that order. Ratified policy is **BOTH**
> regression-only on every CI run **AND** a re-pin at each milestone (the re-pin is a new
> immutable file, never `--update`).
>
> The full measured table, the CI yaml excerpt and the `--diff-filter=A` evidence are in
> §2.2's SHIPPED block. The paragraph below is retained as the 2026-12-04 record.

**Status: RATIFIED and promoted (2026-12-04); implementation still outstanding.**
`ds/regress96.py` (99 lines) is to be shipped into `scripts/ci/` and wired into
`.github/workflows/ci.yml`, and
`scripts/ci/duplicate_python_modules_baseline.json` stays at `groupCount: 0`. **Never
`--update` the baseline.**

The two edits that were previously required before shipping are now done in the promoted
form (`regress96_promoted.py`): it **creates no git worktree, prunes none and deletes
nothing**, so the concurrency constraint (§3.4) is satisfied. The two forbidden calls
(`git worktree prune`, `git worktree remove`) are stripped. Its policy is **both**
regression-only on every CI run **and** a re-pin at each milestone (the re-pin is a new
immutable file, never `--update`). The guard is invoked
`--root . --baseline <frozen>`, where the frozen file is the pre-#701 96-group baseline
(202 paths, `generatedAt` `2026-12-03T07:25:36Z`) committed beside the script.

### 6.3 Source-plan §11 follow-ups (not stage work)

Carried forward, unchanged in substance from the source plan:

| # | Item | Status |
|---|---|---|
| 1 | `ai` suppression sweep — 35 `+` / 2 per-file ignores, `RUF100` ×13, every scanner's syntax swept | open |
| 3 | Packaging/CI hardening: `include=["*"]`, missing `training/dataflow_eval`, `Dockerfile:34`, inert `pytest.ini` ignores, no `testpaths` | open |
| 4 | `black --check .` at `bitbucket-pipelines.yml:45` unreachable | open |
| 5 | `ai` has no ruff gate at all | open; measured 8,122 findings at tip |

§11.2 (guard baseline re-pin via `--update`) is **superseded** by §2.2.

### 6.4 Orphaned test suites and conftest findings

From the sibling report, both refs identical:

- **15 orphan files / 25 import lines / 15 distinct missing paths.** Grouped by root cause:
  `ai.*` moved/deleted modules — 13 files / 23 lines
  (`ai.inference.inference_api`, `ai.inference.model_adapters`,
  `ai.inference.analytics_dashboard`, `ai.inference.crisis_intervention_detector`,
  `ai.inference.pipeline_orchestrator`, `ai.inference.safety_ethics_validator`,
  `ai.models.pixel_core.validation.*` ×5, `ai.data.raw.persistence`, `ai.data.raw.receipt`,
  `ai.training_corpus.rewrite_contracts`,
  `inference/api/techdeck_integration/communication/utils/validation`);
  `qa.reports.quality_improvement_tracker` — 2 files / 2 lines.
  All targets verified absent from the git tree at both refs. The
  `models/pixel_core/validation/` parent package does not exist at all.
- **Classification:** 10 collected / 5 ignored by `pytest.ini addopts` + root
  `conftest.py` `collect_ignore`. Of the 10 collected, 6 still *collect* because the
  missing imports sit in `try/except ImportError` with a local mock fallback or in
  unreached function bodies. So the practical hard-orphan count is **7 files / 9 lines**.
- **Two caveats that lower the practical count** (both measured): 4 orphans pointing at
  `ai.data.raw.*` resolve to the main checkout via the editable finder (`data/*` is
  gitignored, `.gitignore:177`), so they are not broken at runtime there; 8 orphans in
  `tests/` collect cleanly via their `try/except ImportError` fallback.
- **488 of 493 test files are imported by no other module.** Expected for pytest
  discovery. Not an actionable orphan class; recorded so the language "test a deleted
  module" is not conflated with it.
- **Conftests: 5 files, not 3.** `<repo>/conftest.py` (43 lines, 0 fixtures, 28
  `collect_ignore` entries) and `training/tests/conftest.py` (193 lines, 0 fixtures, a
  `pytest_collectstart` hook repairing peft/trl clobbering) are **load-bearing —
  consolidation is NOT safe now**. The only viable conftest change is a **move (not
  delete)** of six `cli/tests` fixtures out of `cli/tests/__init__.py` (182 lines) into a
  `conftest.py` of their own; deleting `cli/tests/conftest.py` breaks 57 of the 120 test
  functions in `cli/tests`.
- **Two suppression mechanisms, deliberate duplicates:** `pytest.ini` `addopts` (43
  `--ignore=` entries) and root `conftest.py` `collect_ignore` (28 entries). The conftest
  comment records that the workflow file could not be updated without `workflow` scope.

### 6.5 Other measured findings folded in

- **`qa/testing/legacy_tests/` deleted** by `97bdb06f` (47 paths: 44 `test_*.py` + 3
  `__init__.py`), an ancestor of `origin/staging`. Only `pytest.ini` ever referenced it;
  `git grep 'legacy_tests' 97bdb06f^` finds no other importer. The removal was clean and
  the source plan's note about the directory is historical only.
- **`e08353d0` is 4 violations tighter than `origin/staging`** (sibling PR-review report).
  Not restated further here; that report covers PR #700 substance which is out of scope.

---

## 7. Open decisions

Each item below blocks a stage or a gate. Nothing here is decided by this plan.

### 7.1 S1 direction — SETTLED on evidence, conflicts with the source plan

**Status: SETTLED (2026-12-04).** Measured: `pipelines/data_processing` **111** external
importers (183 import lines) vs `sourcing` **4** (6 lines) — the `fa23ae11` figures;
`e08353d0` measured 110 vs 5. Source plan §8 lists this as explicitly undecided, but the
importer distribution settles it on the static evidence:

- Repointing onto `pipelines/data_processing` touches 111 files; onto `sourcing` it
  touches 4 and would break the 111 importers of the canonical side.
- The 130-group `data_processing ↔ sourcing` mirror family is therefore one-directional
  on the static evidence (§4.2.1).

**Canonical: `pipelines/data_processing`.** No owner ruling is any longer requested on
direction; the conflict with the source plan is recorded, not silently adopted.

### 7.2 S2 direction — `pkg_mera/core` vs `tools/utilities`

**Status: still UNDECIDED.** 46 groups. `pkg_mera/core` has 31 external importers,
`tools/utilities` 37 — close enough that the counts do not decide it, and both roots are
legacy packages (`pkg_mera/__init__.py` describes itself as "legacy compatibility
package"). This remains **blocked on two things**, and the second is the harder one:

1. An owner ruling on direction.
2. **The `sys.modules` aliasing hazard.** `pkg_mera/core/__init__.py` rewrites
   `sys.modules["ai.pkg_mera.core.sourcing"]` → `ai.sourcing`, so the `pkg_mera` shim's
   own source import never executes (§4.2.2, §5 Gate 6). Any deletion in this family
   that assumes path-equivalence is wrong until that aliasing is removed. Until then a
   `pkg_mera`-path deletion cannot be mechanical and S2 cannot be proposed.

Explicitly: **this decision is NOT settled by the 31-vs-37 importer counts.** Do not let
the closeness of the figures be read as a tie to be broken by coin flip — the aliasing
hazard has to be resolved first regardless of which side wins.

> **DATED CORRECTION — 2026-12-05T05:10Z, re-checked 06:05Z, measured at `8f30abaa`.**
> The 2026-12-04 text above is retained verbatim. A fresh, more strictly-scoped census was
> run at the tip because the "31 vs 37" figures counted files **regardless of test status**
> and regardless of whether the importing file sits inside one of the two roots being
> compared.
>
> **The strict figures, unambiguously: `pkg_mera/core` 9 files / 9 import sites;
> `tools/utilities` 27 files / 39 import sites.** Both are the *same* measurement with the
> *same* filters, so they **are** directly comparable with each other — unlike the old
> 31-vs-37 pair. The gap is wide: `tools/utilities` has **three times** the importing files.
>
> **Definition used here.** Files counted: any `.py` in the tree whose *import statement*
> imports from the given root (`from … import …` / `import …` with an `ai.`-prefixed or
> bare `pkg_mera`/`tools` path), **excluding test files** (`tests/` directory, a
> `test_*.py` basename, or a `fixtures/` path segment) and **excluding the root's own
> tree** (a file under `pkg_mera/core/` importing `pkg_mera/core` is internal, not
> external). Vendored `tools/DataDesigner/` excluded from both. One identical script over
> `git grep` at `8f30abaa` produced both rows.
>
> | Root | New (2026-12-05, tests + own tree excluded) | Old (2026-12-04, all files) |
> |---|---:|---:|
> | `pkg_mera/core` | **9 files / 9 sites** | 31 files / 35 sites |
> | `tools/utilities` | **27 files / 39 sites** | 37 files / 51 sites |
>
> **⚠ SELF-CORRECTION (2026-12-05T06:05Z).** An earlier version of this block asserted
> "`pkg_mera/core` 13 files / 20 sites". **That figure was wrong and could not be
> reproduced.** Nine exclusion-filter combinations were swept across the whole matrix
> (test-exclusion: strict / `test_`-basename-only / `tests/`-dir-only / none; own-tree:
> on/off); **no combination yields 13 files / 20 sites.** The strict definition above gives
> **9 / 9**. For auditability, the nine `pkg_mera/core`-importing files, with line numbers:
>
> | File | Line |
> |---|---:|
> | `memory/gates/crisis_detector.py` | 16 |
> | `memory/gates/review_queue_api.py` | 11 |
> | `pipelines/data_processing/processors/safety_processors.py` | 37 |
> | `research/gates/pii_redactor.py` | 14 |
> | `research/prioritization_service.py` | 8 |
> | `tools/utilities/pipelines/privacy_content_gates.py` | 64 |
> | `tools/utilities/pipelines/processing/transcript_quality_pipeline.py` | 9 |
> | `training/configs/stage_configs/mcp_config.py` | 13 |
> | `training/utils/s3_dataset_loader.py` | 16 |
>
> Note the two `tools/utilities` files: they sit *outside* `pkg_mera/core`, so they count
> as external `pkg_mera/core` importers under the stricter scope even though they belong to
> the compared family. They are also the only two files in this table that are themselves
> inside `tools/utilities`.
>
> **Content completeness over the family (also measured at `8f30abaa`).** The two roots
> share **53 same-relative-suffix files**, of which **only 2 are byte-identical**
> (`pipelines/quality/__init__.py`, `pipelines/schemas/__init__.py`) and exactly **6** are
> `__init__.py`. Neither tree is a subset of the other:
>
> | Metric | `pkg_mera/core` | `tools/utilities` |
> |---|---:|---:|
> | `.py` files | **89** | **119** |
> | Lines (`str.splitlines`) | **24,300** | **34,563** |
> | Files only in this root | **36 files / 3,459 lines** | **66 files / 14,161 lines** |
>
> Across the **53 shared suffixes** the length comparison splits **24** (`pkg_mera/core`
> longer) / **7** (`tools/utilities` longer) / **22** (equal line count) — and those 22
> equal-line pairs include the 2 byte-identical ones, so all 51 differing pairs are
> covered. All 53 shared suffixes: `pkg_mera/core` longer on 24, `tools/utilities` on 7,
> equal-line on 22; the 22 equal-line pairs still differ in bytes.
>
> **What this is: EVIDENCE, NOT A RULING.**
>
> - Neither tree is a subset of the other, on any of the three axes (suffix coverage,
>   byte identity, line length). The family is a **genuine fork**, not one tree with
>   redundant copies attached.
> - The **46-groups figure describes same-suffix *pairs*, not collapsible duplicates.**
>   Of the 53 shared suffixes only 2 are byte-identical; the remaining 51 have diverged in
>   content. "Keep one, delete one" is not available for any of them on this evidence.
> - The importer gap (9 vs 27) is wide and, being like-for-like, is the strongest
>   directional signal in this section — but it is a *consequence* of the fork (both sides
>   have importers, and `tools/utilities` has more), so it still does not settle direction
>   on its own.
> - The §4.2.2 aliasing hazard stands unchanged and still independently blocks any
>   mechanical `pkg_mera`-path deletion.
> - **No direction is adopted here.** The orchestrator makes the ruling; this block exists
>   so the ruling is made on measured, tip-dated figures rather than on the 2026-12-04
>   31-vs-37 pair.

### 7.3 S3 direction — `memory` vs `research`

Source plan §8 lists this as undecided. Measured importers: `research` 30, `memory` 2.
**Status: evidence favours `research` (30 vs 2).** Needs a ruling; the plan does not adopt
`research` on the count alone.

### 7.4 S6 — `monitoring` vs `qa/reports`, 3 surviving groups

The source plan excluded this family entirely and recorded that `monitoring/` would not be
collapsed with `qa/reports/`. Measured: `monitoring/` has shrunk 37 → 4 `.py` files, and
only 3 suffixes remain
(`observability.py` 678 drift, `safety_monitor_integration.py` 27). **Ruling requested:**
does the standing exclusion still cover these 3, or are they now in scope?

### 7.5 `training/` is no longer duplicate-free — contradicts the source plan

Measured: `training` has 463 `.py` files (the source plan's §3 recorded 379) and
participates in 3 mirror groups:

| Suffix | Drift | Members |
|---|---:|---|
| `utils/s3_dataset_loader.py` | 234 | `pkg_mera/core`, `training` |
| `utils/ngc_resources.py` | 58 | `pkg_mera/core`, `tools/utilities`, `training` (3-way) |
| `tests/conftest.py` | 196 | `cli/tests`, `training/tests` |

Source plan §3/§7 asserts `training/` has "0 cross-refs into any duplicated tree" and that
`training/` will not be re-pointed. **Status: KEPT (2026-12-04).** The exclusion stands as
recorded — `training/` is not admitted into the plan and these 3 groups stay open, so
S1/S2 do **not** gain a third member each. The measurement above still stands as the
reason the source plan's assertion is wrong, but the owner's ruling is to keep the
exclusion anyway rather than to re-scope the plan.

**S5 / S6 / S7 / S8 remain undecided or as previously recorded** (§7.4, §7.6, and the
stage table in §4.2): S6's standing exclusion question and S8's cross-family-singleton
ownership are both still open. Only 7.1 (S1 direction) and 7.8
(`journal.api.models.responses`) have moved to settled/resolved since this document was
authored; 7.2 (S2) is explicitly still undecided, and 7.3 (S3) has evidence but no ruling.

### 7.6 Cross-family singletons (S8) — no named owner

6 groups whose members sit under root pairs the source plan's family table does not
contain: `inference/services ↔ research`, `qa/validation ↔ tools/scripts`,
`configs ↔ tools/scripts` (also counted in S7), `annotation/api ↔ inference/services`,
`annotation/api ↔ cli`, `cli ↔ training`.

The three heaviest are behavioural candidates with large drift:
`api.py` 779 (`inference/services`↔`research`),
`dataset_validation.py` 722 (`qa/validation`↔`tools/scripts`),
`main.py` 470 (`annotation/api`↔`cli`). **Ruling requested** on which family owns the
canonical copy before S8 is proposed.

### 7.7 D1(b) aliasing — decide the `pkg_mera` shim's fate

Per §6.1(b): all three youtube shims fail on the same missing symbol, and the
`pkg_mera` copy's own source never executes because `pkg_mera/core/__init__.py` aliases
`ai.pkg_mera.core.sourcing` → `ai.sourcing`. **Ruling requested:** apply the uniform split
to all three (this plan's proposal), or first remove the aliasing and fix the `pkg_mera`
copy's own import as a distinct change.

### 7.8 `journal.api.models.responses` — RESOLVED by PR #703

**Status: RESOLVED (2026-12-04, PR #703, `ec830a43`).** The record-not-fix verdict below
is retained as the diagnosis that led to the fix; the fix itself has landed and is
verified at the current `origin/staging` tip.

Verified by measurement at `ec830a43` *(re-verified identically at the current tip
`8f30abaa`, where `git grep -n 'models\.responses' origin/staging -- '*.py'` still returns
**0 hits** and `git ls-tree -r origin/staging | grep -c 'responses\.py$'` still returns
**0** — #704/#705 touched no journal module)*:

- `git grep -n 'models\.responses' origin/staging -- '*.py'` → **0 hits** (was 2 at
  `e08353d0`/`fa23ae11`).
- `git ls-tree -r origin/staging | grep -c 'responses\.py$'` → still **0**. The module
  never existed; it did not have to be created.
- **Both routers now import the canonical module:**
  - `pipelines/data_processing/journal/api/routers/training.py:17` →
    `from ai.pipelines.data_processing.journal.api.models.common import ErrorResponse`
  - `sourcing/journal/api/routers/training.py:12` →
    `from ai.pipelines.data_processing.journal.api.models.common import ErrorResponse`
- Zero surviving references to the deleted module anywhere in the tree.

The original diagnosis, retained as the record: no `responses.py` existed anywhere in
the tree at either ref (`git ls-tree -r e08353d0 | grep -c 'responses\.py$'` → 0), and no
`class ErrorResponse` existed under `journal/api/models/responses.py`;
`ErrorResponse` is defined at `pipelines/data_processing/journal/api/models/common.py:29`
and re-exported from that package's `__init__.py`. The stale import was live at
**both** refs in two files:

- `pipelines/data_processing/journal/api/routers/training.py:17`
- `sourcing/journal/api/routers/training.py:18`

The `sourcing` copy is reachable at runtime because
`sourcing/journal/api/routers/__init__.py` imports `training` inside
`create_api_router()` and includes it in `api_router`. **This is a live breakage in PR
#701's own D1 surface and is included in §6.1 as fix (a')**, since fix (a)'s repoint of
`sourcing/journal/api/services/command_handler_service.py` does not resolve it.

#### Fix (a') — STILL OPEN, re-measured at `fa23ae11` — **RESOLVED by PR #703 (`ec830a43`)**

`git grep 'models\.responses' fa23ae11 -- '*.py'` reports **both** lines unchanged, and
`git ls-tree -r fa23ae11 | grep -c 'responses\.py$'` is still **0**. Re-probe at `fa23ae11`:
*(**SUPERSEDED 2026-12-05T05:10Z:** fix (a') is **no longer open** — PR #703
(`ec830a435724ecd42e48a9ed4289ca10613c99dd`, 2026-12-04T17:13:56Z) shipped the two-line
fix shown below. See §7.8's own `**Status: RESOLVED (2026-12-04, PR #703, `ec830a43`)**`
header. The measurements in this subsection are retained as the `fa23ae11` record that
motivated the fix.)*

| Module | Failure |
|---|---|
| `ai.pipelines.data_processing.journal.api` | `ModuleNotFoundError: No module named 'ai.pipelines.data_processing.journal.api.models.responses'` |
| `ai.sourcing.journal.api.services.command_handler_service` | `ImportError: cannot import name 'CommandHandlerService' from partially initialized module 'ai.pipelines.data_processing.journal.api.services.command_handler_service' (most likely due to a circular import)` |
| `ai.sourcing.journal.cli.commands` | `ModuleNotFoundError` — module still absent; `sourcing/journal/cli/` holds only `README.md`, `__init__.py`, `config.py` |

Note that after `162a6dc7`, `ai.sourcing.journal.api.services.command_handler_service`
now fails on the **`pipelines`** copy rather than its own line — proof that its repoint
was correct and that the remaining root cause is the shared `models.responses` import.

Required fix, two lines:

```
# pipelines/data_processing/journal/api/routers/training.py:17
from ai.pipelines.data_processing.journal.api.models.common import ErrorResponse

# sourcing/journal/api/routers/training.py:18
from ai.pipelines.data_processing.journal.api.models.common import ErrorResponse
```

`ErrorResponse` is defined at `common.py:29` and already re-exported from that package's
`__init__.py` (line 14 and `"ErrorResponse"` in `__all__`), so this is a pure path
correction with no symbol change.

**The verdict needs restating:** the source of the circular-import `ImportError` reported
for `ai.pipelines.data_processing.journal.api` is the same missing
`models.responses`, surfaced as a partially-initialized-module error. So the two
`training.py` router lines are the root cause of four of the seven §6.1 failures.

### 7.9 `SettingsError: cors_origins` — corrected: real, env-dependent, and the port is source-parity only

**Status: CORRECTED by measurement (2026-12-04).** This section previously recorded the
claim as **NOT reproducible** and requested a reproducer. Both halves of that are now
superseded: the failure **is** reproducible, and — critically — **the earlier claim that
"the canonical side has the fix" is REFUTED.**

The corrected finding:

- `sourcing/journal/api/config.py` has **no** `parse_cors_origins` validator; the
  canonical `pipelines/data_processing/journal/api/config.py` does.
- With a bare `CORS_ORIGINS=http://x`, the `sourcing` copy raises
  `SettingsError: error parsing value for field "cors_origins" from source "EnvSettingsSource"` —
  **and the canonical copy raises identically.** Measured at pydantic-settings
  **2.15.0**: all three variants (original shim / ported-fix shim / canonical) raise for
  `http://x`, and all three accept the JSON form `["http://x"]`.
- **Root cause:** `EnvSettingsSource.prepare_field_value` **JSON-decodes `list[str]`
  fields before any field validator runs**, so `parse_cors_origins` executes **zero
  times** for a bare string. Reproduced directly against a standalone
  `/tmp/sj_cfg.py`. It is not a #701 artifact — the field and default predate it — but it
  is a real latent defect in the `sourcing/` shim *and equally in the canonical copy.*

**Consequence for PR #703, which has now landed (`ec830a43`):** the validator was ported
to `sourcing/journal/api/config.py` (+15 lines), and that port is **source-parity only,
NOT a behaviour change.** It makes the shim read like its twin without altering what
either accepts. Porting it required hoisting `import json` to module level, since the
canonical's function-local import trips ruff `PLC0415`.

**PR #704 (MERGED 2026-12-05T04:10:06Z as
`5eb898511fa6eafc85d35f5bdfbed6c7baf4f5b5`, written below as "OPEN, not merged at the
time of writing") additionally adds
`extra="ignore"` to the `model_config` of **both** journal `config.py` files
(`pipelines/data_processing/journal/api/config.py` and
`sourcing/journal/api/config.py`, verified at branch tip `fix/post-dedup-leftovers` @
`2809572b`). That is a separate change from the parity port and *(written below as "not yet
in `origin/staging`")* it **is** in `origin/staging` now — see the SUPERSEDED note below.
*(**SUPERSEDED 2026-12-05T05:10Z:** PR #704 **has merged** — squash-merged as
`5eb898511fa6eafc85d35f5bdfbed6c7baf4f5b5`, parent `ec830a43` (#703) — so the
`extra="ignore"` change **is** in `origin/staging` now. `2809572b` itself is not an
ancestor of `origin/staging`; the merged content lives in `5eb89851`. The paragraph above
is retained as the 2026-12-04 measurement record.)*

### 7.10 Test-coverage policy for deletion stages

Source plan §8 leaves test-coverage policy open. Concretely unresolved: when a stage
deletes a module that a `tests/` or `qa/testing/` file tests, does the test file get
deleted with it, re-pointed at the canonical copy, or left to fail? The 12 `qa/testing ↔
tests` groups (S4) are where this bites first, and the answer changes S4 from a
relocation into a deletion.

### 7.11 `annotation/api` — 5 `.py`, 2 mirror groups, no source-plan family

`annotation/api` appears in S8 signatures (`↔ inference/services`, `↔ cli`) and has 7
external importers, but the source plan's family table has no entry for it. Needs an owner.

---

## Appendix A — Measurement commands

Run from a private detached worktree at `e08353d0`
(e.g. `/home/vifi/pixelated/.qfixwt/priv/gcdoc-e08353d0`). `HOME`/names under
`/home/vifi` and `/home/vivi` transpose between tool calls in this environment; always
resolve paths inline with `ls -d /home/*/pixelated/ai`.

| Measurement | Command |
|---|---|
| Guard, as CI runs it | `python3 scripts/ci/check_duplicate_python_modules.py` |
| Baseline blob at a ref | `git show <ref>:scripts/ci/duplicate_python_modules_baseline.json` |
| Independent guard vs pre-branch baseline | `python3 ds/regress96.py <repo> 4968cbac e08353d0` |
| Blob census (duplicate groups) | `python3 /tmp/gcdoc_census.py <worktree>` |
| Per-root `.py` counts | `git ls-tree -r HEAD --name-only \| grep '^<root>/.*\.py$'` |
| Mirror suffix census | `python3 /tmp/gcdoc_mirror.py <worktree>` |
| Drift per mirror group | `python3 /tmp/gcdoc_drift.py <worktree>` |
| External importers per root | `python3 /tmp/gcdoc_importers.py <worktree>` |
| Ruff, whole tree (frozen) | `uv run --frozen ruff check .` |
| Ruff, mirror members only | `python3 /tmp/gcdoc_ruff_files.py <worktree>` |
| Isolated import probe | `python3 /tmp/gcdoc_probe.py <worktree> <module>...` |
| Lazy-loader probe (youtube shims) | `python3 /tmp/gcdoc_lazy.py <worktree>` |
| CI-parity pytest | `pytest training/tests/ qa/testing/ tests/training/ --ignore=<4 files> -v --cov=. --cov-report=lcov` |

Scripts live in `/tmp/gcdoc_*.py` for the session; the guard, the census, the mirror and the
drift scripts are the ones that must be preserved into `scripts/ci/` alongside `regress96.py`
if the re-measurement protocol of §3 is to be executable by anyone but this author.

## Appendix B — Script used for the isolated import probe (Gate 4)

`/tmp/gcdoc_probe.py` builds a throwaway root containing an `ai` symlink to the target
worktree plus a `sitecustomize.py` that drops every meta-path finder whose `repr()`
contains `editable`, then imports each named module under `PYTHONPATH=<root>` with
`NVIDIA_API_KEY`/`LLM_API_KEY`/`MUSE_API_KEY` unset. It asserts nothing itself; the child
script asserts `os.path.realpath(ai.__path__[0]) == <worktree>` before importing, so a
result that silently resolves to the main checkout is a failure, not a pass.

---

## Post-S21 status and corrections (2026-12-04, extended 2026-12-05T05:10Z)

This section supersedes the in-place corrections scattered above and records where the
campaign now stands. It is appended rather than rewritten into §2 so that the original
`fa23ae11` measurements — and the figures this document previously carried that
measurement contradicted — stay visible as history.

**Merge ledger** (in merge order; #701–#703 on 2026-12-04, #704–#705 on 2026-12-05):

| PR | Squash-merged (UTC) | Commit | Note |
|---|---|---|---|
| #701 | 2026-12-04T02:15:29Z | `afa4c0efb4a1c5c35b3c5277a4de3412d4b4d8f2` | S14–S20: 103 deleted `.py` + 124 modified, ≈ −24,800 lines |
| #702 | 2026-12-04T06:23:28Z | `9b97c11b95290f612d16b1b97b7f22e2b8d63ec8` | S21 — repaired the two import paths #701 broke |
| #703 | 2026-12-04T17:13:56Z | `ec830a435724ecd42e48a9ed4289ca10613c99dd` | current `origin/staging` tip *at the 2026-12-04 write-up* — superseded as tip by #704 on 2026-12-05T04:10:06Z |
| #704 | 2026-12-05T04:10:06Z | `5eb898511fa6eafc85d35f5bdfbed6c7baf4f5b5` | "fix: post-dedup leftovers — env isolation, journal api imports, evals shim, lint" — 16 files, +118/−33. Its parent is `ec830a43` (#703). The branch head that carried it, `2809572b` (`fix/post-dedup-leftovers`), is **not** an ancestor of `origin/staging` — #704 was squash-merged. **Superseded as tip by #705** on 2026-12-05T04:37:57Z. Its own branch tip `2fbe7f2c` is likewise **not** on `origin/staging` (same tree `74fda5e80…`, different commit object — this is #705's branch tip, not #704's) |
| #705 | 2026-12-05T04:37:57Z | `8f30abaa4cec4340ae4a6a439c37cde201f0407d` | "ci(dedup): keep the duplicate-modules gate non-vacuous after the zero baseline (#705)" — 3 files, +148/−1: `scripts/ci/regress96.py` (+161), `scripts/ci/frozen_baseline.json` (+213), `.github/workflows/ci.yml` (+2/−1). **Current `origin/staging` tip.** Its PR branch tip `2fbe7f2c81dd06db7a27495fb07bd22c6d278e95` shares tree `74fda5e804b3852144c82316a644c0eaffff0304` with `8f30abaa` but is **not** itself on `origin/staging` |

`9b97c11b` (#702) is a verified ancestor of `ec830a43` (#703). **#703's tree equals
`81d89096`'s** — verified: `ec830a43^{tree}` == `81d89096^{tree}` ==
`c9bda0cddf7127662faa76582aebfde4a046df6c`.

**Current `origin/staging` tip: `8f30abaa`** (2026-12-05T04:37:57Z,
`ci(dedup): keep the duplicate-modules gate non-vacuous after the zero baseline (#705)`).
*(The 2026-12-04 sentence that stood here read `**Current \`origin/staging\` tip: \`ec830a43\`**
(2026-12-04T17:13:56Z, \`fix(dedup): repair the two journal.api imports and port the
cors_origins validator (S21)\`)` and is retained verbatim above in the merge ledger and the
UPDATE block below. `ec830a43` remains PR #703's squash-merge commit — a permanent
historical fact — but it is no longer the tip; it is the parent of `5eb89851` (#704), which
is the parent of `8f30abaa` (#705).)*
Every `fa23ae11`-based figure above remains valid because #702 and #703 were import-line
and validator-port changes only; the duplication surface did not move.

> **UPDATE 2026-12-05T05:10Z.** The 2026-12-04 paragraph above is now historical: the tip
> is **`8f30abaa`** (#705). `ec830a43` (#703) is the parent of `5eb89851` (#704), which is
> the parent of `8f30abaa` (#705). **Re-confirmed at the tip:** every `fa23ae11`-based
> duplication figure in this document still holds, because #704 and #705 touched no mirror
> tree. The only structural additions are the two `scripts/ci/` guard artifacts (#705),
> which changed the file count by +1 and did not perturb the duplication surface.

**Terminal duplicate state — 2026-12-04 measurement at `ec830a43` (retained, re-anchored):**

**Re-anchor 2026-12-05T06:30Z:** the baseline blob is **byte-identical** at `ec830a43`,
`5eb89851` and `8f30abaa` (all 79 bytes, sha256 `83df808f6e7e5439444b1074c521efff4cec23065…`),
so the four rows below are true at every one of those refs. The **`.py` count row is the
one that differs** — see the authoritative table below (2,743 at `ec830a43` and
`5eb89851`, **2,744** at `8f30abaa`).

| Metric | Value |
|---|---|
| Duplicate groups | **0** |
| Redundant instances | 0 |
| Baseline `groupCount` | 0 |
| Baseline `generatedAt` | `2026-12-03T16:03:19Z` |
| `.py` files in tree | **2,743** (2,136 excluding vendored `tools/DataDesigner/`) |

**Terminal duplicate state — re-measured 2026-12-05T05:10Z at `8f30abaa` (authoritative):**

| Metric | Value |
|---|---|
| Duplicate groups | **0** |
| Redundant instances | 0 |
| Baseline `groupCount` | 0 |
| Baseline `generatedAt` | `2026-12-03T16:03:19Z` (untouched) |
| `.py` files in tree | **2,744** (2,137 excluding vendored `tools/DataDesigner/`) |
| Increase over `ec830a43` | **+1** — exactly `scripts/ci/regress96.py` (223 lines), added by #705 |
| `scripts/ci/regress96.py` | **in the repository** (blob `13b55c79a0`) |
| `scripts/ci/frozen_baseline.json` | **in the repository** (blob `c64d5c3e7`): 96 groups / 202 paths, `generatedAt` `2026-12-03T07:25:36Z` |
| Superproject pin (`origin/staging:ai`) | **`8f30abaa4cec4340ae4a6a439c37cde201f0407d`**, via PR #7279 (`85a7d9f60bc901dc8e35791dcb5e51bff8d940bb`, squash-merged 2026-12-05T04:47:54Z) |
| Superproject pin is current | **yes** — `origin/staging` pins the true tip, 0 commits behind. **Do not open a second pin-bump PR.** The only open superproject PR still modifying the `ai` gitlink is #7273 (`ci/autofix-changed-files`, OPEN), which pins `07928e928ded978db26217dafeb0733f473f5e84` — a merge commit on `fix/journal-test-drift-and-lint-debt`, **not** an ancestor of `origin/staging` (verified: `merge-base --is-ancestor` rc=1) and **not** a pin-bump |
| Local `ai` main checkout | `fix/journal-test-drift-and-lint-debt` @ `83b35a6c184e2d31936e0f5ddc0de25bc6b46d1f`, **clean** tree, **8 commits ahead of `origin/staging`** (2026-12-05T06:30Z, probed three times for stability) — recorded, not touched. Earlier readings retained at §3.4: `894fc22b` (clean) at 05:10Z; `b349c936` (dirty, 6 ahead) mid-session; local `staging` is at `5eb89851`, 1 behind |

Verified directly at the tip: the committed baseline is `groupCount` 0 / `generatedAt`
`2026-12-03T16:03:19Z` / `groups` length 0; `git ls-tree -r --name-only origin/staging |
grep -c '\.py$'` = **2,744**; the guard-census over the non-vendored, non-`__init__`
subset finds **0 duplicate groups / 0 redundant instances**; and
`git -C /home/vivi/pixelated rev-parse origin/staging:ai` = `8f30abaa…`. The
duplicate-modules guard is therefore vacuous by design and stays that way; the
`regress96` promotion in §2.2/§6.2 **has shipped** and is what keeps the gate
non-vacuous.

**Delivered sampling audit:** `/home/vifi/ds/sampling-audit-s21.md` (25,505 B / 475
lines) — the owner-required T1–T4 audit over the post-#701 tree, delivered 2026-12-04.
Every corrected figure in this document is traceable to it, and its own contradiction list
is reproduced verbatim rather than silently reconciled.

**Contradictions this document previously carried, now resolved by measurement:**

1. **"37 mirror groups differing by >100 lines, 16 of them
   `monitoring/`↔`qa/reports/`."** Measured: **16 groups in the `>100` bucket in total**
   (of 217 groups / 438 files), and **only one of them** — `observability.py`, 686
   changed / 515 code-only lines — is the `monitoring/`↔`qa/reports/` pair. The 547-line
   median is not reproduced anywhere; the census maximum is 908 lines.
2. **"91 dynamic-import sites."** Measured: **100 records** across all six dynamic import
   constructs. Differently-scoped figures; the measured 100 is operative.
3. **"262 string-target `patch("ai.…")` lines."** Measured: **251 sites**
   (`patch` 245 + `monkeypatch.setattr` 6, all internal), of which only **25 targets begin
   with `ai.`**. Differently-scoped figures; the measured 251 is operative.
4. **`pii_scrubber` "463-line copy carries PIX-4240, 438-line copy lacks it."** Measured:
   **four** surviving paths — 130 / 483 / 224 / 259 lines — and none is 463 or 438. The
   predicted *behaviour* holds (only `pkg_mera/core/pipelines/processing/pii_scrubber.py`
   carries the rule, 2 hits at lines 13 and 139); the numbers were stale because the
   paths they were measured on no longer exist.
5. **T1's verdict split was absent.** Measured over all 217 groups: **SAFE-TO-COLLAPSE
   139 / NEEDS-OWNER-DECISION 62 / DIVERGENT-DO-NOT-COLLAPSE 16.** This replaces the
   bucket-only reading and is what actually gates a deletion.
6. **"T1 metrics" load failure and "T3 classification conflict"** are audit-internal
   artifact defects, reported not resolved: `t1-verdict-metrics.json` is a JSON *list*
   the loader read as a dict, and `t3-final.json` vs `t3-classified.json` label the same
   seven `ai`-internal records differently. Every figure above is taken from the
   text artifacts, not the failing JSON.
7. **"T4 ABSENT count" disagrees between the two T4 artifacts** — 21
   (`BOUND-BUT-NOT-DEFINED-HERE` 148 / `IMPLEMENTATION` 82 / `ABSENT` 21) vs 24
   (`reexported` 136 / `defined` 91 / `absent` 24) — a 3-site discrepancy the artifacts
   cannot resolve. Both tallies cover the same 251 sites. The 21 are pre-existing test
   debt (patches against `scripts/__init__.py` and `triggers/__init__.py`) and predate
   the campaign.

**Newly settled since this document was authored:** §7.1 S1 direction is SETTLED on
evidence (`pipelines/data_processing`, 111 vs 4 importers); §7.8
`journal.api.models.responses` is RESOLVED by PR #703 (zero surviving references);
§7.9 `SettingsError: cors_origins` is CORRECTED (reproducible, and the canonical side
raises identically — the #703 port is source parity only, not a behaviour change);
§7.5's `training/` exclusion is KEPT; the `regress96` guard design is RATIFIED,
promoted **and shipped in #705** (§2.2, §6.2). §7.2 (S2) remains explicitly **undecided**,
blocked on the `sys.modules` aliasing hazard — and, since 2026-12-05, blocked on an owner
ruling that the fresh evidence in §7.2's dated correction shows must be made on the fork
evidence, not on importer counts. **§7.2's dated correction records evidence, not a
decision; the orchestrator makes the ruling.**
