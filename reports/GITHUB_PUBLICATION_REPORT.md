# GitHub Publication Report

**Date:** 2026-12-30  
**Repository:** `https://github.com/rehaannazir/SLM-ToolGate` (private)  
**Publication branch:** `release/v2.0.0-publication`  
**V1 tag:** `v1.0.0` → `bc5c9c1`  
**V2 tag:** `v2.0.0` → `bf304f3`

This report tracks the 16 publication items and separates **completed** work
from **blocked/pending** work. It is updated after remote actions; remote state
is reported only after confirmation from Git/API responses.

## Status summary

- **Completed locally:** all release documentation, README upgrade, V1/V2
  annotated tags, branch integration of remote history, file/secret/licensing
  audit, packaging completeness fix, and local validation.
- **Blocked / not permitted without further approval:** redistribution of
  benchmark-derived `data/`, `models/`, and `results/`, public visibility
  change, and resolution of third-party paper/EDA PDF terms. These are not
  publication defects; they are preserved restrictions.
- **Remote publication:** **completed and confirmed** — publication branch and
  annotated tags pushed; pull request **#1** opened and left open for review;
  GitHub releases for `v1.0.0` and `v2.0.0` created with exact titles; remote
  `main` remains unchanged at `d83ad2d`. See Items 14–16 below and URLs in
  “Remote confirmation”.

## 16 publication items

| # | Item | Status | Evidence / notes |
|---:|---|---|---|
| 1 | Preserve frozen research and policy unchanged | **Completed** | `LightGBM C → Platt → group_crc_alpha_0.05`, `alpha=0.05`, `lambda=0.17501723653727247`, execute iff `p_fail <= lambda`. No model retraining/refit, threshold/split/label/result rewrite, or frozen file modification. `src/gate/` and `configs/` have zero diff V1→V2; 119 frozen Phase 1–4 files verify unchanged. |
| 2 | Verify V1 and V2 candidates and create distinct annotated tags | **Completed** | `v1.0.0` annotated tag peels to `bc5c9c1`; `v2.0.0` annotated tag peels to `bf304f3`; distinct commits and V1 ancestor of V2. See `VERSION_HISTORY.md`, `GITHUB_RELEASE_AUDIT.md`. |
| 3 | Preserve remote `main` history and integrate without force-push | **Completed locally** | Remote `origin/main` (`d83ad2d`, commits `a787ac8` + `d83ad2d`) merged on publication branch with `--allow-unrelated-histories` at `36798ed`; remote-only papers/placeholders preserved; early remote notebooks archived under `archive/remote-main-20261112/`. Remote `main` itself unchanged pending PR review. |
| 4 | Create `reports/GITHUB_RELEASE_AUDIT.md` | **Completed** | Local/remote Git audit, A–H file classification, excluded-artifact inventory, secret/path/binary/duplicate/licensing audit, packaging correction, and visibility restrictions. |
| 5 | Create `VERSION_HISTORY.md` and `CHANGELOG.md` | **Completed** | Release lineage, distinct tags, remote merge history, V1/V2 changes, frozen invariants, explicit non-changes. |
| 6 | Create V1/V2 overviews | **Completed** | `docs/version-1/V1_OVERVIEW.md` and `docs/version-2/V2_OVERVIEW.md` document V1 research foundation and V2 engineering/ToolGuard refinement, preserving limitations and scope. |
| 7 | Create artifacts/data setup and full excluded inventory | **Completed** | `docs/ARTIFACTS_AND_DATA_SETUP.md` and `docs/EXCLUDED_ARTIFACTS_INVENTORY.csv`: 215 excluded files / 170,163,889 bytes under `data/` (74), `models/` (13), `results/` (128), with expected paths, sizes, SHA-256, provisioning, and source-only behavior. No restricted artifacts force-added. |
| 8 | Upgrade root `README.md` | **Completed** | Professional entry point with overview, objective/problem, architecture + Mermaid ML pipeline, V1/V2 links, V2 features, verified results, all ten real screenshots, quick start/install, structure, docs index, reproducibility/tests, limitations, licensing/data restrictions, citation. |
| 9 | Audit every tracked/untracked file and fix packaging scope | **Completed** | 227 tracked files classified A–H; 215 ignored artifact files classified E–G; no secrets/temp tracked. Audit found unanchored `data/` rule hiding `src/slm_toolgate/data/`; fixed to `/data/`/`/models/`/`/results/` and added the two source files to the publication branch. |
| 10 | Secrets, local paths, logs, ZIPs, caches, large binaries, duplicates | **Completed** | Secret scan: 0 findings. No tracked `.env`/keys/secrets; backup ZIP is outside repo and ignored; caches ignored. 8 historical reports retain local Windows path references as preserved evidence; new docs use placeholders. One tracked >500 KB file (`papers/pdfs/...crc.pdf`, pre-existing remote); duplicates only expected empty `.gitkeep` blobs. |
| 11 | Preserve licensing/data restrictions and private visibility | **Completed (restrictions preserved)** | MIT for original work; benchmark-derived data/models/results not relicensed and excluded; third-party paper/EDA PDFs excluded from MIT claim. Repo remains private; **public redistribution/visibility change remains blocked pending verified upstream and third-party permission.** |
| 12 | Prepare polished release notes with exact titles | **Completed** | `docs/releases/V1_RELEASE_NOTES.md` — **SLM-ToolGate V1 — Research Foundation**; `docs/releases/V2_RELEASE_NOTES.md` — **SLM-ToolGate V2 — Engineering and ToolGuard Refinement**. Both state V2 improves engineering/application over frozen research and does not add live Qwen generation or external tool execution. |
| 13 | Re-run current validation (not reused stale results) | **Completed locally** | See “Current validation” below: 200 tests passed, 608/608 fresh inference, Streamlit smoke test, both notebooks, compilation, docs/link/screenshot/tag/secret/licensing checks. Commands were executed on the publication tree after the packaging fix and final documentation edits. |
| 14 | Rebuild artifact manifest and verify all entries | **Completed locally** | `python scripts/build_artifact_manifest.py` rebuilt `artifacts/manifest.json` with **301 entries**; `python scripts/verify_artifacts.py` verified **301/301** entries. |
| 15 | Push publication branch and annotated tags; create/verify PR; preserve remote `main` | **Completed** | Branch `release/v2.0.0-publication` pushed (publication commit `89596aa`); annotated tags `v1.0.0` (`c9a3cda`, peels to `bc5c9c1`) and `v2.0.0` (`cb840a4`, peels to `bf304f3`) pushed and verified by `git ls-remote` + API. PR **#1** open: https://github.com/rehaannazir/SLM-ToolGate/pull/1 (head → `release/v2.0.0-publication`, base → `main`). Remote `main` remains `d83ad2d`; PR not merged/force-pushed. |
| 16 | Create GitHub releases with exact V1/V2 titles and verify remote | **Completed** | Releases created and verified via authenticated GitHub API: **SLM-ToolGate V1 — Research Foundation** (`v1.0.0`): https://github.com/rehaannazir/SLM-ToolGate/releases/tag/v1.0.0 ; **SLM-ToolGate V2 — Engineering and ToolGuard Refinement** (`v2.0.0`): https://github.com/rehaannazir/SLM-ToolGate/releases/tag/v2.0.0 . Both non-draft, non-prerelease; `v2.0.0` is latest. Remote `main` unchanged pending PR review. |

## Current validation

Validation was run from the repository root with `PYTHONDONTWRITEBYTECODE=1` and
`PYTHONIOENCODING=utf-8` on the publication tree after the packaging fix and
documentation updates. Results are updated in place as final checks complete:

| Command / check | Result |
|---|---|
| `python scripts/build_artifact_manifest.py` | **PASS** — wrote `artifacts/manifest.json` with **301 entries** across 14 categories |
| `python scripts/verify_artifacts.py` | **PASS** — **301/301** entries verified (SHA-256 + byte size) |
| `python scripts/check_repository.py` | **PASS** — **8/8** checks: 80 required paths; 173 relative links across 25 core docs; no secrets; architecture boundary; config consistency; 119 frozen files; 301/301 manifest |
| `python scripts/verify_fresh_inference.py` | **PASS** — **608/608** locked-test records, 0 decision mismatches, 0 probability mismatches; max raw diff `0.000e+00`, max calibrated diff `0.000e+00` |
| `python scripts/run_tests.py` | **PASS** — **200 passed** in 80.22s (after fixing two README phrase checks and rebuilding the manifest) |
| `python scripts/smoke_test_streamlit.py` | **PASS** — headless Streamlit server healthy, health endpoint `ok`, app root HTTP 200 |
| `python scripts/run_notebooks.py` | **PASS** — both maintained notebooks executed in temporary copies (4 + 5 code cells, 0 errors) |
| `python -m compileall -q app.py src/slm_toolgate tests scripts` | **PASS** — exit 0 |
| Docs/README/version links, ten screenshot files, tag/commit checks, large-file/secret/licensing checks | **PASS** — documented in `reports/GITHUB_RELEASE_AUDIT.md`; annotated tags distinct and peeled to expected candidates |
| Packaging completeness | **PASS** — root `data/`, `models/`, `results/` remain ignored; `src/slm_toolgate/data/__init__.py` and `data_repository.py` are tracked on the publication branch |

## Remote confirmation

- Remote repository: `https://github.com/rehaannazir/SLM-ToolGate` (private;
  default branch `main`).
- Remote `main` after publication: `d83ad2d74927632be3ced40477b365b706aa6193`
  (unchanged).
- Remote publication branch: `release/v2.0.0-publication`, pushed from local
  publication commit `89596aa`; subsequent report-only update is pushed to the
  same branch and reflected in PR #1.
- Remote annotated tag refs:
  - `refs/tags/v1.0.0` → tag object `c9a3cdaab10059115d6df8a80648598adedacda1`
    → commit `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585`.
  - `refs/tags/v2.0.0` → tag object `cb840a46a463e064bbdb40dd44df28dfc126c7a4`
    → commit `bf304f3459b956eddd368ab7584287604f7a1e0a`.
- Pull request: **#1**, state `open`, URL
  `https://github.com/rehaannazir/SLM-ToolGate/pull/1`.
- Releases: `v1.0.0` and `v2.0.0`, both non-draft/non-prerelease; latest is
  `v2.0.0`; titles verified with exact em dash (`U+2014`) via GitHub API.
- Remote history integration was pushed as a new branch; no force-push and no
  rewrite of remote `main` occurred.

## Blocked items and restrictions

1. **Public benchmark-derived artifacts:** `data/`, `models/`, and `results/`
   remain excluded. A source-only checkout is not fully runnable for ToolGuard,
   fresh inference, or the full research test suite until authorized local
   artifacts are provisioned per `docs/ARTIFACTS_AND_DATA_SETUP.md`.
2. **Repository visibility:** the repository is private and no visibility change
   was made. Public release requires separate verification of BFCL/Gorilla
   provenance/licensing, human label adjudication, and third-party PDF terms.
3. **Third-party literature/reference PDFs:** `papers/pdfs/angelopoulos_etal_2024_crc.pdf`
   and `docs/references/EDA_Original_Report.pdf` are preserved but not claimed
   under the project MIT license.
4. **Scientific scope limitations (not release blockers):** single frozen split;
   CRC does not control the conditional failure rate among executed calls;
   Phase 5A is synthetic feature-level schema drift only; Phase 5C is blocked
   with zero Llama predictions; Phase 3 repeated-split audit remains deferred;
   ToolGuard does not generate live Qwen responses or execute external tools.
5. **Candidate tag packaging note:** the `v2.0.0` tag remains on the validated
   candidate commit `bf304f3`; the publication branch adds the missed
   `src/slm_toolgate/data/` package and the finalized docs/manifest. The
   publication branch/`main` is the complete runnable source line.
