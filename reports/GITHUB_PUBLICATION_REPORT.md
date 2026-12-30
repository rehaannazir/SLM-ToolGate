# GitHub Publication Report

**Date:** 2026-12-30  
**Repository:** https://github.com/rehaannazir/SLM-ToolGate (private)  
**Replacement method:** direct `main` replacement with verified
`--force-with-lease` after fetch; no PR; no merge of old remote folders.

This report records the 12 required final-report items. Remote status was
updated only after confirmation from Git and GitHub API responses. The direct
replacement commit is `4a75967daf71f95743d560e24b81349264beff64`; this report
is synchronized in a documentation-only follow-up commit on `main`.

## 1. Previous GitHub structure

The previous remote default branch `main` was
`d83ad2d74927632be3ced40477b365b706aa6193` (`adding research paper of CRC by
Angelogous, 2024`) with parent `a787ac8` (`Initial commit`). It contained an
unrelated old starter structure:

```text
.gitignore
README.md
requirements.txt
data/splits/.gitkeep
notebooks/01_bfcl_data_preparation.ipynb
notebooks/02_qwen_inference.ipynb
papers/README.md
papers/notes/template.md
papers/pdfs/.gitkeep
papers/pdfs/angelopoulos_etal_2024_crc.pdf
src/.gitkeep
```

This old tree is not merged into the replacement. It is retained only as local
backup reference `refs/backup/remote-main-before-replace` and in the external
temporary backup outside the repository.

## 2. Current local structure

The current local project is the single source of truth, rooted directly at the
repository root with no nested `SLM-ToolGate/SLM-ToolGate/` folder. Its tracked
architecture is:

```text
.github/                 CPU-only GitHub Actions workflow
.streamlit/              Dark theme and headless server config
artifacts/               Deterministic SHA-256 artifact manifest
configs/                 project/model/features/crc YAML
docs/                    Guides, screenshots, version overviews, release notes,
                         artifact setup and excluded inventory
notebooks/               Maintained ToolGuard walkthrough/evidence notebooks
reports/                 Research, audit, QA, redesign, and publication reports
scripts/                 Validation, manifest, notebook, smoke-test helpers
src/                     Frozen Phase 1–5 scripts, src/gate RiskGate, and
                         modular src/slm_toolgate application packages
tests/                   Frozen research tests + ToolGuard tests
README.md
VERSION_HISTORY.md
CHANGELOG.md
DATA_CARD.md
REPRODUCIBILITY.md
LICENSE
app.py
pyproject.toml
requirements.txt
.gitignore
.gitattributes
```

The working tree has 218 tracked files. Obsolete remote-only paths (`papers/`,
`archive/remote-main-20261112/`, old starter notebooks, `data/splits/.gitkeep`,
`src/.gitkeep`) are not part of the new tree.

## 3. Files uploaded

The replacement uploads the committed local project tree: **218 tracked files**
covering application/research source, configuration, tests, scripts, notebooks,
screenshots, reports, release/version documentation, and the deterministic
artifact manifest. The uploaded manifest describes 301 tracked deliverables
across 14 categories.

## 4. Files excluded and reasons

- `data/` — 74 benchmark-derived files (raw BFCL-derived Qwen run data, audit,
  interim/processed cohorts, splits, derived tables): excluded because upstream
  BFCL/Gorilla licensing and redistribution provenance are unverified.
- `models/` — 13 trained model/calibrator joblib artifacts: excluded because
  they are derived benchmark artifacts not cleared for redistribution.
- `results/` — 128 generated research output files: excluded because they are
  derived from restricted benchmark content and remain available only through
  authorized local provisioning.
- `.env`, credentials, API keys, virtual environments, `__pycache__`,
  `.pytest_cache`, temporary files, backup ZIPs, and local machine-specific
  configuration: excluded by `.gitignore` / not tracked.
- Old remote `papers/` PDF and starter notebooks: not used by the current
  project architecture and not included in the replacement tree.

Total explicit excluded artifact inventory: **215 files / 170,163,889 bytes**
under `data/`, `models/`, `results/`; paths, sizes, and SHA-256 hashes are in
[`docs/EXCLUDED_ARTIFACTS_INVENTORY.csv`](../docs/EXCLUDED_ARTIFACTS_INVENTORY.csv).
No restricted artifact is force-added.

## 5. New local commit SHA

`4a75967daf71f95743d560e24b81349264beff64` — **`chore: publish complete
SLM-ToolGate V2 project architecture`**. It is a linear descendant of the V2
candidate `bf304f3` and includes the V1/V2 documentation, README, release
audit, publication report, packaging correction (tracking
`src/slm_toolgate/data/` and anchoring ignore rules to `/data/`, `/models/`,
`/results/`), and rebuilt manifest. The synchronized report is committed in a
documentation-only follow-up on `main`.

## 6. V1 and V2 tag SHAs

Both tags are annotated and point to distinct verified local milestones:

| Tag | Annotated tag object | Peeled commit | Title |
|---|---|---|---|
| `v1.0.0` | `c9a3cdaab10059115d6df8a80648598adedacda1` | `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585` (`bc5c9c1`) | **SLM-ToolGate V1 — Research Foundation** |
| `v2.0.0` | `cb840a46a463e064bbdb40dd44df28dfc126c7a4` | `bf304f3459b956eddd368ab7584287604f7a1e0a` (`bf304f3`) | **SLM-ToolGate V2 — Engineering and ToolGuard Refinement** |

Both tag refs already exist on the remote with matching SHAs and are verified
without overwriting existing remote tags. The V2 tag remains on the validated
candidate commit; the new `main` commit is the complete runnable source line.

## 7. Previous remote HEAD

`d83ad2d74927632be3ced40477b365b706aa6193` (`refs/heads/main` before
replacement), saved locally as
`refs/backup/remote-main-before-replace`.

## 8. New remote HEAD

`4a75967daf71f95743d560e24b81349264beff64` on `refs/heads/main`, replacing
`d83ad2d74927632be3ced40477b365b706aa6193` entirely. The follow-up commit
containing this report-sync update is a documentation-only descendant on
`main`; it changes no source, tag, or research artifact.

## 9. Push result

**Success.** `git push --force-with-lease=refs/heads/main:d83ad2d74927632be3ced40477b365b706aa6193 origin HEAD:refs/heads/main` exited 0 and reported `d83ad2d...4a75967 HEAD -> main (forced update)`. No branch protection or repository setting was changed or bypassed. No allowed old remote contents were merged into the new tree.

## 10. Remote verification result

Confirmed from `git ls-remote`, a fresh fetch, authenticated GitHub API, and a
separate temporary clone under `%TEMP%/SLM-ToolGate_remote_verify_20261230`:

- Remote repository remains **private**; default branch is `main`.
- Remote `main` commit is `4a75967daf71f95743d560e24b81349264beff64`, message
  `chore: publish complete SLM-ToolGate V2 project architecture`.
- Local and remote tree hashes both equal
  `2d0c4d91d6f8a22bf7dc7d7ad957ea223e821287`; `git ls-tree -r --name-only HEAD`
  and `origin/main` both contain **218 files** with no `papers/`, `archive/`,
  `data/`, `models/`, or `results/` legacy/restricted artifacts.
- The separate clone checked out `4a75967`, has no nested `SLM-ToolGate/`
  directory, has 218 tracked files, and has a clean working tree.
- Remote annotated tags verified: `v1.0.0` tag object
  `c9a3cdaab10059115d6df8a80648598adedacda1` peels to
  `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585`; `v2.0.0` tag object
  `cb840a46a463e064bbdb40dd44df28dfc126c7a4` peels to
  `bf304f3459b956eddd368ab7584287604f7a1e0a`.
- GitHub Releases exist and are non-draft/non-prerelease with exact em-dash
  titles: **SLM-ToolGate V1 — Research Foundation**
  (https://github.com/rehaannazir/SLM-ToolGate/releases/tag/v1.0.0) and
  **SLM-ToolGate V2 — Engineering and ToolGuard Refinement**
  (https://github.com/rehaannazir/SLM-ToolGate/releases/tag/v2.0.0); latest is
  `v2.0.0`. Release notes bodies were synchronized with the current
  `docs/releases/` files.
- Cleanup from the earlier publication attempt: obsolete PR **#1** was closed
  and obsolete remote branch `release/v2.0.0-publication` was deleted; no new
  PR was created. Remote now has only `main` and the two release tags.

## 11. GitHub repository URL

https://github.com/rehaannazir/SLM-ToolGate

## 12. Any remaining blockers

- **No publication blocker for private source replacement.**
- **Public visibility / redistribution remains blocked pending permission:**
  BFCL/Gorilla data/model provenance and licensing, human label adjudication,
  and terms for the externally supplied
  `docs/references/EDA_Original_Report.pdf` are unresolved. The repository
  remains private and no visibility setting is changed.
- **Scope limitations preserved:** ToolGuard does not generate live Qwen
  responses for arbitrary prompts or execute external tools; CRC does not
  control the conditional failure rate among executed calls; Phase 5A is
  synthetic feature-level schema drift only; Phase 5C remains blocked; the
  Phase 3 repeated-split audit remains deferred.
- **Source-only checkout limitation:** `data/`, `models/`, and `results/` are
  excluded intentionally; full app inference/tests require authorized local
  provisioning per `docs/ARTIFACTS_AND_DATA_SETUP.md`.
