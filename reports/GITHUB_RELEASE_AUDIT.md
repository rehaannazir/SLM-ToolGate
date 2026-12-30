# GitHub Release Audit

**Audit date:** 2026-12-30  
**Repository:** `rehaannazir/SLM-ToolGate` (GitHub, currently private)  
**Default branch target:** `main`  
**Release tags:** `v1.0.0` → `bc5c9c1`; `v2.0.0` → `bf304f3`  
**Publication mode:** direct replacement of the existing default branch with
the current local project; old remote folders are not merged or preserved in
the new tree.  
**Overall finding:** **The current local project is ready for direct
source-only publication as a private repository.** This audit does **not**
approve changing repository visibility or redistributing benchmark-derived
material.

## 1. Git history and remote state

### Local source lineage

The publication commit is based directly on the verified local V2 lineage, not
on the unrelated remote `main` commits:

```text
5022cb7  Baseline: frozen Phase 5 research repository and local configuration  [local baseline]
   └── bc5c9c1  Add ToolGuard Streamlit app, service layer, docs, tests, manifest, and validation reports  [v1.0.0]
          └── bf304f3  Redesign ToolGuard UI and modularize application layer  [v2.0.0]
                 └── publication commit  chore: publish complete SLM-ToolGate V2 project architecture  [main]
```

- `bc5c9c1` is an ancestor of `bf304f3`; V1 and V2 are distinct commits.
- Annotated local tag `v1.0.0` peels to
  `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585`.
- Annotated local tag `v2.0.0` peels to
  `bf304f3459b956eddd368ab7584287604f7a1e0a`.
- `git diff --stat bc5c9c1 bf304f3 -- src/gate configs` is empty: the frozen
  gate implementation and configuration mirrors did not change between V1 and
  V2.
- Both tags were already present on the remote with matching annotated tag
  objects and peeled commits; they are not overwritten by this replacement.

### Remote state before replacement

- Authenticated GitHub API confirmed the repository is **private**, default
  branch `main`, with `admin`, `push`, and `maintain` permissions for the
  authenticated account.
- `origin` is `https://github.com/rehaannazir/SLM-ToolGate.git`.
- The previous `origin/main` was
  `d83ad2d74927632be3ced40477b365b706aa6193` (`adding research paper of CRC by
  Angelogous, 2024`), with parent `a787ac8` (`Initial commit`). Its tree
  contained an obsolete starter structure:
  - `.gitignore`, `README.md`, `requirements.txt`
  - `data/splits/.gitkeep`
  - `notebooks/01_bfcl_data_preparation.ipynb`,
    `notebooks/02_qwen_inference.ipynb`
  - `papers/README.md`, `papers/notes/template.md`, `papers/pdfs/.gitkeep`,
    `papers/pdfs/angelopoulos_etal_2024_crc.pdf`
  - `src/.gitkeep`
- A local backup reference was saved before replacement:
  `refs/backup/remote-main-before-replace` →
  `d83ad2d74927632be3ced40477b365b706aa6193`.
- The old remote-only files were also copied to an external temporary backup
  archive outside the repository; they are not part of the new `main` tree.

### Direct default-branch replacement

- The old remote history is **not merged** into the current project. The clean
  publication commit is a linear descendant of the local V1/V2 lineage.
- The previous remote `main` tree is intentionally replaced, not combined.
  Obsolete remote-only folders (`papers/`, archived starter notebooks, old
  placeholder files, and old root documents) are absent from the new project
  tree.
- Replacement uses `git push --force-with-lease=refs/heads/main:<previously-
  fetched-remote-sha> origin HEAD:refs/heads/main` after a fresh fetch, with the
  exact expected old SHA `d83ad2d74927632be3ced40477b365b706aa6193`.
- The repository itself is not deleted; branch protection is not disabled and
  repository settings are not changed. If GitHub rejects the lease or branch
  protection, the push stops and the blocker is reported rather than bypassed.

## 2. Packaging correction discovered during publication audit

Review of the Git index found that the V2 candidate commit `bf304f3` did not
contain `src/slm_toolgate/data/__init__.py` or
`src/slm_toolgate/data/data_repository.py`. The unanchored `data/` line in
`.gitignore` matched the nested source package path as well as the repository
root artifact directory. Local tests passed because the files existed on disk,
but a clean clone of the candidate would have been incomplete.

Correction included in the publication commit:

- Anchored the artifact ignore rules to the repository root:
  `/data/`, `/models/`, `/results/`.
- Added `src/slm_toolgate/data/__init__.py` and
  `src/slm_toolgate/data/data_repository.py`.
- Verified that root `data/`, `models/`, and `results/` artifacts remain
  ignored, while `src/slm_toolgate/data/` is tracked.

The annotated `v2.0.0` tag remains at the validated candidate commit
`bf304f3`; the new `main` publication commit is the complete runnable source
line. This correction changes no research artifact.

## 3. File classification and Git scope

Every tracked publication-tree file and every excluded local artifact was
classified. Final tracked source tree: **218 files**.

| Category | Meaning | Count | Git status |
|---|---|---:|---|
| **A** | Safe original source, configs, scripts, tests, workflows, notebooks, repository metadata, manifest | 123 | Tracked |
| **B** | Original project documentation, root policies, guides, references, version/release/setup docs | 21 | Tracked |
| **C** | Research reports, audit/QA reports, report tables/figures, excluded-artifact inventory | 64 | Tracked |
| **D** | Real browser screenshots in `docs/screenshots/` | 10 | Tracked |
| **E** | Third-party benchmark-derived data/derived tables | 74 | Ignored under `data/` |
| **F** | Trained model/calibrator joblib artifacts under `models/` | 13 | Ignored |
| **G** | Generated research outputs under `results/` | 128 | Ignored |
| **H** | Secrets, keys, tokens, local logs, caches, backup archives | 0 tracked | Excluded/ignored; backups kept outside repository |

Detailed category accounting:

- **A (123):** `src/` 81, `tests/` 20, `scripts/` 8, `configs/` 4, root source
  metadata/entry points 5 (`.gitattributes`, `.gitignore`, `app.py`,
  `pyproject.toml`, `requirements.txt`), `.github/` 1, `.streamlit/` 1,
  `artifacts/manifest.json` 1, and maintained `notebooks/` 2.
- **B (21):** root docs/policies 4 (`README.md`, `DATA_CARD.md`,
  `REPRODUCIBILITY.md`, `LICENSE`), release history docs 2
  (`VERSION_HISTORY.md`, `CHANGELOG.md`), existing `docs/` guides 8,
  `docs/references/` 2 (`EDA_Original_Report.pdf`, `EDA_Extracted_Text.txt`),
  and version/release/setup Markdown 5.
- **C (64):** existing `reports/` 61 + new
  `reports/GITHUB_RELEASE_AUDIT.md` and
  `reports/GITHUB_PUBLICATION_REPORT.md` 2 +
  `docs/EXCLUDED_ARTIFACTS_INVENTORY.csv` 1.
- **D (10):** `docs/screenshots/01_overview.png` through
  `10_system_diagnostics.png` (real headless-browser captures; see
  `reports/UI_REDESIGN_AND_QA.md`).
- **E (74):** untracked benchmark-derived files under `data/`: raw BFCL-derived
  Qwen run files, audit/interim/processed cohorts, splits, and derived tables.
  These are not tracked and not uploaded.
- **F (13):** `models/lightgbm/` 3, `models/random_forest/` 3,
  `models/logistic_regression/` 3, `models/phase3/` 4.
- **G (128):** all files under `results/`, including Phase 2–5 outputs, replay
  outputs, manifests, tables, and figures. The host-specific
  `results/phase5/schema_drift/schema_drift_summary.json` is excluded from the
  deterministic artifact manifest but remains inside ignored `results/`.
- **H (0 tracked):** no `.env`, key, token, credential, private-key, local log,
  temporary file, or backup archive is tracked. Local Python/pytest caches are
  ignored. External backups remain outside the repository.

The complete 215-file excluded-artifact inventory (paths, byte sizes, SHA-256)
is [docs/EXCLUDED_ARTIFACTS_INVENTORY.csv](../docs/EXCLUDED_ARTIFACTS_INVENTORY.csv);
provisioning and key expected hashes are in
[docs/ARTIFACTS_AND_DATA_SETUP.md](../docs/ARTIFACTS_AND_DATA_SETUP.md).

## 4. Secret and personal-data scan

A text scan of tracked files and untracked non-ignored publication files covered
private-key headers, GitHub tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`,
`github_pat_`), OpenAI-style keys, AWS access key IDs, Slack tokens, and generic
long secret/password/token assignments.

| Check | Result |
|---|---|
| Private key blocks | 0 |
| GitHub tokens / PATs | 0 |
| OpenAI-style keys | 0 |
| AWS access keys | 0 |
| Slack tokens | 0 |
| Generic secret assignments | 0 |
| Tracked `.env` / `.streamlit/secrets.toml` / key files | 0 |
| Runtime secret requirement | None; offline CPU-only project |

**Local path references:** 8 historical report/audit files contain
machine-specific Windows path references from the original local research
execution: `reports/00_REPOSITORY_AUDIT.md`, `reports/05_EDA_REPORT.md`,
`reports/DATASET_AUDIT_REPORT.md`, `reports/FINAL_EXECUTION_REPORT.md`,
`reports/NEXT_STEPS.md`, `reports/RESTRUCTURING_CHANGELOG.md`,
`reports/UI_AND_ARCHITECTURE_AUDIT.md`, and
`reports/audits/DATASET_VALIDATION_REPORT.md`. These are historical research
evidence, not credentials, and are preserved unmodified. New public-facing
README/setup/version documents use placeholder paths (`path\to\SLM-ToolGate`)
rather than a personal machine path. The Git credential for the maintainer is
stored by Git Credential Manager outside the repository and is not tracked.

**Backup and temp check:** the original pre-redesign workspace backup archive
exists outside the repository in the maintainer's temporary directory
(50,675,487 bytes, SHA-256
`ec107d9d6fa6754a132742bfa86874516dcf254e755759c58de5b22fb1727b55`), contains
375 files, and is not tracked or included in any release. Its stored
`results/phase5/schema_drift/schema_drift_summary.json` matches the pre-test
workspace file; this is used only to restore host-specific formatter output
after test runs if needed. A separate temporary archive preserves the removed
old remote-only files and is also outside the repository.

## 5. Large binaries, duplicates, and generated material

- **No tracked file exceeds 500 KB.** The largest tracked binary is
  `docs/references/EDA_Original_Report.pdf` (402,119 bytes). The ten screenshots
  are under 0.25 MB each.
- No lockfiles, backup ZIPs, model binaries, datasets, old paper PDFs, or
  generated result tables are tracked.
- No duplicate content hashes were found among tracked files after removing the
  obsolete remote placeholder files.
- The ignored local raw archive
  `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_COMPLETE_outputs.zip` remains
  untracked under the anchored `/data/` rule.
- Old remote files removed from `main` remain recoverable from the local backup
  reference and the remote prior history until replacement; they are not part
  of the replacement tree.

## 6. Licensing, provenance, and visibility

- Original project code, documentation, and original figures are released under
  the repository [LICENSE](../LICENSE) (MIT).
- Third-party benchmark-derived data, trained model artifacts, and derived result
  files are **not relicensed** and remain excluded from Git. Upstream BFCL/Gorilla
  licensing/provenance and human label adjudication are still unverified.
- `docs/references/EDA_Original_Report.pdf` was supplied externally for the
  project and is preserved unmodified with an extracted-text export; its
  redistribution terms should be confirmed before public release and it is not
  claimed as original MIT-licensed material.
- The old remote `papers/` PDF and starter notebooks are not included in the
  current project tree; this avoids carrying third-party literature into the
  new source publication.
- The GitHub repository is currently **private**. This publication makes no
  visibility change. Any public-release decision requires separate permission
  review for benchmark provenance and the supplied reference PDF.

## 7. Content and release-claim checks

- All seven ToolGuard destinations, shared components, architecture claims, and
  limitations in `README.md` match the V2 source under `src/slm_toolgate/`.
- V2 is explicitly documented as an engineering/application refinement over the
  frozen research; it does **not** add live Qwen generation or external tool
  execution.
- The ten screenshot files are real browser captures referenced by the README
  and QA report; `scripts/repo_checks.py` and tests validate their existence and
  image integrity.
- Prepared GitHub release titles:
  - **SLM-ToolGate V1 — Research Foundation**
  - **SLM-ToolGate V2 — Engineering and ToolGuard Refinement**
- Full current validation is recorded in
  [reports/GITHUB_PUBLICATION_REPORT.md](GITHUB_PUBLICATION_REPORT.md) and must
  pass after the final documentation/manifest build.

## 8. Audit conclusion

| Area | Status |
|---|---|
| Local V1/V2 history and annotated distinct tags | Pass |
| Direct default-branch replacement plan with local backup reference | Pass |
| Obsolete remote folders excluded from new tree | Pass |
| Excluded artifact scope and source-only honesty | Pass, with repository private |
| Secret scan | Pass, 0 findings |
| Large-file/duplicate check | Pass; no tracked file over 500 KB |
| Licensing restrictions and visibility | Preserved; public redistribution blocked pending permission |
| Packaging completeness after correction | Pass on publication commit |
| Remote replacement and verification | Recorded in [reports/GITHUB_PUBLICATION_REPORT.md](GITHUB_PUBLICATION_REPORT.md) |
