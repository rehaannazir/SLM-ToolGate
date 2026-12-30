# GitHub Release Audit

**Audit date:** 2026-12-30  
**Repository:** `rehaannazir/SLM-ToolGate` (GitHub, currently private)  
**Publication branch:** `release/v2.0.0-publication`  
**Release candidates:** `v1.0.0` → `bc5c9c1`; `v2.0.0` → `bf304f3`  
**Overall finding:** **Ready to publish as a private source release under the
existing restriction that benchmark-derived `data/`, `models/`, and `results/`
artifacts remain excluded.** This audit does **not** approve changing repository
visibility or redistributing third-party benchmark/literature material.

## 1. Git history and remote state

### Local lineage

```text
5022cb7  Baseline: frozen Phase 5 research repository and local configuration  [local main]
   └── bc5c9c1  Add ToolGuard Streamlit app, service layer, docs, tests, manifest, and validation reports  [v1.0.0]
          └── bf304f3  Redesign ToolGuard UI and modularize application layer  [v2.0.0]
                 └── 36798ed  Merge remote main history into publication branch  [release/v2.0.0-publication]
```

- `bc5c9c1` is an ancestor of `bf304f3`; V1 and V2 are distinct commits.
- Annotated tag `v1.0.0` (`c9a3cdaab10059115d6df8a80648598adedacda1`) peels to
  `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585`.
- Annotated tag `v2.0.0` (`cb840a46a463e064bbdb40dd44df28dfc126c7a4`) peels to
  `bf304f3459b956eddd368ab7584287604f7a1e0a`.
- `git diff --stat bc5c9c1 bf304f3 -- src/gate configs` is empty: the frozen
  gate implementation and configuration mirrors did not change between V1 and
  V2.
- The two local tags are intentionally kept on those validated candidate
  commits. Publication documentation and the packaging correction described in
  Section 2 were added afterward on the publication branch.

### Remote state before publication

- Authenticated GitHub API confirmed the repository is **private** with default
  branch `main`; the authenticated account has `admin`, `push`, and `maintain`
  permissions.
- `origin` is `https://github.com/rehaannazir/SLM-ToolGate.git`.
- `origin/main` is `d83ad2d` and contains two unrelated commits:
  - `a787ac8` — `Initial commit`
  - `d83ad2d` — `adding research paper of CRC by Angelogous, 2024`
- Before pushing, the remote had **no tags and no releases** and only branch
  `main`.
- Remote `main` was left unchanged. No history was rewritten, and no force-push
  is used. Integration is on a separate publication branch for reviewed merge.

### Integration of the unrelated remote history

`git merge --allow-unrelated-histories origin/main` on the publication branch
produced merge commit `36798ed`. Resolution:

| Path | Resolution |
|---|---|
| `.gitignore`, `README.md`, `requirements.txt` | Kept the validated V2 publication versions, then corrected `.gitignore` as described below |
| `notebooks/01_bfcl_data_preparation.ipynb`, `notebooks/02_qwen_inference.ipynb` | Preserved under `archive/remote-main-20261112/notebooks/` with an explanatory `archive/remote-main-20261112/README.md`; not part of the maintained ToolGuard notebook set |
| `papers/README.md`, `papers/notes/template.md`, `papers/pdfs/.gitkeep`, `papers/pdfs/angelopoulos_etal_2024_crc.pdf` | Preserved in place (third-party literature; see Section 6) |
| `data/splits/.gitkeep`, `src/.gitkeep` | Preserved in place |

Both remote commits remain ancestors of the publication branch merge commit.

## 2. Packaging correction discovered during publication audit

Review of the Git index found that the V2 candidate commit `bf304f3` did not
contain `src/slm_toolgate/data/__init__.py` or
`src/slm_toolgate/data/data_repository.py`. The unanchored `data/` line in
`.gitignore` matched the nested source package path as well as the repository
root artifact directory. Local tests passed because the files existed on disk,
but a clean clone of the candidate would have been incomplete.

Correction applied on the publication branch before pushing:

- Anchored the artifact ignore rules to the repository root:
  `/data/`, `/models/`, `/results/`.
- Added `src/slm_toolgate/data/__init__.py` and
  `src/slm_toolgate/data/data_repository.py` to the publication commit.
- Verified that root `data/`, `models/`, and `results/` artifacts remain
  ignored, while `src/slm_toolgate/data/` is tracked.

The annotated `v2.0.0` tag remains at the validated candidate commit
`bf304f3` per the version-history policy; the publication branch, `main` after
review/merge, and the finalized manifest are the complete runnable source line.
This correction changes no research artifact.

## 3. File classification and Git scope

Every tracked publication-tree file and every excluded local artifact was
classified. Final tracked source tree: **227 files** (including the two
corrective source files and publication reports).

| Category | Meaning | Count | Git status |
|---|---|---:|---|
| **A** | Safe original source, configs, scripts, tests, workflows, notebooks, placeholders, repository metadata, manifest | 129 | Tracked |
| **B** | Original project documentation, root policies, guides, references, version/release/setup docs | 21 | Tracked |
| **C** | Research reports, audit/QA reports, report tables/figures, excluded-artifact inventory | 64 | Tracked |
| **D** | Real browser screenshots in `docs/screenshots/` | 10 | Tracked |
| **E** | Third-party benchmark-derived data/derived tables and third-party literature/paper files | 77 total: 74 excluded under `data/` + 3 tracked paper files (`papers/README.md`, `papers/notes/template.md`, `papers/pdfs/angelopoulos_etal_2024_crc.pdf`) | 74 ignored; 3 remote-preserved tracked |
| **F** | Trained model/calibrator joblib artifacts under `models/` | 13 | Ignored |
| **G** | Generated research outputs under `results/` | 128 | Ignored |
| **H** | Secrets, keys, tokens, local logs, caches, backup archives | 0 tracked | Excluded/ignored; backup zip kept outside repository |

Detailed category accounting:

- **A (129):** `src/` 82, `tests/` 20, `scripts/` 8, `configs/` 4, root source
  metadata/entry points 5 (`.gitattributes`, `.gitignore`, `app.py`,
  `pyproject.toml`, `requirements.txt`), `.github/` 1, `.streamlit/` 1,
  `artifacts/manifest.json` 1, maintained `notebooks/` 2,
  `archive/remote-main-20261112/` 3, and tracked placeholders
  `data/splits/.gitkeep`, `src/.gitkeep`, `papers/pdfs/.gitkeep` 3.
- **B (21):** root docs/policies 4 (`README.md`, `DATA_CARD.md`,
  `REPRODUCIBILITY.md`, `LICENSE`), new root release history docs 2
  (`VERSION_HISTORY.md`, `CHANGELOG.md`), existing `docs/` guides 8, preserved
  `docs/references/` 2 (`EDA_Original_Report.pdf`, `EDA_Extracted_Text.txt`),
  new version/release/setup Markdown 5.
- **C (64):** existing `reports/` 61 + new `reports/GITHUB_RELEASE_AUDIT.md` and
  `reports/GITHUB_PUBLICATION_REPORT.md` 2 + `docs/EXCLUDED_ARTIFACTS_INVENTORY.csv` 1.
- **D (10):** `docs/screenshots/01_overview.png` through
  `10_system_diagnostics.png` (real headless-browser captures; see
  `reports/UI_REDESIGN_AND_QA.md`).
- **E (77):** 74 untracked benchmark-derived files under `data/` plus three
  tracked third-party paper files from remote `main`. `papers/pdfs/.gitkeep` is
  an empty placeholder counted in A.
- **F (13):** `models/lightgbm/` 3, `models/random_forest/` 3,
  `models/logistic_regression/` 3, `models/phase3/` 4.
- **G (128):** all files under `results/`, including Phase 2–5 outputs, replay
  outputs, manifests, tables, and figures. The host-specific
  `results/phase5/schema_drift/schema_drift_summary.json` is excluded from the
  deterministic artifact manifest but remains inside ignored `results/`.
- **H (0 tracked):** no `.env`, key, token, credential, private-key, local log,
  temporary file, or backup archive is tracked. Local Python/pytest caches are
  ignored. The external backup archive remains outside the repository.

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

**Backup and temp check:** the pre-redesign backup archive exists outside the
repository in the maintainer's temporary directory (50,675,487 bytes, SHA-256
`ec107d9d6fa6754a132742bfa86874516dcf254e755759c58de5b22fb1727b55`), contains
375 files, and is not tracked or included in any release. Its stored
`results/phase5/schema_drift/schema_drift_summary.json` matches the pre-test
workspace file; this is used only to restore host-specific formatter output
after test runs if needed.

## 5. Large binaries, duplicates, and generated material

- Only one tracked file exceeds 500 KB:
  `papers/pdfs/angelopoulos_etal_2024_crc.pdf` (1,623,636 bytes). It was already
  present on remote `main`; it is preserved for history and is not MIT-licensed
  project content.
- Other largest tracked binaries are below 0.5 MB:
  `docs/references/EDA_Original_Report.pdf` (402,119 bytes) and ten screenshots
  (all under 0.25 MB each).
- No lockfiles, backup ZIPs, model binaries, datasets, or generated result tables
  are tracked.
- The only duplicate content hash among tracked files is the empty blob shared
  by the three `.gitkeep` placeholders (`data/splits/.gitkeep`,
  `papers/pdfs/.gitkeep`, `src/.gitkeep`), which is expected.
- The ignored local raw archive
  `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_COMPLETE_outputs.zip` remains
  untracked under the anchored `/data/` rule.

## 6. Licensing, provenance, and visibility

- Original project code, documentation, and original figures are released under
  the repository [LICENSE](../LICENSE) (MIT).
- Third-party benchmark-derived data, trained model artifacts, and derived result
  files are **not relicensed** and remain excluded from Git. Upstream BFCL/Gorilla
  licensing/provenance and human label adjudication are still unverified.
- The three tracked paper files under `papers/` came from remote `main` and are
  third-party literature/reading-log material; the CRC PDF is authored by
  Angelopoulos et al. (2024) and is **not** covered by the project MIT license.
  Confirm redistribution terms before changing repository visibility.
- `docs/references/EDA_Original_Report.pdf` was supplied externally for the
  project and is preserved unmodified with an extracted-text export; its
  redistribution terms should also be confirmed before public release.
- The GitHub repository is currently **private**. This publication makes no
  visibility change. Any public-release decision requires separate permission
  review for the third-party literature/PDF and benchmark provenance issues.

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
| Remote history preserved without force-push | Pass |
| Excluded artifact scope and source-only honesty | Pass, with repository private |
| Secret scan | Pass, 0 findings |
| Large-file/duplicate check | Pass; one pre-existing remote PDF documented |
| Licensing restrictions and visibility | Preserved; public redistribution blocked pending permission |
| Packaging completeness after correction | Pass on publication branch |
| Remote publication actions | Tracked in [reports/GITHUB_PUBLICATION_REPORT.md](GITHUB_PUBLICATION_REPORT.md) |
