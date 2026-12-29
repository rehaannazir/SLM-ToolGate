# 00 · Repository Audit (Pre-Restructuring Baseline)

**Project:** SLM-ToolGate — Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Application:** ToolGuard (`app.py`)  
**Audit date:** 2026-12-30  
**Mode:** Local-only development. No GitHub authentication, remote Git operation, push, pull, fetch, API call, or remote verification was performed.

## 1. Audit objective

Inventory the completed Phase 1–5 research repository before turning it into a reproducible, documented, locally runnable application repository. The audit distinguishes:

1. **Frozen scientific artifacts** that must remain bit-for-bit unchanged.
2. **Existing research code and tests** that must continue to pass.
3. **Missing product/documentation layers** needed for ToolGuard and a clean local repository.
4. **Risks, duplicates, provenance gaps, and deferred scientific work** that must be stated honestly rather than hidden.

## 2. Baseline snapshot

| Area | Baseline observation |
|---|---|
| Working directory | `C:\Users\User\Desktop\Semester 5\SLM-ToolGate` |
| Local backup | `C:\Users\User\AppData\Local\Temp\opencode\SLM-ToolGate_backup_20261230_pre_restructure.zip` (created before restructuring) |
| Git context at audit | Project directory was not its own Git repository; it sat inside a broader local repository rooted at `C:\Users\User`. That parent showed this project as untracked plus a tracked deletion. No remote work was performed. |
| Isolated local Git | A nested local repository was initialized in the project on branch `main` with a baseline commit, then a working branch `restructure/toolguard` was created. No remote was configured. |
| Project size | Approximately 174 MB across code, frozen data, results, figures, reports, and model artifacts |
| Baseline test suite | 158 tests passed in prior Phase 5 validation (135 earlier + 23 Phase 5) |
| Frozen preservation | 119 frozen Phase 1–4 files verified by SHA-256 snapshot/manifests |
| Streamlit environment | `streamlit 1.52.2` installed |
| Other tooling | `PyYAML 6.0.3`, `nbformat 5.10.4`, `nbclient 0.10.2`, `nbconvert 7.16.6`, `PyMuPDF 1.26.7` available locally |
| EDA PDF | `C:\Users\User\Desktop\EDA_AST.pdf` (402,119 bytes; 6 pages; SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`) |

## 3. What already existed and is scientifically authoritative

### 3.1 Frozen data and splits

- Official AST cohort: `data/processed/phase2_official_ast_v1.csv` — 2,431 rows × 32 columns, 2,296 near-duplicate groups, 593 failures / 1,838 non-failures (24.39%).
- Frozen grouped split: `data/processed/phase2_official_ast_split_v1.csv` — 1,215 train / 608 calibration (`validation` label) / 608 locked test; zero groups cross splits.
- Allowed structural missingness: `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` — 6 missing cells each, 18 total; all 6 affected rows had wrong function names and failed.
- Frozen cohort SHA-256: `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`.
- Frozen split SHA-256: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`.

### 3.2 Frozen model, calibrator, and CRC policy

- Selected model: LightGBM Configuration C, 18 exact features, artifact `models/lightgbm/C_lightgbm.joblib`, SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`.
- Selected calibrator: Platt scaling, artifact `models/phase3/selected_calibrator.joblib`, SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`.
- Frozen primary policy: `group_crc_alpha_0.05`, alpha `0.05`, lambda `0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`.
- CRC results SHA-256: `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`.
- Phase 3 manifest SHA-256: `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`.
- Phase 4 manifest SHA-256: `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`.

### 3.3 Existing reusable implementation

- `src/gate/gate_config.py`: frozen gates, hash verification, feature names, approved missingness, policy constants.
- `src/gate/risk_gate.py`: `RiskGate.from_artifacts()`, `RiskGate.evaluate()`, exact 18-feature validation, raw prediction, Platt calibration, frozen CRC decision; raises explicit errors for invalid/missing values.
- `src/gate/schemas.py`: `GateConfig`, `GateResult`, decision constants.
- `src/run_offline_replay.py` and `src/gate/` replay outputs: 608 locked-test rows replayed with zero decision mismatches.
- `src/` Phase 1–5 scripts, plus 15 existing test modules totaling the 158-test baseline.
- Frozen outputs under `results/phase2/`, `results/phase3/`, `results/phase4/`, `results/gate/`, `results/comparison/`, `results/phase5/`.
- Existing reports including `reports/FINAL_PROJECT_REPORT.md` (18 sections), `reports/FINAL_PRESENTATION_OUTLINE.md` (12 sections), Phase 2–5 reports, audits, and figures.
- Baseline root docs: `README.md`, `DATA_CARD.md`, `REPRODUCIBILITY.md`, `requirements.txt`.

## 4. Gap analysis against the requested deliverable

| Missing capability | Risk if omitted | Planned local implementation |
|---|---|---|
| Streamlit application | No runnable demonstration of the frozen system | `app.py` ToolGuard with 7 pages, real RiskGate inference, hidden labels, presets, plots, integrity checks |
| Application service layer | UI would duplicate inference/validation logic | `src/slm_toolgate/` package wrapping existing `RiskGate`, frozen files, metrics, integrity checks, and paths |
| Configurations | Hard-coded paths/policy/features and drift risk | `configs/project.yaml`, `model.yaml`, `features.yaml`, `crc.yaml`; runtime consistency check against `gate_config.py` |
| Detailed user/system docs | Research project hard for a beginner to run or audit | Numbered `docs/01`–`07`, documentation index, updated root docs, cross-links |
| Repository audit/changelog | Restructuring is opaque and hard to review | `reports/00_REPOSITORY_AUDIT.md`, `reports/RESTRUCTURING_CHANGELOG.md` |
| EDA report from supplied PDF | Source PDF not preserved or interpreted; possible fabricated claims | Preserve PDF at `docs/references/EDA_Original_Report.pdf`, extract text with PyMuPDF, write `reports/05_EDA_REPORT.md` with fidelity notes and cohort cross-checks |
| Artifact manifest/verification | No single check covering all deliverables | `scripts/build_artifact_manifest.py`, `artifacts/manifest.json`, `scripts/verify_artifacts.py` |
| Repo/test/smoke scripts | Manual validation is inconsistent | `scripts/run_tests.py`, `scripts/check_repository.py`, `scripts/smoke_test_streamlit.py`, `scripts/repo_checks.py` |
| Notebooks | No guided executable walkthrough | `notebooks/01_toolguard_walkthrough.ipynb`, `notebooks/02_evaluation_evidence_review.ipynb` |
| CI workflow | No CPU-only reproducible check definition | `.github/workflows/python-tests.yml` with honest artifact-dependent gating |
| Expanded tests | New app/services/unchecked regressions | New tests covering configs, integrity, services, all-608 inference parity, app pages, docs links, structure, notebooks |
| Final execution report | Unclear what was actually validated | `reports/FINAL_EXECUTION_REPORT.md` with 19 required items |

## 5. Duplicates, unused material, and cleanup decisions

| Item | Finding | Decision |
|---|---|---|
| Upstream data files | Multiple raw formats (CSV/JSON/JSONL/Parquet/XLSX/zip) and checker snapshot are intentionally retained for provenance | Preserve; do not delete. Treat as potentially restricted under `DATA_CARD.md`. |
| Existing draft vs final reports | `PROJECT_REPORT_DRAFT.md` is historical; `FINAL_PROJECT_REPORT.md` is authoritative | Preserve both; link to final as authoritative. |
| Phase 5 outputs | `results/phase5/` and `reports/phase5/` are exploratory but required evidence | Preserve unchanged; label scope clearly in UI/docs. |
| New `pytest.ini` vs `pyproject.toml` | Both defined pytest options after initial setup (duplicate config) | Remove `pytest.ini`; keep `pyproject.toml` as single source. |
| `__pycache__` / `.pytest_cache` | Generated locally; not scientific artifacts | Ignore in Git; clean before final handoff. |
| Frozen directory movement | Moving frozen files would break manifest paths/hashes and existing tests | Do not move. Keep original paths; wrap read-only from `src/slm_toolgate/`. |
| `requirements.txt` coverage | Baseline lacked Streamlit/YAML/notebook dependencies needed for app and validation | Extend with pinned versions while preserving existing pins. |
| No mock dashboard | A fake/duplicated model path would violate scientific integrity | ToolGuard calls actual `RiskGate.from_artifacts().evaluate()` only. |

## 6. EDA PDF inspection result

- The original PDF was copied byte-for-byte to `docs/references/EDA_Original_Report.pdf`; SHA-256 matches the desktop source.
- The model interface could not read the PDF directly; local `PyMuPDF` extraction succeeded (6 pages, ~5.8k characters) and text was saved to `docs/references/EDA_Extracted_Text.txt`.
- The PDF describes an EDA of `phase2_official_ast_v1.csv`: sample counts, class balance, category failure rates, feature AUC/medians, correlations, error-pattern counts, confidence-quintile failure rates, leakage group warning, and initial model comparisons.
- The PDF contains date/URL footer text and rounded summary numbers; it is treated as a supplied reference document, not as an authoritative statistical recomputation. `reports/05_EDA_REPORT.md` separates PDF-reported values from cross-checks computed from the frozen cohort.

## 7. Security, provenance, and licensing risks

1. **No verified upstream BFCL/Gorilla license or redistribution permission** is bundled. `data/raw/`, processed benchmark-derived tables, model artifacts, and derived result tables are treated as potentially restricted and ignored by default in Git.
2. **No credentials or secrets** are required; app and scripts are offline. The optional Phase 5C probe only checked a local Ollama endpoint and generated no data.
3. **Provenance gaps:** upstream source JSON was not supplied; revision and checker commit are recorded but fresh upstream verification remains outstanding.
4. **Label governance:** a 100-row manual audit exists, but full human adjudication/correction register completion is outstanding.
5. **Scientific non-claims:** single locked-test split is descriptive; CRC does not control conditional failure rate; Phase 5A is synthetic feature-level only; Phase 5C is blocked; Phase 3 repeated-split analysis remains deferred.

## 8. Target architecture after restructuring

```text
SLM-ToolGate/
├── app.py                      # ToolGuard Streamlit UI (7 pages)
├── configs/                    # Read-only YAML configurations mirrored to frozen constants
├── src/
│   ├── gate/                   # Existing frozen RiskGate (unchanged)
│   ├── slm_toolgate/           # New read-only application services
│   └── ...                     # Existing Phase 1–5 scripts (unchanged)
├── data/, models/, results/    # Existing frozen/local research artifacts (unchanged)
├── docs/                       # Numbered guides + preserved EDA PDF/reference text
├── notebooks/                  # Executable walkthrough + evidence review
├── scripts/                    # Manifest, tests, repo checks, Streamlit smoke test
├── tests/                      # Existing 158-test suite + new ToolGuard tests
├── artifacts/manifest.json     # Hashes/sizes of deliverables and frozen outputs
├── reports/                    # Existing research reports + audit/EDA/final execution report
├── .github/workflows/          # CPU-only honest CI checks
├── .streamlit/config.toml      # App theme/server settings
└── root docs/config files      # README, DATA_CARD, REPRODUCIBILITY, LICENSE, pyproject, requirements
```

## 9. Acceptance criteria for restructuring

- All 119 frozen files remain unchanged and existing 158 tests continue to pass.
- ToolGuard launches with `streamlit run app.py`, executes fresh inference via `RiskGate`, and reproduces all 608 frozen Phase 4 predictions with zero mismatches.
- No fabricated Qwen/Llama re-inference, no changed thresholds, no retraining/refitting, no deleted research artifacts.
- Docs are cross-linked and beginner-friendly; final execution report records actual verification commands/results and unresolved issues.
- All operations remain local; no GitHub or remote Git actions.
