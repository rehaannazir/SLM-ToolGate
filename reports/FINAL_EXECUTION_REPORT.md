# Final Execution Report

**Project:** SLM-ToolGate / ToolGuard  
**Date:** 2026-12-30  
**Mode:** Local-only development (no GitHub authentication, remote Git operation, API call, clone/fetch/pull/push, or PR)  
**Authoritative research companion:** `reports/FINAL_PROJECT_REPORT.md`  
**Restructuring record:** `reports/RESTRUCTURING_CHANGELOG.md` and `reports/00_REPOSITORY_AUDIT.md`

## Executive status

The local ToolGuard deliverable was completed without modifying frozen Phase 1–5 research outputs. The app runs real fresh inference through the existing frozen `RiskGate` (LightGBM C → Platt calibrator → frozen group CRC threshold) on recorded locked-test feature vectors, hides labels until after inference, reproduces frozen Phase 4 predictions, and states its scope and limitations explicitly. All operations were local; no GitHub action of any kind was performed.

The 19 required delivery items below are each backed by an artifact in the repository and, where applicable, an executed validation command recorded in Section 20.

## 1. Repository audit completed

- Created `reports/00_REPOSITORY_AUDIT.md` before restructuring.
- Documented baseline layout, 158-test/119-frozen-file baseline, existing `RiskGate`, data/model/hash facts, gap analysis, duplicate/cleanup decisions, EDA PDF inspection, risks, target architecture, and acceptance criteria.
- Confirmed project originally sat inside parent repo `C:\Users\User`; isolated nested local Git repo initialized at project root to avoid parent interference.

## 2. Safe local backup and branch preserved

- Pre-restructure backup zip created at `C:\Users\User\AppData\Local\Temp\opencode\SLM-ToolGate_backup_20261230_pre_restructure.zip`.
- Local Git baseline commit created on `main` at project root with existing research repository/config baseline; work performed on branch `restructure/toolguard`.
- No remote configured; no remote operation performed. Existing frozen files preserved in place.

## 3. All frozen Phase 1–5 research artifacts preserved

- 119 frozen Phase 1–4 files verified unchanged by existing `src/gate/gate_config.py` snapshot/manifests.
- Key hashes verified before/after: cohort `8c9a838c...a0fb86abd`, split `78708686...3ddd25a1`, LightGBM C `53f178c1...30d88b5`, Platt `922024cc...bd70829`, Phase 3 manifest `22cfe7b4...20d69fb`, Phase 4 manifest `bb2fe211...1416876`, CRC results `5768a655...e7e2426`.
- No model retraining, calibrator refit, threshold change, split change, label change, or deletion of important research artifacts.
- Existing Phase 5 outputs/reports, frozen reports, figures, and audit files remain at original paths.

## 4. Clean repository architecture added around frozen code

- Existing `src/gate/` unchanged; new read-only service package `src/slm_toolgate/` (`paths.py`, `config.py`, `data.py`, `model.py`, `metrics.py`, `integrity.py`, `__init__.py`) wraps `RiskGate` and frozen files without duplicating prediction logic.
- Root files added: `LICENSE` (MIT for original code/docs; data excluded), `.gitignore`, `.gitattributes`, `pyproject.toml`; duplicate `pytest.ini` removed after consolidating pytest settings in `pyproject.toml`.
- Existing research scripts/tests remain in place.

## 5. Configuration layer created and validated

- Added `configs/project.yaml`, `configs/model.yaml`, `configs/features.yaml`, `configs/crc.yaml`.
- `validate_config_consistency()` confirms feature order/count (18), approved missingness flags (3), model/calibrator SHA-256, policy id `group_crc_alpha_0.05`, alpha `0.05`, lambda `0.17501723653727247`, and rule all match `src/gate/gate_config.py`.
- App fails loudly on config drift; repository check validates consistency.

## 6. ToolGuard Streamlit application implemented (`app.py`)

- Real Streamlit app launched with `streamlit run app.py`, local-only, no Node/React/Next/API backend, no external tool execution.
- Seven sidebar pages implemented: **System Overview**, **Live Risk Assessment**, **Model Performance**, **Dataset Explorer**, **How the System Works**, **Research Experiments**, **System Information**.
- Uses actual frozen LightGBM C model, actual Platt calibrator, exact 18-feature schema, existing `RiskGate.evaluate()`, and existing validation/frozen verification. No mock dashboard, no duplicated inference.
- Local `.streamlit/config.toml` sets light theme and headless defaults; no secrets.

## 7. Live Risk Assessment meets all interaction requirements

- Selects from 608 real locked-test records; shows record ID/category/group, raw field inventory, question, offered tools, recorded candidate call(s), raw response, and exact 18-feature vector with missingness status.
- Ground-truth/label fields redacted pre-inference by `get_public_record()`; `reveal_ground_truth()` called only after inference. Switching records clears inference state and re-hides the label.
- Button click performs fresh inference: integrity verification, schema validation, `RiskGate.evaluate()`, calibration, CRC decision, measured inference duration.
- Displays raw LightGBM probability, calibrated `p_fail`, frozen threshold `lambda`, decision, policy reason, timing, integrity status, and fresh-vs-frozen Phase 4 comparison (raw, calibrated, decision).
- Three verified presets checked against frozen predictions:
  - `java_10`: EXECUTE; raw 0.1501144323, calibrated 0.0672274639, `y_loss = 0` (success revealed after inference).
  - `java_14`: ABSTAIN; calibrated 0.3469123877, `y_loss = 1` (failure).
  - `live_multiple_226-100-0`: ABSTAIN; calibrated 0.3219537521, `y_loss = 1`; approved structural missingness (3 features) imputed by frozen pipeline.

## 8. Model Performance page implemented

- Locked-test metrics cards: 350/608 executed, coverage 0.5757, 24 executed failures, joint risk 0.0395, group bounded loss 0.0415, conditional rate 0.0686 (flagged as not controlled by CRC).
- Displays frozen probability metrics (raw vs calibrated), selective-execution policy comparison vs all-execute baseline, fixed-0.5 calibration metrics/confusion matrices, training grouped-CV model and calibration comparisons, CRC comparator table, category diagnostics with sparse suppression, and existing frozen figures with explicit scopes.

## 9. Dataset Explorer, How the System Works, Research Experiments, System Information pages implemented

- **Dataset Explorer:** cohort/split overview (2,431 rows, 2,296 groups, zero overlap, 1,215/608/608 splits), category and failure-rate explorer, missingness/feature explorer, existing EDA figures, governance/licensing callout.
- **How the System Works:** pipeline, exact 18-feature schema table, validation contract, frozen model/calibrator metadata, CRC rule and what it does/does not control, evidence scopes, explicit limitations.
- **Research Experiments:** Phase 5A synthetic feature-level schema drift, Phase 5B window recalibration (k=50/100/200/400, 1,000 windows), Phase 5C blocked Llama status, consolidated Phase 5 table, Weeks 7–8 replay summary (608 records, 0 mismatches).
- **System Information:** live frozen integrity checks, artifact manifest verification, key hashes, runtime versions, policy constants, artifact paths, on-demand full 608-row fresh inference verification, documentation map, honest limitations.

## 10. Limitations clearly stated in app and docs

- App runs fresh inference on recorded benchmark feature vectors only; does not generate new Qwen responses for arbitrary prompts and does not execute external tools.
- Single locked-test split is descriptive, not a deployment guarantee; exchangeability unproved.
- CRC does not control conditional failure rate among executed calls (0.0686 > alpha 0.05 on locked test).
- Phase 5A is synthetic feature-level schema perturbation only; token/log-probability/uncertainty features held fixed and never fabricated; not actual Qwen re-inference.
- Phase 5C Llama cross-model inference blocked locally (CPU-only, no cached weights/optimized runtime, unreachable local Ollama); zero Llama predictions/features generated.
- Phase 3 repeated-split 500–1,000 split audit remains deferred; Phase 5B windows are separate and do not replace it.
- Benchmark licensing/provenance (missing upstream BFCL source JSON) and human label adjudication remain unresolved.
- Configuration C may retain benchmark-proxy schema features; not established deployment-safe.

## 11. Documentation complete and cross-linked

- Root docs updated: `README.md`, `DATA_CARD.md`, `REPRODUCIBILITY.md`; MIT `LICENSE` added; `requirements.txt` updated with app/notebook dependencies.
- Numbered guides under `docs/`: `00_DOCUMENTATION_INDEX.md`, `01_INSTALLATION_GUIDE.md`, `02_TOOLGUARD_USER_GUIDE.md`, `03_SYSTEM_GUIDE.md`, `04_DATA_AND_FEATURES.md`, `05_REPRODUCIBILITY_AND_TESTING.md`, `06_PRESENTATION_GUIDE.md` (12 sections + live demo script), `07_TROUBLESHOOTING_AND_FAQ.md`.
- Reports added: `reports/00_REPOSITORY_AUDIT.md`, `reports/05_EDA_REPORT.md`, `reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`, `reports/RESTRUCTURING_CHANGELOG.md`, this report.
- Existing `reports/FINAL_PROJECT_REPORT.md` and `reports/FINAL_PRESENTATION_OUTLINE.md` preserved and cross-linked.

## 12. Supplied EDA PDF preserved and EDA report written

- Original desktop PDF `C:\Users\User\Desktop\EDA_AST.pdf` copied byte-for-byte to `docs/references/EDA_Original_Report.pdf` (6 pages, 402,119 bytes, SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`; hash matches source).
- Readable text extracted locally with PyMuPDF 1.26.7 (6 pages, ~5.8k characters) to `docs/references/EDA_Extracted_Text.txt`.
- `reports/05_EDA_REPORT.md` separates PDF-reported values from frozen-cohort recomputations, documents extraction/material limitations, and links existing EDA figures. All key PDF claims cross-checked where possible.

## 13. Artifact manifest and verification created

- `scripts/build_artifact_manifest.py` generates `artifacts/manifest.json` with SHA-256, byte size, category, frozen flag for frozen Phase 1–4 files, supporting outputs/reports/figures, preserved EDA PDF/text, app/services/configs/docs/notebooks/scripts/tests, repository metadata.
- `scripts/verify_artifacts.py` verifies every entry; 119 frozen entries flagged and checked. Final manifest: **253 entries**, all verified.
- Transparency note: `results/phase5/schema_drift/schema_drift_summary.json` is intentionally excluded from the deterministic manifest because the existing frozen Phase 5A script embeds host-specific `disk_free_gb` in it (and the existing reproducibility test rewrites that field). Deterministic Phase 5A outputs (metrics, rows, predictions, mapping, transformed schemas) remain covered; the original summary was restored byte-for-byte after running tests. Frozen Phase 1–4 snapshot verification remains authoritative for the 119 frozen files.

## 14. Validation scripts created

- `scripts/run_tests.py` — full pytest runner with UTF-8 output.
- `scripts/check_repository.py` + `scripts/repo_checks.py` — required structure, forbidden Node/React/Next/FastAPI/Flask checks, relative Markdown links, no secrets, config consistency, frozen integrity, manifest verification; supports `--skip-artifact-checks` for honest lightweight runs.
- `scripts/verify_fresh_inference.py` — all 608 locked-test records fresh through `RiskGate` vs frozen Phase 4.
- `scripts/smoke_test_streamlit.py` — starts real headless Streamlit server, verifies `/_stcore/health = ok` and root HTTP 200, stops server.
- `scripts/run_notebooks.py` — executes notebooks in temporary copies with `nbclient`, fails on cell errors, does not mutate repo notebooks.

## 15. Expanded tests added

- `tests/test_toolguard_repository_static.py` — configs/consistency, feature schema/approved missing, required structure, forbidden frameworks, docs links, secrets, EDA PDF/text (optional page re-read), notebook format/no stored errors, key docs claims, delegation boundary (no direct `.joblib` load in app).
- `tests/test_toolguard_services_and_inference.py` — label redaction, dataset/split/missingness invariants, preset verification, single-record fresh inference for all 3 presets including imputation, invalid-record rejection, model metadata/hash/Platt params, metrics loaders vs frozen headlines, integrity checks/manifest verification, all-608 fresh inference parity (0 mismatches).
- `tests/test_toolguard_app.py` — AppTest all 7 pages render without exception, pre-inference label hiding, all 3 presets click→infer→reveal expected labels/values, switching records clears inference, System Information integrity/full-608 button.
- `tests/test_toolguard_artifacts_manifest.py` — manifest schema/categories/frozen count=119, hash/size verification, repository checks with artifacts.
- All 158 existing research tests preserved; final combined test result recorded in Section 20.

## 16. Notebooks created and executed

- `notebooks/01_toolguard_walkthrough.ipynb` — config/integrity, dataset overview/splits/presets, fresh inference for presets with post-inference label reveal, full 608-row verification.
- `notebooks/02_evaluation_evidence_review.ipynb` — read-only model/calibration selection tables, locked-test policy/model metrics, Phase 5A drift, Phase 5B frozen vs window rows, replay/blocked Llama status, evidence discipline notes.
- Both notebooks stored with executed outputs and no errors; `scripts/run_notebooks.py` re-executes them in temp copies.

## 17. Honest CPU-only CI workflow created

- `.github/workflows/python-tests.yml` added for future use; never executed remotely in this local-only task.
- Unconditionally runs compile check, lightweight repository checks (`--skip-artifact-checks` when artifacts absent), static ToolGuard tests, notebook JSON/no-error-output check.
- Runs full pytest, artifact verification, 608-row fresh inference, and Streamlit smoke test only when authorized local artifacts are present; otherwise prints explicit skip notice and never claims live inference passed without them.

## 18. Local-only and scientific-integrity compliance

- No GitHub authentication, API, fetch, pull, push, clone, PR, or remote verification was performed. Local Git repo has no remote.
- No fabricated experiments: no actual Qwen schema-drift re-inference, no Llama predictions, no simulated Phase 3 repeated-split audit.
- No frozen artifact deletion/move/overwrite; `.gitignore` conservatively excludes `data/`, `models/`, `results/` pending licensing review while files remain locally intact.
- No secrets/credentials required or added; app and scripts offline.

## 19. Unresolved/outstanding items (explicit)

1. Upstream BFCL/Gorilla license/redistribution permission for benchmark-derived data/model/results has not been verified; do not push/redistribute those directories without review.
2. Correct GitHub remote/repository setup and workflow run are intentionally not performed (local-only override); workflow file is untested remotely.
3. Actual Qwen2.5-3B schema-drift re-inference requires model weights/GPU/runtime and remains undone.
4. Llama cross-model inference remains blocked (Phase 5C) with zero predictions.
5. Phase 3 repeated-split realized-risk audit remains deferred.
6. Human label adjudication/correction register completion remains outstanding; upstream BFCL source JSON was not supplied.
7. Local Python interpreter on this machine must be the one with project dependencies (`C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe`); a different shell `python` may point to another environment without packages.

## 20. Executed validation results

All commands below were executed locally with the project Python interpreter on 2026-12-30. Results are final after the manifest rebuild.

| Check | Result |
|---|---|
| Full pytest suite (`python scripts/run_tests.py`) | **PASS — 186 passed** (158 existing research tests + 28 new ToolGuard tests; ~41 s), 0 failed |
| Repository checker (`python scripts/check_repository.py`) | **PASS — 7/7 checks**: required structure (43 paths), no forbidden frameworks, 81 relative docs links, no secrets, config consistency, frozen integrity (119 files), artifact manifest |
| Artifact manifest (`python scripts/verify_artifacts.py`) | **PASS — 253 / 253 entries verified** (SHA-256 + byte size) |
| All-608 fresh inference vs Phase 4 (`python scripts/verify_fresh_inference.py`) | **PASS** — 608 records, 0 decision mismatches, 0 probability mismatches, max raw diff 0.0, max calibrated diff 0.0, tolerance 1e-6 |
| Streamlit real-server smoke test (`python scripts/smoke_test_streamlit.py`) | **PASS** — health endpoint `ok`, app root HTTP 200, server terminated |
| Notebook execution (`python scripts/run_notebooks.py`) | **PASS** — `01_toolguard_walkthrough.ipynb` (4 code cells, 0 errors); `02_evaluation_evidence_review.ipynb` (5 code cells, 0 errors) |
| Compile check (`python -m compileall -q app.py src/slm_toolgate scripts`) | **PASS** (exit code 0) |
| AppTest all pages/presets/inference (`tests/test_toolguard_app.py`) | **PASS** — 5 tests: all 7 pages render; pre-inference label hidden; 3 presets run real inference and reveal expected outcomes; switching records re-hides label; System Information integrity/full-608 button |
| Static/config/docs tests (`tests/test_toolguard_repository_static.py`) | **PASS** — 10 tests including EDA PDF 6-page re-read via PyMuPDF and stored notebook error check |
| Service/inference tests (`tests/test_toolguard_services_and_inference.py`) | **PASS** — 10 tests including label redaction, presets, imputation, model metadata, frozen metrics, all-608 parity |
| Manifest tests (`tests/test_toolguard_artifacts_manifest.py`) | **PASS** — 3 tests: 119 frozen entries flagged, 253/253 hash/size verified, repository checks pass with artifacts |

**Environment note:** Commands were invoked with `C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe`. On this machine a different shell `python` resolved to an unrelated environment without project dependencies; users should activate/select a Python environment installed from `requirements.txt` (see `docs/01_INSTALLATION_GUIDE.md`).

## 21. Final outcome

The local repository is structured, documented, tested, and runnable with `streamlit run app.py`. ToolGuard faithfully wraps the frozen LightGBM C → Platt → group CRC policy, reproduces all 608 frozen Phase 4 predictions with zero mismatches, exposes the real model/calibrator/validation rather than a mock, and makes scientific limitations visible. Outstanding items in Section 19 are explicit and were not concealed or fabricated.
