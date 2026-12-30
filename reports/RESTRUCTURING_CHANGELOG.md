# Restructuring Changelog

**Project:** SLM-ToolGate / ToolGuard  
**Date:** 2026-12-30  
**Mode:** Local-only. No GitHub authentication, remote Git operation, API call, push/pull/fetch, or PR was performed.  
**Baseline snapshot:** `reports/00_REPOSITORY_AUDIT.md`; local pre-restructure archive `C:\Users\User\AppData\Local\Temp\opencode\SLM-ToolGate_backup_20261230_pre_restructure.zip`; local Git baseline commit on `main`, work performed on branch `restructure/toolguard`.

## 1. Guiding rule

Restructure **around** the frozen Phase 1–5 research outputs, never **through** them. Existing scientific artifacts stay in their original paths and remain bit-for-bit unchanged (119 frozen Phase 1–4 files verified; 158 existing tests preserved and passing). New code is read-only over frozen artifacts and delegates all prediction/calibration/policy logic to the existing `src/gate/risk_gate.py` `RiskGate`.

## 2. Added — application and service layer

| Path | Change |
|---|---|
| `app.py` | New **ToolGuard** Streamlit application with 7 pages: System Overview, Live Risk Assessment, Model Performance, Dataset Explorer, How the System Works, Research Experiments, System Information. Live page calls real `RiskGate`, hides labels pre-inference, compares with frozen Phase 4, reports timing/integrity, and provides verified presets. |
| `src/slm_toolgate/__init__.py` | Service package marker/version. |
| `src/slm_toolgate/paths.py` | Canonical repository path helpers. |
| `src/slm_toolgate/config.py` | Read-only YAML loading plus `validate_config_consistency()` against frozen gate constants. |
| `src/slm_toolgate/data.py` | Read-only cohort/split/raw/prediction access; `get_public_record()` redacts sensitive label fields; `reveal_ground_truth()` called only after inference; preset verification from frozen predictions; dataset/category/missingness summaries. |
| `src/slm_toolgate/model.py` | `run_fresh_inference()` extracts exact 18 features, verifies frozen artifacts, times real `RiskGate.evaluate()`, compares with frozen Phase 4 row; `verify_all_locked_test_predictions()` runs all 608 rows through real `RiskGate`. |
| `src/slm_toolgate/metrics.py` | Read-only loaders for frozen model/calibration/CRC/locked-test/replay/Phase 5 tables, JSON, and figure catalog. |
| `src/slm_toolgate/integrity.py` | Reuses frozen gate verification; structured integrity checks; `verify_artifact_manifest()`. |

## 3. Added — configurations

| Path | Purpose |
|---|---|
| `configs/project.yaml` | Project metadata, frozen artifact paths, verified demo presets, evidence scopes. |
| `configs/model.yaml` | Frozen LightGBM C and Platt metadata/paths/hashes. |
| `configs/features.yaml` | Exact 18 Configuration C feature display metadata and approved missingness flags. |
| `configs/crc.yaml` | Frozen `group_crc_alpha_0.05` policy constants and sensitivity values. |

All four configs are consistency-checked against `src/gate/gate_config.py` at app startup and in repository checks; runtime drift raises a visible error instead of silently changing behavior.

## 4. Added — documentation and reports

### New numbered guides

- `docs/00_DOCUMENTATION_INDEX.md`
- `docs/01_INSTALLATION_GUIDE.md`
- `docs/02_TOOLGUARD_USER_GUIDE.md`
- `docs/03_SYSTEM_GUIDE.md`
- `docs/04_DATA_AND_FEATURES.md`
- `docs/05_REPRODUCIBILITY_AND_TESTING.md`
- `docs/06_PRESENTATION_GUIDE.md` (12-section presentation + live demo script)
- `docs/07_TROUBLESHOOTING_AND_FAQ.md`

### New/updated reports

- `reports/00_REPOSITORY_AUDIT.md` — pre-restructuring audit, gap analysis, risks, acceptance criteria.
- `reports/05_EDA_REPORT.md` — EDA report based on the supplied PDF and cross-checks on the frozen cohort, with extraction/material limitations.
- `reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md` — consolidated frozen model/calibration/CRC/locked-test/replay/Phase 5 evidence with scopes and limitations.
- `reports/RESTRUCTURING_CHANGELOG.md` — this file.
- `reports/FINAL_EXECUTION_REPORT.md` — final local validation report (created after validation; 19 required items).

### Preserved reference material

- `docs/references/EDA_Original_Report.pdf` — original supplied 6-page PDF, copied byte-for-byte (SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`, identical to `C:\Users\User\Desktop\EDA_AST.pdf`).
- `docs/references/EDA_Extracted_Text.txt` — UTF-8 text extracted with PyMuPDF 1.26.7 for accessibility/search (6 pages, ~5.8k chars).

### Updated root docs

- `README.md` — rewritten with ToolGuard quick start, pages, presets, architecture, frozen hashes, validation commands, documentation map, explicit limitations and data/licensing cautions while preserving existing research results and reproduction commands.
- `DATA_CARD.md` — strengthened with ToolGuard data-handling rules, EDA reference provenance, licensing boundaries, and doc cross-links; preserved all original dataset facts.
- `REPRODUCIBILITY.md` — extended with ToolGuard launch/validation, manifest workflow, app-specific verification evidence, notebooks, CI description, and preserved all original frozen reproduction commands/seeds/hashes.

## 5. Added — tooling, notebooks, manifest, CI

| Path | Purpose |
|---|---|
| `scripts/build_artifact_manifest.py` | Builds `artifacts/manifest.json` with SHA-256/size/category/frozen flag for frozen and deliverable files. |
| `scripts/verify_artifacts.py` | Verifies manifest entries; exits nonzero on missing/mismatch. |
| `scripts/run_tests.py` | Runs full pytest suite from repo root with UTF-8 output. |
| `scripts/repo_checks.py` | Reusable checks: required structure, forbidden frameworks/dirs, docs links, secrets, config consistency, frozen integrity, manifest. |
| `scripts/check_repository.py` | CLI wrapper with `--skip-artifact-checks` for lightweight environments. |
| `scripts/verify_fresh_inference.py` | Runs fresh inference on all 608 locked-test records vs frozen Phase 4. |
| `scripts/smoke_test_streamlit.py` | Starts real headless Streamlit server on a free port, verifies `/_stcore/health = ok` and root HTTP 200, terminates server. |
| `scripts/run_notebooks.py` | Executes notebooks in temporary copies via `nbclient`; fails on cell errors; does not mutate repository notebooks. |
| `notebooks/01_toolguard_walkthrough.ipynb` | Executed walkthrough of service layer, presets, fresh inference, and 608-row verification. |
| `notebooks/02_evaluation_evidence_review.ipynb` | Executed read-only review of frozen model/calibration/CRC/Phase 5 evidence with scope notes. |
| `artifacts/manifest.json` | Generated hash/size manifest covering frozen + deliverable files. |
| `.streamlit/config.toml` | Local light theme + headless server defaults, no secrets. |
| `.github/workflows/python-tests.yml` | CPU-only workflow file with honest conditional artifact checks (not executed remotely). |
| New tests under `tests/` | Coverage for configs, service layer, label redaction, real inference parity, app pages/presets/inference, repository structure/docs/manifest/notebooks. |

## 6. Changed files (existing files modified)

| File | Change | Rationale |
|---|---|---|
| `README.md` | Rewritten/expanded (content above) | Make ToolGuard and local reproducibility the entry point without losing research detail. |
| `DATA_CARD.md` | Expanded (content above) | Document EDA reference provenance, Git-ignore licensing boundary, and ToolGuard handling. |
| `REPRODUCIBILITY.md` | Expanded (content above) | Add local app/manifest/test/notebook/CI validation while preserving frozen protocol. |
| `requirements.txt` | Extended with Streamlit 1.52.2, PyYAML 6.0.3, nbformat 5.10.4, nbclient 0.10.2, nbconvert 7.16.6 and clarified optional PyMuPDF/torch lines | Required for app, configs, notebooks; existing pins retained. |
| `pyproject.toml` | Added pytest `pythonpath = ["src", "scripts"]` | Support tests importing new services and scripts; consolidated pytest config. |
| `pytest.ini` | **Removed** | Duplicate pytest configuration; `pyproject.toml` is the single source of truth. |

## 7. Explicitly unchanged / preserved

- **All frozen Phase 1–4 artifacts:** 119 files verified by `src/gate/gate_config.py` snapshot/manifests — unchanged. Key hashes (cohort, split, LightGBM C, Platt, Phase 3/4 manifests, CRC results) verified before/after.
- **Existing model, calibrator, thresholds, dataset, split, labels:** not retrained, not refit, not altered; `lambda = 0.17501723653727247`, `alpha = 0.05`, `policy = group_crc_alpha_0.05`.
- **Existing `src/gate/` implementation:** unchanged; wrapped only.
- **Existing Phase 1–5 scripts and tests:** unchanged in place; baseline 158 tests continue to pass.
- **Existing results (`results/phase2`–`phase5`, `results/gate`, `results/comparison`), figures, and frozen reports:** preserved at original paths. Phase 5 limitations preserved: no actual Qwen re-inference, no Llama predictions, feature-level synthetic drift only, deferred Phase 3 repeated-split analysis, unresolved licensing/provenance and human label adjudication.
- **Existing root research documents:** `reports/FINAL_PROJECT_REPORT.md`, `reports/FINAL_PRESENTATION_OUTLINE.md`, and all Phase/audit reports untouched.
- **Existing local backup:** pre-restructure zip left in temp directory.

## 8. Git and local-only handling

- A local Git repository was initialized inside the project directory (it originally sat within a broader parent repo at `C:\Users\User` with no local `.git`) to isolate changes; baseline commit created on `main`, work on `restructure/toolguard`.
- No remote is configured or contacted. No GitHub authentication/API/PR/push/pull/fetch was performed at any point.
-`.gitignore` now ignores Python caches/venvs/secrets and, conservatively, `data/`, `models/`, `results/`, `*.zip` due to unresolved benchmark licensing. Existing files remain on disk untouched.
- `.gitattributes` added to normalize text line endings and mark binary artifacts appropriately.

## 9. Intentionally not done

- Did not fabricate Qwen schema-drift re-inference or Llama cross-model results.
- Did not complete the deferred Phase 3 repeated-split 500–1,000 split audit.
- Did not resolve upstream BFCL source JSON provenance/licensing or full human label adjudication.
- Did not remove or rename any frozen artifact, even duplicates or historical drafts.
- Did not perform any remote/cloud/GitHub operation; CI workflow is provided as a local file for future use only.

---

# Redesign pass — 2026-12-30 (post-restructure, still local-only)

The first restructuring commit (`bc5c9c1`) established the research-preserving service layer and a functional single-file app. This final pass redesigned the visual language and split the presentation layer into maintained modules. Sections 1–9 above remain the historical record of the first pass; where page names differ, the redesign uses the exact seven destinations **Overview, Risk Assessment, Model Performance, Dataset Explorer, Methodology, Research Experiments, System Diagnostics**.

## 10. Redesign additions

| Area | Files | Purpose |
|---|---|---|
| Thin entry point | `app.py` | Sets page config, loads theme/navigation, routes to one page renderer; contains no ML or policy logic. |
| Configuration package | `src/slm_toolgate/config/__init__.py`, `src/slm_toolgate/config/settings.py` | Read-only config loading and frozen-gate consistency validation. |
| Data repository package | `src/slm_toolgate/data/__init__.py`, `src/slm_toolgate/data/data_repository.py` | Read-only cohort/split/prediction/reveal access; `get_public_record()` redacts labels; `reveal_ground_truth()` only explicit post-inference. |
| Domain contracts | `src/slm_toolgate/domain/__init__.py`, `src/slm_toolgate/domain/schemas.py` | Shared typed dataclasses (`InferenceOutcome`, `IntegrityCheck`) and probability tolerance constant. |
| Services | `src/slm_toolgate/services/__init__.py`, `dataset_service.py`, `evaluation_service.py`, `inference_service.py`, `integrity_service.py`, `system_service.py` | Canonical orchestration. `inference_service.py` is the only module allowed to call `RiskGate.from_artifacts()` and `gate.evaluate(feature_vector)`; `system_service.py` also owns the documentation catalog. |
| Analytics | `src/slm_toolgate/analytics/__init__.py`, `metrics.py`, `visualizations.py` | Frozen evidence transforms and shared dark Plotly figure builders. |
| UI core | `src/slm_toolgate/ui/__init__.py`, `theme.py`, `navigation.py`, `state.py`, `cache.py` | Dark token/CSS theme, seven sidebar destinations grouped Workspace/Research/System, state transitions, cached loaders. |
| UI components | `src/slm_toolgate/ui/components/__init__.py`, `layout.py`, `features.py`, `result.py`, `figures.py` | Reusable headers, cards, pills, callouts, step/stage cards, grouped 18-feature inspector, decision result panel, figure wrappers. |
| UI pages | `src/slm_toolgate/ui/pages/__init__.py`, `overview.py`, `risk_assessment.py`, `model_performance.py`, `dataset_explorer.py`, `methodology.py`, `research_experiments.py`, `system_diagnostics.py` | One renderer per destination, presentation-only. |
| Utilities | `src/slm_toolgate/utils/__init__.py`, `formatting.py`, `paths.py` | Formatting/escaping and canonical path helpers. |
| Compatibility shims | `src/slm_toolgate/model.py`, `metrics.py`, `integrity.py`, `paths.py` | Re-export canonical modules so existing scripts/notebooks/tests keep importing without duplicating logic. |
| Theme/Plotly pins | `.streamlit/config.toml`, `requirements.txt`, `pyproject.toml` | Dark base surfaces, no default toolbar chrome; `plotly==6.5.0` added consistently. |
| Tests | `tests/test_toolguard_redesign.py`, updated `tests/test_toolguard_app.py`, updated `tests/test_toolguard_repository_static.py` | Architecture, shims, navigation, theme, Plotly, components, feature inspector, result, analytics, cache, state, config errors, docs/reports/screenshots, exact page UI behavior, architecture boundary. |
| Documentation | `README.md`, `docs/00_DOCUMENTATION_INDEX.md`, `docs/01_INSTALLATION_GUIDE.md`, `docs/02_TOOLGUARD_USER_GUIDE.md`, `docs/03_SYSTEM_GUIDE.md`, `docs/04_DATA_AND_FEATURES.md`, `docs/05_REPRODUCIBILITY_AND_TESTING.md`, `docs/06_PRESENTATION_GUIDE.md`, `docs/07_TROUBLESHOOTING_AND_FAQ.md`, `DATA_CARD.md`, `REPRODUCIBILITY.md` | Updated to the seven exact destinations, modular architecture, `streamlit run app.py`, Plotly dependency, verification commands, and preserved limitations/licensing boundaries. |
| Reports and screenshots | `reports/UI_AND_ARCHITECTURE_AUDIT.md`, `reports/UI_REDESIGN_AND_QA.md`, `reports/FINAL_REDESIGN_EXECUTION_REPORT.md`, `docs/screenshots/01_overview.png` … `10_system_diagnostics.png` | Baseline audit (19 areas), real-browser QA record, final execution report, and ten captured page/state screenshots. |

## 11. File-by-file cleanup log

| Group | Path | Action | Reason |
|---|---|---|---|
| A. Remove flat modules replaced by packages | `src/slm_toolgate/config.py` | Deleted; replaced by `src/slm_toolgate/config/{__init__,settings}.py` | Avoid duplicate module/package names and keep configuration in a package. |
| A. Remove flat modules replaced by packages | `src/slm_toolgate/data.py` | Deleted; replaced by `src/slm_toolgate/data/{__init__,data_repository}.py` | Keep read-only data access and label-redaction boundary explicit. |
| B. Convert moved modules to thin re-export shims | `src/slm_toolgate/model.py` | Rewritten as shim over `services.inference_service` / `domain.schemas` | Preserve legacy imports; no duplicated inference logic. |
| B. Convert moved modules to thin re-export shims | `src/slm_toolgate/metrics.py` | Rewritten as shim over `services.evaluation_service` | Preserve legacy evidence loader imports. |
| B. Convert moved modules to thin re-export shims | `src/slm_toolgate/integrity.py` | Rewritten as shim over `services.integrity_service` / `domain.schemas` | Preserve legacy integrity imports. |
| B. Convert moved modules to thin re-export shims | `src/slm_toolgate/paths.py` | Rewritten as shim over `utils.paths` | Preserve legacy path imports. |
| C. Collapse monolithic app | `app.py` | Reduced from full single-file UI to page router; presentation split into `ui/pages/*` and `ui/components/*` | Separate concerns and eliminate mixed styling/logic. |
| D. Remove dead/empty directories and caches | `src/tests/` (empty), `.pytest_cache/`, root/`scripts/`/`tests/`/`src/` `__pycache__/`, `src/gate/__pycache__/`, `src/slm_toolgate/**/__pycache__/` | Removed local cache/build leftovers | Keep working tree clean; protected BFCL `__pycache__` directories were left untouched. |
| E. Boundary enforcement | `scripts/repo_checks.py` | Added redesigned required paths/reports and AST-based `check_ui_architecture_boundary()` | Fails if UI/app imports `gate`/`joblib`/`lightgbm` or references `.joblib`, or if any module other than `inference_service.py` calls `RiskGate.from_artifacts()`; requires `gate.evaluate(feature_vector)`. |
| F. Browser-found rendering fixes | `src/slm_toolgate/ui/components/features.py`, `ui/components/layout.py`, `ui/pages/methodology.py`, `ui/pages/overview.py` | Emitted compact single-line HTML for inspector/step/stage/formula blocks; removed Markdown backticks from preset IDs | Prevent Streamlit Markdown from rendering HTML as code blocks or literal backticks. |
| F. Browser-found CSS fixes | `src/slm_toolgate/ui/theme.py` | Descendant button selectors for Streamlit 1.52 wrappers; nested paragraph inheritance; horizontal-scroll table wrapper | Fix primary-button contrast, sidebar nav rules, and clipped wide tables. |
| F. Browser-found chart fixes | `src/slm_toolgate/analytics/visualizations.py` | Legend moved below plotting area with dynamic margins and 380 px default height | Eliminate Plotly title/legend overlap across shared charts. |
| F. Encoding cleanup | `src/slm_toolgate/ui/pages/model_performance.py` | Corrected `Phase 2–5`, `·`, `α`, `λ` | Remove mojibake before delivery. |
| G. Test maintenance | `tests/test_toolguard_app.py`, `tests/test_toolguard_repository_static.py`, `tests/test_toolguard_redesign.py` | Updated for exact page names/buttons/explicit reveal/608 verification; added redesign coverage and static boundary checks | Keep tests aligned with the redesigned interface and architecture. |

## 12. Tests run after each cleanup group

These are actual local `pytest` invocations (Python 3.13.5, `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`):

| Cleanup/checkpoint group | Command (abbreviated) | Observed result |
|---|---|---|
| Group A/B/C architecture + shim group | `pytest tests/test_toolguard_repository_static.py tests/test_toolguard_redesign.py` | Initially failed only on pending redesign reports; final combined run in Group F below passes. |
| Group F UI/components/CSS/chart fixes | `pytest tests/test_toolguard_redesign.py tests/test_toolguard_app.py tests/test_toolguard_services_and_inference.py tests/test_toolguard_repository_static.py tests/test_toolguard_artifacts_manifest.py` | Final combined run after reports and manifest rebuild: **42 passed**. Standalone UI/redesign + app subset also passed **18 passed**. |
| Static compile check | `python -m compileall -q app.py src/slm_toolgate tests scripts` | Passed (exit code 0); generated bytecode caches removed afterward. |
| Full repository suite | `python scripts/run_tests.py` | **200 passed** (final run after manifest rebuild; see `reports/FINAL_REDESIGN_EXECUTION_REPORT.md`). |
| Repository checks | `python scripts/check_repository.py` | All checks passed after final manifest rebuild (required structure, forbidden frameworks, docs links, secrets, config consistency, frozen integrity, manifest, UI architecture boundary). |
| Artifact verification | `python scripts/verify_artifacts.py` | All manifest entries verified after final rebuild. |
| Fresh inference verification | `python scripts/verify_fresh_inference.py` | 608/608 locked-test records reproduced with 0 decision and 0 probability mismatches. |
| Streamlit smoke test | `python scripts/smoke_test_streamlit.py` | Headless server health `ok` and HTTP 200. |
| Notebook execution | `python scripts/run_notebooks.py` | Both ToolGuard notebooks executed in temporary copies without cell errors. |

## 13. Redesign preservation statement

- All 119 frozen Phase 1–4 files remain byte-for-byte unchanged (verified by `verify_artifacts.py` / `check_repository.py`).
- No model retraining, calibrator refitting, threshold change, split edit, label edit, or Phase 1–5 evidence rewrite was performed.
- Frozen policy unchanged: LightGBM Configuration C → Platt scaling → `group_crc_alpha_0.05`, `alpha = 0.05`, `lambda = 0.17501723653727247`, execute iff calibrated `p_fail <= lambda`.
- Scientific limitations remain explicit in the app and docs: Phase 5A is feature-level synthetic drift only (not actual Qwen schema-drift re-inference), Phase 5C has no Llama predictions and is blocked, Phase 3 repeated-split sensitivity audit remains deferred, benchmark licensing/provenance and human label adjudication remain unresolved.
- No remote Git, GitHub, API, push/pull/fetch, or cloud operation was performed. Redesign work remains local on branch `restructure/toolguard`.
