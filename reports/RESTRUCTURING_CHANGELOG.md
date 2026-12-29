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
