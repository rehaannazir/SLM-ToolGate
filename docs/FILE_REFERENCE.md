# File Reference

**Project:** SLM-ToolGate / ToolGuard
**Scope:** where files live, what they do, and which files are frozen, tracked,
or excluded.
**Last updated:** 2027-01-02

Related documents: [Project Architecture](PROJECT_ARCHITECTURE.md) ·
[Developer Onboarding Guide](DEVELOPER_ONBOARDING_GUIDE.md) ·
[Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) ·
[Documentation Index](00_DOCUMENTATION_INDEX.md)

## 1. Root files

| Path | Purpose |
|---|---|
| `app.py` | Thin Streamlit router: theme, state, sidebar, eight-destination dispatch |
| `README.md` | Project entry point, scope, results, quick start, limitations, docs map |
| `CHANGELOG.md` | Release-by-release changes and preserved frozen invariants |
| `VERSION_HISTORY.md` | Version lineage, tags, commit history, publication/tag policy |
| `RESEARCH_COMPLETION_STATUS.md` | Six-status research completion summary (V3 tables + V4 addendum) |
| `REPRODUCIBILITY.md` | Frozen research reproduction protocol, seeds, hashes, commands |
| `DATA_CARD.md` | Dataset composition, provenance, licensing, labels, splits, governance |
| `LICENSE` | MIT license for original project code/documentation/figures only |
| `pyproject.toml` | Package metadata, pinned dependencies, setuptools package list, pytest config |
| `requirements.txt` | Pinned runtime/dev dependencies (optional live packages commented) |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Hardened local container assets (syntax validated; build unverified on this host) |
| `.gitignore`, `.gitattributes` | Ignore rules for local artifacts/secrets/caches; line-ending policy |
| `.streamlit/config.toml` | Dark theme and headless server defaults |
| `.github/workflows/python-tests.yml` | CPU-only CI workflow with honest artifact checks/skips |

## 2. Configuration (`configs/`)

| Path | Purpose |
|---|---|
| `configs/project.yaml` | Project/app metadata, artifact paths, verified presets, evidence scopes |
| `configs/model.yaml` | Model/calibrator metadata and frozen hashes for display/tooling |
| `configs/features.yaml` | 18-feature display metadata and approved missingness flags |
| `configs/crc.yaml` | Frozen CRC policy constants |
| `configs/runtime_profiles.yaml` | `local_demo`, `staging_controlled`, `production_restricted` security/execution profiles |

YAML configs must remain consistent with `src/gate/gate_config.py`;
`slm_toolgate.config.validate_config_consistency()` enforces this at runtime.

## 3. Frozen gate (`src/gate/`)

| Path | Purpose |
|---|---|
| `src/gate/__init__.py` | Package export |
| `src/gate/gate_config.py` | Authoritative frozen feature names, hashes, policy constants, snapshot and input verification |
| `src/gate/risk_gate.py` | `RiskGate`: feature validation, LightGBM score, Platt calibration, CRC decision |
| `src/gate/schemas.py` | `GateConfig`, `GateResult` dataclasses |

These files are part of the frozen decision logic. Do not fork or alter them to
change behavior.

## 4. Application package (`src/slm_toolgate/`)

### 4.1 Core/application packages

| Path | Purpose |
|---|---|
| `src/slm_toolgate/__init__.py` | Package marker |
| `config/settings.py` | Read-only YAML loading, path/constant consistency checks |
| `data/data_repository.py` | Read-only frozen data access, public-record redaction, explicit ground-truth reveal |
| `domain/schemas.py` | Shared inference/integrity dataclasses and tolerance |
| `utils/paths.py`, `utils/formatting.py` | Canonical paths and formatting helpers |
| `model.py`, `metrics.py`, `integrity.py`, `paths.py` | Backward-compatible re-export shims (no duplicate logic) |

### 4.2 Services

| Path | Purpose |
|---|---|
| `services/__init__.py` | Service exports |
| `services/dataset_service.py` | Frozen summaries, verified presets, data-card access |
| `services/evaluation_service.py` | Frozen metric/result tables and JSON access |
| `services/inference_service.py` | Exact 18-feature vector -> `RiskGate.evaluate()`, Phase 4 comparison, single `RiskGate.from_artifacts()` call site |
| `services/integrity_service.py` | Frozen gate verification and artifact-manifest verification wrappers |
| `services/system_service.py` | Availability, dependency, environment, docs catalog/status snapshot |
| `services/production_inference.py` | Extraction + fail-closed all-`COMPLETE` gate + frozen RiskGate + monitoring + optional controlled execution |
| `services/live_playground.py` | Streamlit-independent Live Playground orchestration, runtime state, stage pipeline, evidence/audit reads |
| `services/stage_events.py` | Stage event/status tracker and serialization helpers |
| `services/live_demo.py` | Notebook/CLI live demo orchestration, scenarios A/B/C, evidence writers |
| `services/v3_service.py` | Read-only V3 status summaries for UI tabs |

### 4.3 Operational ML modules

| Path | Purpose |
|---|---|
| `features/extractor.py` | Exact 18-feature Configuration C extractor with per-feature statuses and frozen-compatible formulas |
| `features/embeddings.py` | Local-only pinned MiniLM embedding backend (256-token mean pooling, L2 normalization) |
| `adapters/base.py` | Adapter request/result contracts, pinned IDs, trace/token-stat dataclasses |
| `adapters/local_hf.py` | Local-only Qwen Transformers adapter: CUDA FP16, pinned revision, greedy generation, token stats, cache inspection |
| `adapters/parsing.py` | Strict V5.2 `<tool_call>` parser, coercion, malformed diagnostics, token span helpers |
| `execution/executor.py` | Allowlist-only controlled tool executor, policy/argument validation, process worker invocation |
| `execution/worker.py` | Isolated worker subprocess entry point for importable top-level pure handlers |
| `execution/audit.py` | Redacted append-only JSONL audit log |
| `adjudication/schemas.py`, `service.py`, `agreement.py` | Human review schemas, template/register/label validation, Cohen kappa / Krippendorff alpha |
| `registry/model_registry.py` | Hash-verified append-only frozen model registry with tamper checks |
| `monitoring/monitoring.py` | Privacy-preserving JSONL prediction event store and summaries/alerts |
| `drift/detector.py` | PSI, KS, missing-rate delta, schema-signature drift heuristics |
| `security/guards.py` | Runtime profiles, request limits, API-key auth, rate limiting, log sanitization |
| `research/repeated_splits.py`, `feasibility.py` | Isolated Stage 3 repeated-split audit and Stage 4/5 feasibility status logic |

### 4.4 Analytics and UI

| Path | Purpose |
|---|---|
| `analytics/metrics.py` | Chart-data transforms and feature grouping helpers |
| `analytics/visualizations.py` | Shared dark Plotly figure builders |
| `ui/theme.py` | Palette constants, global CSS, status tones |
| `ui/navigation.py` | Eight destinations grouped under Workspace/Research/System; sidebar policy |
| `ui/state.py` | Label-safe inference/reveal session state transitions |
| `ui/cache.py` | Cached read-only services/figures and the single cached Playground runtime |
| `ui/components/layout.py` | Escaped HTML/CSS layout helpers, cards, tables, badges, callouts |
| `ui/components/features.py` | Grouped exact-18 feature inspector |
| `ui/components/figures.py` | Plotly render helper |
| `ui/components/result.py` | Decision panel, probability gauge, decision tones |
| `ui/pages/overview.py` | Landing evidence, risk-coverage and decision-footprint charts, presets |
| `ui/pages/live_playground.py` | Live Playground page: banner, explicit model load, query form, six result tabs, session history, Scenario B/C panels |
| `ui/pages/risk_assessment.py` | Label-safe record inspection, explicit inference, explicit reveal |
| `ui/pages/model_performance.py` | Frozen selection/calibration/CRC/locked-test/category evidence |
| `ui/pages/dataset_explorer.py` | Cohort/split/category/feature/missingness/EDA explorer |
| `ui/pages/methodology.py` | Pipeline, schema, calibration/CRC explanation, evidence scopes, limitations |
| `ui/pages/research_experiments.py` | Phase 5 cards + V3 research completion and adjudication review tabs |
| `ui/pages/system_diagnostics.py` | Integrity/artifact/env/dependency/trace checks, 608-row verify button, V3 operations tab |

## 5. Legacy/frozen research scripts (`src/*.py`)

These implement the original frozen Phase 1–5 pipeline and remain runnable
read-only against isolated outputs; ToolGuard imports only the pieces it needs
(for example `phase5_common.compute_s` and `gate.gate_config`).

- **Audit/EDA:** `audit_common.py`, `dataset_audit.py`, `dataset_integrity.py`,
  `dataset_inventory.py`, `feature_audit.py`, `label_validation.py`,
  `leakage_audit.py`, `manual_sampling.py`, `parser_audit.py`,
  `split_distribution_audit.py`, `validate_ai_label_audit.py`,
  `validate_phase2_cohorts.py`.
- **Phase 2:** `prepare_phase2_grouped_split.py`, `build_phase2_cohorts.py`,
  `phase2_common.py`, `phase2_lightgbm.py`, `phase2_logistic_regression.py`,
  `phase2_random_forest.py`, `phase2_tree_common.py`,
  `phase2_tree_models_comparison.py`.
- **Phase 3:** `phase3_common.py`, `phase3_probability_calibration.py`,
  `phase3_conformal_risk_control.py`.
- **Phase 4/5/reporting:** `phase4_final_test_evaluation.py`,
  `phase5_common.py`, `run_project_pipeline.py`, `run_phase5_pipeline.py`,
  `run_offline_replay.py`, `run_schema_drift_experiment.py`,
  `run_window_recalibration.py`, `run_cross_model_experiment.py`,
  `build_comparative_analysis.py`, `build_phase5_comparison.py`,
  `build_project_report.py`, `build_final_project_report.py`,
  `build_human_adjudication_queue.py`.
- **V3 runners:** `run_repeated_split_analysis.py`, `run_qwen_schema_drift.py`,
  `run_llama_cross_model.py`.

## 6. Scripts (`scripts/`)

| Path | Purpose |
|---|---|
| `check_repository.py` | CLI wrapper for `repo_checks.run_all_checks()` |
| `repo_checks.py` | Required structure, forbidden framework, Markdown link, secret, UI/service boundary, config, frozen integrity, manifest checks |
| `validate_project.py` | Integrated 11-check validation: compile, imports, repo checks, registry, Stage 3, adjudication, feature extractor, profiles, Docker syntax, 608-row inference, packaging metadata |
| `verify_artifacts.py` | Verify `artifacts/manifest.json` hashes/sizes |
| `verify_fresh_inference.py` | Fresh 608-row locked-test inference comparison |
| `verify_v3_features.py` | Full-row feature verification against frozen raw master |
| `build_artifact_manifest.py` | Rebuild deterministic `artifacts/manifest.json` |
| `build_v3_registry.py` | Build/verify immutable model registry |
| `build_live_demo_bundle.py` | Build source + minimal frozen-artifact Colab bundle with per-file manifest |
| `run_live_demo.py` | Live demo CLI / `--status-only` honest readiness probe |
| `launch_live_playground_colab.py` | Loopback-only Streamlit launcher for Route A with preflight checks and status JSON |
| `diagnose_live_playground.py` | Layered Playground diagnostics; browser render always `NOT_VERIFIED` |
| `run_tests.py` | Run full pytest suite with UTF-8 output |
| `run_notebooks.py` | Execute offline notebooks 01/02 in temporary copies (optional `--include-live` for 03/04 on GPU) |
| `smoke_test_streamlit.py` | Real headless Streamlit health/root HTTP check |
| `healthcheck.py` | Container healthcheck helper |
| `init_adjudication_templates.py` | Initialize blank adjudication template/register |
| `adjudication_agreement.py` | Compute Cohen kappa / Krippendorff alpha report from reviewer labels |

## 7. Tests (`tests/`)

- **Research/phase tests:** `test_ai_label_audit.py`,
  `test_comparative_analysis.py`, `test_dataset_audit.py`,
  `test_offline_replay.py`, `test_phase2_cohorts.py`,
  `test_phase2_lightgbm.py`, `test_phase2_logistic_regression.py`,
  `test_phase2_random_forest.py`, `test_phase3_conformal_risk_control.py`,
  `test_phase3_probability_calibration.py`,
  `test_phase4_final_test_evaluation.py`,
  `test_phase5_comparison_and_reporting.py`,
  `test_phase5_schema_drift.py`, `test_phase5_window_recalibration.py`,
  `test_risk_gate.py`.
- **Application/service tests:** `test_toolguard_app.py`,
  `test_toolguard_artifacts_manifest.py`, `test_toolguard_redesign.py`,
  `test_toolguard_repository_static.py`,
  `test_toolguard_services_and_inference.py`.
- **V3 operational tests:** `test_v3_adjudication.py`, `test_v3_execution.py`,
  `test_v3_operations.py`, `test_v3_production_service.py`,
  `test_v3_research_and_features.py`.
- **Live integration tests:** `test_live_qwen_integration.py` (parser,
  adapters, deterministic fake-tensor traces, feature/gate/execution/audit
  contracts) and `test_live_playground.py` (25 Playground orchestration/UI/
  launcher/diagnostic tests, including test-adapter paths).

Artifact-dependent tests require authorized local `data/`, `models/`, and
`results/` files; static tests run without them. Tests use deterministic fake
tensors where noted; they are not live Qwen evidence.

## 8. Notebooks (`notebooks/`)

| Path | Purpose |
|---|---|
| `01_toolguard_walkthrough.ipynb` | Offline walkthrough: services, config/integrity, fresh inference vs Phase 4, 608-row verification; shipped with stored outputs |
| `02_evaluation_evidence_review.ipynb` | Offline read-only review of selection/calibration/CRC/test/Phase 5 evidence; shipped with stored outputs |
| `03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb` | GPU runtime preflight + one pinned Qwen smoke generation; no RiskGate/tool execution; no stored outputs |
| `04_SLM-ToolGate_Live_Qwen_Demo.ipynb` | GPU end-to-end demo: bundle load/staleness check, pinned downloads, preflight, Route A Playground launcher or Route B kernel pipeline, scenarios A/B/C, evidence export; no stored outputs |
| `SLM-ToolGate.code-workspace` | Local VS Code workspace convenience file; **not** part of the release (untracked, excluded) |

## 9. Artifacts and adjudication metadata

| Path | Purpose |
|---|---|
| `artifacts/manifest.json` | Deterministic manifest (`manifest_version` 1.0) for deliverable files |
| `artifacts/model_registry/registry.json` | Append-only hash-verified frozen model registry (one entry) |
| `adjudication/README.md`, `REVIEW_INSTRUCTIONS.md`, `RUBRIC.md` | Human adjudication workflow and rubric |
| `adjudication/templates/pilot_review_template.csv` | Blank 40-row pilot review template |
| `adjudication/register.csv` | Review register (no fabricated labels) |
| `adjudication/labels/README.md` | Per-reviewer label directory contract (labels absent until reviewers save) |

## 10. Documentation (`docs/`)

| Path | Purpose |
|---|---|
| `00_DOCUMENTATION_INDEX.md` | Entry index and docs map |
| `01_INSTALLATION_GUIDE.md` | Beginner installation and first-run checklist |
| `02_TOOLGUARD_USER_GUIDE.md` | Destination-by-destination app guide (eight destinations) |
| `03_SYSTEM_GUIDE.md` | Architecture, modules, inference, calibration, CRC |
| `04_DATA_AND_FEATURES.md` | Dataset, splits, 18 features, missingness, governance |
| `05_REPRODUCIBILITY_AND_TESTING.md` | Validation scripts, manifest, notebooks, CI |
| `06_PRESENTATION_GUIDE.md` | 12-section presentation and demo script |
| `07_TROUBLESHOOTING_AND_FAQ.md` | Common errors and honest scope answers |
| `ARTIFACTS_AND_DATA_SETUP.md` | Excluded artifacts, hashes, provisioning steps |
| `EXCLUDED_ARTIFACTS_INVENTORY.csv` | Full excluded local artifact size/SHA-256 inventory |
| `DEVELOPER_ONBOARDING_GUIDE.md` | New-contributor workflow, rules, commands, debugging |
| `PROJECT_ARCHITECTURE.md` | System layers, module boundaries, flows, invariants |
| `FILE_REFERENCE.md` | This file |
| `INSTALLATION_AND_REPRODUCIBILITY.md` | Detailed setup and reproducibility protocol |
| `RELEASE_AND_VERSIONING.md` | Version history, tag policy, release gates/publication |
| `KNOWN_LIMITATIONS.md` | Live-demo limitations and claim boundaries |
| `LIVE_QWEN_INTEGRATION.md` | Pinned live Qwen integration details and Colab path |
| `LIVE_PLAYGROUND_GUIDE.md` | Live Playground runtime, tabs, safety, privacy, verification boundary |
| `LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md` | Professor demo walkthrough and GPU launch route |
| `PRESENTATION_DEMO_RUNBOOK.md` | Notebook live GPU demo runbook and Q&A guardrails |
| `version-1/V1_OVERVIEW.md`, `version-2/V2_OVERVIEW.md` | Version overviews |
| `releases/V1_RELEASE_NOTES.md`, `releases/V2_RELEASE_NOTES.md` | GitHub release descriptions |
| `references/EDA_Original_Report.pdf`, `references/EDA_Extracted_Text.txt` | Preserved supplied EDA PDF (terms to confirm) and text export |
| `screenshots/*.png` | Ten browser-captured ToolGuard screenshots |

## 11. Reports (`reports/`)

- **Frozen research reports:** `00_REPOSITORY_AUDIT.md`, `05_EDA_REPORT.md`,
  `06_MODEL_PERFORMANCE_AND_VALIDATION.md`, `FINAL_PROJECT_REPORT.md`,
  `FINAL_PRESENTATION_OUTLINE.md`, `RESTRUCTURING_CHANGELOG.md`,
  `FINAL_EXECUTION_REPORT.md`, `FINAL_REDESIGN_EXECUTION_REPORT.md`,
  `UI_AND_ARCHITECTURE_AUDIT.md`, `UI_REDESIGN_AND_QA.md`,
  `GITHUB_RELEASE_AUDIT.md`, `GITHUB_PUBLICATION_REPORT.md`, plus
  `reports/phase2/`, `phase3/`, `phase4/`, `phase5/`, `figures/`, `audits/`.
- **V3 reports:** `ADVANCEMENT_BASELINE_AUDIT.md`,
  `REPEATED_SPLIT_ANALYSIS_REPORT.md`, `V3_PRODUCTION_READINESS_MATRIX.md`,
  `FINAL_COMPLETION_AUDIT.md`, `FINAL_V3_EXECUTION_REPORT.md`,
  `V3_FINAL_GAP_AUDIT.md`, and the verification summaries under
  `reports/v3/` (feature, Qwen runtime, pipeline, execution/security, schema
  drift, adjudication, provenance, monitoring/drift, registry, security,
  UI, packaging).
- **Historical note:** reports describing V1–V3 states are preserved as
  historical evidence and are not rewritten when later releases add features.

## 12. Excluded local artifacts (`data/`, `models/`, `results/`)

These directories are present locally for authorized research use and are
ignored by Git. The complete current inventory with sizes and SHA-256 hashes is
in `docs/EXCLUDED_ARTIFACTS_INVENTORY.csv` (data: 74 files, models: 13 files,
results: 150 deterministic files = 237 files total; the host-specific
`results/phase5/schema_drift/schema_drift_summary.json` is intentionally
excluded from the inventory and manifest).

- **`data/`:** raw BFCL-derived Qwen run files, audit/interim/processed cohorts,
  grouped split files, and derived tables.
- **`models/`:** frozen LightGBM/Random Forest/Logistic Regression joblib
  artifacts and the selected Platt calibrator.
- **`results/`:** frozen Phase 2–5 outputs, Weeks 7–8 replay, V3 isolated
  outputs (`results/v3/`), and local live-demo evidence (`results/live_demo/`).
  The archived `results/live_demo/live_demo_bundle.zip` and preserved
  `presentation_bundle.zip`/release bundle zips are local evidence and are not
  tracked.

See [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) and
[DATA_CARD.md](../DATA_CARD.md) before copying, redistributing, or force-adding
any excluded file.
