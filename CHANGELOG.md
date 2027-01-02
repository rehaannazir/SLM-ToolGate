# Changelog

All notable changes to SLM-ToolGate / ToolGuard are documented here.
Release tags target the validated commits recorded in
[`VERSION_HISTORY.md`](VERSION_HISTORY.md). Frozen research artifacts were never
retrained, refit, relabeled, or overwritten.

## [4.0.0-rc.1] – 2027-01-02 – Live Playground + Release Documentation Audit

### Added

- **Live Playground** (eighth Streamlit destination) in
  `src/slm_toolgate/ui/pages/live_playground.py`, with Streamlit-independent
  orchestration in `services/live_playground.py` and `services/stage_events.py`.
  It accepts arbitrary text, loads pinned `Qwen/Qwen2.5-3B-Instruct` revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1` in FP16 on CUDA only (no CPU
  fallback), parses with the strict V5.2 parser (`adapters/parsing.py`),
  extracts all 18 frozen features fail-closed, calls the unchanged frozen
  `RiskGate`, enforces ToolGuard allowlist/argument policy, can execute
  allowlisted pure handlers in a fresh worker subprocess only on `EXECUTE`, and
  writes real monitoring/JSONL audit events. It fails closed without CUDA/pinned
  weights and requires explicit **LOAD PINNED QWEN MODEL** confirmation.
- Six Playground result tabs, session history/counts, and separately labelled
  Scenario B manual security test and Scenario C frozen benchmark replay.
- Live demo tooling: `services/live_demo.py`, `scripts/run_live_demo.py`,
  `scripts/build_live_demo_bundle.py`, `scripts/launch_live_playground_colab.py`,
  `scripts/diagnose_live_playground.py`, and notebooks
  `03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb` and
  `04_SLM-ToolGate_Live_Qwen_Demo.ipynb` (Route A Streamlit server and Route B
  notebook kernel, mutually exclusive in one GPU runtime).
- Required project documentation: `docs/PROJECT_ARCHITECTURE.md`,
  `docs/DEVELOPER_ONBOARDING_GUIDE.md`, `docs/FILE_REFERENCE.md`,
  `docs/INSTALLATION_AND_REPRODUCIBILITY.md`, and
  `docs/RELEASE_AND_VERSIONING.md`, plus live-demo guides and known-limitations
  documents registered in `docs/00_DOCUMENTATION_INDEX.md` and repository checks.
- Focused deterministic live/Playground tests in
  `tests/test_live_playground.py` and `tests/test_live_qwen_integration.py`.
  Local validation at the release candidate: **294 passing tests**, 8/8
  repository checks, 11/11 integrated validation checks, 608/608 fresh frozen
  inference records with 0 mismatches, and 119 frozen Phase 1–4 files unchanged.

### Changed

- Version metadata aligned to release candidate: Python package version
  `4.0.0rc1` in `pyproject.toml`, display/config version `4.0.0-rc.1` in
  `configs/project.yaml`, and validation/test expectations updated accordingly.
- `scripts/run_notebooks.py` executes offline notebooks 01/02 by default;
  `--include-live` opts into GPU notebooks 03/04 in a provisioned GPU runtime.
- Refreshed `docs/EXCLUDED_ARTIFACTS_INVENTORY.csv` to 237 deterministic local
  files (171,739,802 bytes: data 74, models 13, results 150), including
  `results/v3/` and `results/live_demo/` evidence while excluding Python caches
  and the host-specific `schema_drift_summary.json`; docs now match the inventory.
- Updated README, documentation index, installation/system/presentation/FAQ
  guides, presentation runbook, reproducibility guides, `VERSION_HISTORY.md`,
  `RESEARCH_COMPLETION_STATUS.md`, and `REPRODUCIBILITY.md` for eight
  destinations, the V4 candidate, and honest live/offline boundaries.
- Rebuilt only the non-frozen deterministic `artifacts/manifest.json` after
  intentional tracked edits.

### Fixed

- Corrupted separator glyphs in documentation (`?` replaced with proper
  punctuation/labels).
- Stale statements that all Streamlit pages are offline/no-Qwen/no-tool-execution
  now distinguish the seven offline destinations from the explicit Live
  Playground route.
- Streamlit Playground launch/load robustness: launcher uses
  `--server.enableCORS false --server.enableXsrfProtection false
  --server.enableWebsocketCompression false`, replaces only a verified stale
  project Streamlit process on the requested port, notebook bundle cell
  auto-detects and re-extracts a stale tree against the newest bundle manifest,
  and the Playground load action uses a visible `st.status` with visible failure
  and a single cached runtime.
- Archive/inventory consistency: archived `results/live_demo/live_demo_bundle.zip`
  and preserved `presentation_bundle.zip` remain untouched and explicitly
  inventoried as local-only evidence.

### Preserved

- Frozen policy unchanged: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05`, `alpha = 0.05`,
  `lambda = 0.17501723653727247`; execute iff calibrated `p_fail <= lambda`.
- All 119 frozen Phase 1–4 files unchanged; no retraining, calibrator refit,
  threshold/split/label/feature change, or rewrite of original metrics,
  predictions, historical V1/V2/V3 release artifacts, or `results/live_demo/`
  evidence.
- `data/`, `models/`, `results/`, `*.zip`, and local IDE metadata
  (`notebooks/SLM-ToolGate.code-workspace`) remain excluded from Git.

### Explicit limitations

- Local CPU checks and deterministic fake-tensor tests do not prove live Qwen
  inference. The archived T4 evidence under `results/live_demo/` is for notebook
  Route B (`live-demo-A-797c3fe80d`) only; browser Colab iframe rendering and
  live GPU Playground execution were not independently verified in this
  workspace. This is why the tag candidate is `v4.0.0-rc.1`.
- Worker process isolation is not a full OS/container sandbox; CRC does not
  control the conditional failure rate among executed calls and provides no
  per-call safety guarantee.
- Docker image build remains unverified because no Docker daemon is reachable;
  only Docker asset syntax is validated.
- Upstream BFCL/Gorilla licensing, human label adjudication, and the external
  `docs/references/EDA_Original_Report.pdf` terms remain unresolved.
- Historical `v3.0.0` and new `v4.0.0-rc.1` tags are not created until the owner
  approves the release proposal; existing `v1.0.0`/`v2.0.0` tags are untouched.

## [3.0.0] – 2026-12-30 – Operational V3 Upgrade (Frozen Research Preserved)

### Added

- Stage 3 repeated-split analysis over 1,000 group-disjoint splits using frozen
  Platt probabilities and frozen group CRC: `src/slm_toolgate/research/repeated_splits.py`,
  `src/run_repeated_split_analysis.py`, isolated `results/v3/stage3_repeated_splits/`,
  and `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`.
- Feasibility-checked Stage 4/5 runners (`src/run_qwen_schema_drift.py`,
  `src/run_llama_cross_model.py`, `src/slm_toolgate/research/feasibility.py`):
  Stage 4 records `BLOCKED` (no local Qwen weights, CPU-only host) and Stage 5
  records `DEFERRED — Single-model research scope selected for this release.`;
  both with zero fabricated predictions.
- Exact 18-feature extractor (`src/slm_toolgate/features/`); all 18 statuses
  `COMPLETE`. Full-row verification (`scripts/verify_v3_features.py --cosine-limit 0`)
  against the frozen raw master after recovering the original V5.2 notebook:
  structural counts `3,975/3,975` exact, schema alignment `3,175/3,175` exact,
  `schema_complexity`/`argument_count_ratio` `3,134/3,134` beyond `1e-12`,
  `arg_grounding_frac` `3,175/3,175` present exact with 0 missing-pattern
  mismatches, `query_tool_cosine` `3,134/3,134` within `1e-6` (MAE `8.05e-8`,
  max abs error `5.30e-7`) with 0 missing-pattern mismatches; recorded-value
  identity replay `71,550` cell checks, `0` mismatches.
- Local-only Hugging Face adapter (`src/slm_toolgate/adapters/`) with per-token
  log-probability, entropy, and margin computation and no network downloads.
- Human adjudication infrastructure (`src/slm_toolgate/adjudication/`,
  `adjudication/`, helper scripts) with blank template, register, rubric,
  validation, Cohen kappa, and Krippendorff nominal alpha.
- Controlled allowlist-only tool execution and redacted JSONL audit logs
  (`src/slm_toolgate/execution/`), disabled by default.
- Immutable frozen model registry (`artifacts/model_registry/registry.json`),
  privacy-preserving monitoring (`src/slm_toolgate/monitoring/`), and
  PSI/KS/schema-signature drift detection (`src/slm_toolgate/drift/`).
- Runtime security profiles, request validation, rate limiting, and API-key
  authentication (`configs/runtime_profiles.yaml`, `src/slm_toolgate/security/`).
- Production inference service (`src/slm_toolgate/services/production_inference.py`)
  integrating extraction, frozen `RiskGate`, monitoring, and optional execution.
- V3 tabs in Research Experiments and System Diagnostics within the unchanged
  seven-page navigation.
- Docker assets (`Dockerfile`, `docker-compose.yml`, `.dockerignore`,
  `scripts/healthcheck.py`), `scripts/validate_project.py`, new pytest modules,
  and V3 completion/readiness reports.

### Final audit sprint (2026-12-30)

- **Fail-closed live feature gating:** `ProductionInferenceService` now requires
  every frozen 18-feature name to have extraction status `COMPLETE` before
  calling `RiskGate.evaluate`. Live extraction therefore returns `BLOCKED`
  (`partial_or_unverified_features_blocked`) because `arg_grounding_frac` and
  `query_tool_cosine` remain `PARTIAL`; approximate values are never silently
  scored. Precomputed frozen-vector replay remains exact (608/608).
- **Execution policy fix:** `validate_arguments` now enforces the active
  `ExecutionPolicy.max_string_length` recursively on top-level, nested, and key
  string leaves instead of a hard-coded 4096 limit; regression tests added.
- **Adapter cache fix:** `LocalHFAdapter.availability()` now requires locally
  cached model weight files (`>= 100 MiB`); tokenizer/config-only caches are
  rejected. Regression test added.
- **Verification reports:** added `reports/V3_FINAL_GAP_AUDIT.md` and six reports
  under `reports/v3/`: `FEATURE_EXTRACTION_VERIFICATION.md`,
  `END_TO_END_INTEGRATION.md`, `SLM_RUNTIME_VERIFICATION.md`,
  `TOOL_EXECUTION_SECURITY_VERIFICATION.md`, `RESEARCH_COMPLETION_AUDIT.md`,
  `PRODUCTION_ENGINEERING_VERIFICATION.md`; added
  `scripts/verify_v3_features.py` and updated repository checks/docs links.
- **Thread timeout honesty:** execution timeout is documented as `PARTIAL`
  isolation (a running Python thread cannot be forcibly killed; not an OS
  sandbox); execution remains disabled by default and allowlist-only.

### Single-model Qwen scope completion sprint (2026-12-30)

- **Exact feature recovery:** recovered original V5.2 feature-generation
  notebook definitions for `arg_grounding_frac` and `query_tool_cosine`
  (offline pinned `all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
  with 256-token mean pooling and L2 normalization); all 18 extraction statuses
  now `COMPLETE`; registry metadata updated to match.
- **Fail-closed gate preserved:** live pipeline stops before `RiskGate` scoring
  with `BLOCKED` on any non-`COMPLETE` feature status, with no probability, no
  tool execution, and no monitoring success event; traced requests with all 18
  features `COMPLETE` complete through the frozen gate.
- **Process-isolated tool execution:** allowlisted handlers now run in a fresh
  killable worker subprocess (`src/slm_toolgate/execution/worker.py`) with
  minimal child environment, temp cwd, killable timeout, `max_output_bytes`
  bound (`65536` staging / `16384` production), fail-closed rejection of
  lambda/local-closure/`__main__` handlers (`handler_not_isolatable`), and audit
  `isolation: process`. Residual boundary remains: not an OS/container
  namespace sandbox.
- **Single-model scope:** Stage 5 Llama status changed to `DEFERRED` with exact
  decision `DEFERRED — Single-model research scope selected for this release.`;
  no Llama implementation, download, or run.
- **Final reports and audit:** added `reports/FINAL_COMPLETION_AUDIT.md` and all
  twelve required `reports/v3/*` verification reports, reconciled older report
  paths, updated README/status/matrix/guides, required-path checks, and the
  artifact manifest.

### Preserved

- Frozen policy unchanged: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05`, `alpha = 0.05`, `lambda = 0.17501723653727247`;
  execute iff calibrated `p_fail <= lambda`.
- All 119 frozen Phase 1–4 files unchanged; no retraining, calibrator refit,
  threshold change, split/label/result/report rewrite.
- Source-only distribution excludes `data/`, `models/`, and `results/`.

### Explicit limitations

- Live Qwen schema-drift re-inference remains `BLOCKED` (local Qwen weights
  absent; CPU-only host; 0 live predictions). Llama cross-model inference is
  `DEFERRED` for this single-model release (0 predictions).
- Human adjudication labels/agreement remain `BLOCKED` until real reviewers
  label items; infrastructure is ready and tested.
- Docker image build is unverified because the local Docker daemon is
  unavailable; Docker assets were syntax-validated.
- BFCL/Gorilla licensing and redistribution remain unresolved.

## [2.0.0] – 2026-12-30 – Engineering and ToolGuard Refinement

### Added

- Modular `src/slm_toolgate/` application architecture with dedicated
  `config/`, `data/`, `domain/`, `services/`, `analytics/`, `ui/`, and `utils/`
  packages, plus compatibility shims for legacy imports.
- Thin `app.py` router and seven final destinations: **Overview**,
  **Risk Assessment**, **Model Performance**, **Dataset Explorer**,
  **Methodology**, **Research Experiments**, and **System Diagnostics**.
- Dark research-console visual system in `ui/theme.py`, reusable layout/result/
  feature/figure components, and shared Plotly styling in
  `analytics/visualizations.py`.
- Label-safe Risk Assessment workflow: public-record redaction, hidden ground
  truth before inference, explicit **RUN RISK ASSESSMENT** action, frozen
  Phase 4 comparison, and separate **REVEAL RECORDED OUTCOME** action.
- Real System Diagnostics checks and on-demand verification of all 608 locked-test
  records.
- Browser visual QA record, ten real screenshots under `docs/screenshots/`, and
  redesign/QA audit reports.
- Backward-compatible `model.py`, `metrics.py`, `integrity.py`, and `paths.py`
  re-export shims. Flat `config.py`/`data.py` were replaced by packages.
- Architecture-boundary enforcement in repository checks: the UI never imports
  `gate`, `joblib`, or `lightgbm`; only `inference_service.py` loads `RiskGate`.
- Expanded test suite covering redesign, label hiding, explicit reveal,
  architecture boundaries, analytics, and repository integrity.

### Changed

- Upgraded root documentation (`README.md`, docs, reports) for the seven
  destinations, modular architecture, V1/V2 history, artifact setup, licensing,
  and explicit scientific limitations.
- Updated `.streamlit/config.toml`, `requirements.txt`, and `pyproject.toml` for
  the dark theme and pinned `plotly==6.5.0`.
- Rebuilt the deterministic artifact manifest for the V2 deliverable.

### Preserved

- Frozen policy unchanged: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05`; `alpha = 0.05`;
  `lambda = 0.17501723653727247`; execute iff calibrated
  `p_fail <= lambda`.
- All 119 frozen Phase 1–4 files verified unchanged; no model, calibrator,
  threshold, split, label, or evidence rewrite.
- All existing research scripts, tests, reports, figures, and frozen outputs
  remain in their original locations.

### Explicit non-changes and limitations

- **No live Qwen response generation** and **no external tool execution** were
  added. ToolGuard scores recorded locked-test feature vectors only.
- Phase 5A remains a synthetic feature-level schema-drift diagnostic, not actual
  Qwen re-inference.
- Phase 5C remains blocked with zero Llama predictions.
- The Phase 3 repeated-split audit, upstream BFCL provenance/licensing, and
  human label adjudication remain unresolved.

## [1.0.0] — 2026-12-30 — Research Foundation

### Added

- Preserved frozen Phase 1–5 research project: datasets, grouped splits,
  LightGBM/Random Forest/Logistic Regression comparisons, Platt/isotonic/raw
  calibration, group conformal risk control, locked-test evaluation, replay,
  and Phase 5 exploratory diagnostics.
- First ToolGuard Streamlit application with service layer over frozen
  `RiskGate` inference, verified presets, label-safe assessment flow, and
  system information page.
- `configs/` YAML mirrored against frozen gate constants; `DATA_CARD.md`,
  `REPRODUCIBILITY.md`, numbered documentation guides, notebooks, and reports.
- `src/slm_toolgate/` initial service layer, `src/gate/` unchanged, `.gitignore`
  excluding benchmark/model/result artifacts for licensing caution, and `.github`
  CPU-only workflow with honest skip behavior.
- Artifact manifest and validation scripts for repository, artifact, fresh
  inference, tests, notebooks, and Streamlit smoke checks.
- Initial validation evidence: 186 passing tests, 7/7 repository checks,
  253/253 manifest entries verified, and 608/608 fresh inference records with
  zero decision/probability mismatches.

### Preserved limitations

- Single frozen locked-test split is descriptive, not proof of deployment
  safety.
- CRC controls expected bounded joint/group-level loss under exchangeability,
  not the conditional failure rate among executed calls.
- Benchmark-derived data/model/result artifacts are excluded from Git pending
  verified redistribution permission.

[2.0.0]: https://github.com/rehaannazir/SLM-ToolGate/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/rehaannazir/SLM-ToolGate/releases/tag/v1.0.0
