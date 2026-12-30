# Changelog

All notable changes to SLM-ToolGate / ToolGuard are documented here.
Release tags target the validated commits recorded in
[`VERSION_HISTORY.md`](VERSION_HISTORY.md). Frozen research artifacts were never
retrained, refit, relabeled, or overwritten.

## [2.0.0] — 2026-12-30 — Engineering and ToolGuard Refinement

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
