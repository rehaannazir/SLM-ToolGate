# V3 ToolGuard UI Verification

**Date:** 2026-12-30  
**Scope:** Streamlit ToolGuard navigation, V3 tabs, label-safe workflow, adjudication review workflow, UI architecture boundary, and automated UI/server smoke verification.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Navigation and destinations

Seven destinations remain unchanged in order and labels:

1. Overview
2. Risk Assessment
3. Model Performance
4. Dataset Explorer
5. Methodology
6. Research Experiments
7. System Diagnostics

V3 additions stay inside existing pages:

- **Research Experiments -> V3 - Research completion:** Stage 3 repeated-split
  summary, Stage 4 Qwen schema-drift `BLOCKED` status/blockers, Stage 5 Llama
  `DEFERRED` status (single-model release scope), adjudication infrastructure
  status, live SLM prediction count (`0`, not fabricated), and 18-feature
  extraction verification table (all 18 `COMPLETE`).
- **Research Experiments -> V3 - Adjudication review:** 40-item blank pilot
  template, rubric/instructions, explicit reviewer ID, editable label columns,
  explicit **SAVE REVIEW** action; blank rows ignored; no labels synthesized;
  saved files isolated under `adjudication/labels/<reviewer_id>.csv`.
- **System Diagnostics -> V3 operations:** active runtime profile, verified
  frozen registry entry, local monitoring event count/path, controlled-execution
  posture (disabled by default), and feature-extraction statuses.

Updated honesty copy:

- Stage 5 badge renders as a warning for `DEFERRED` (as well as `BLOCKED`).
- Live SLM prediction metric explains Stage 4 blocked and Stage 5 deferred,
  none fabricated.
- System Diagnostics limitations state actual Qwen schema-drift re-inference is
  blocked locally (no weights, CPU-only) and Llama is deferred for this release;
  synthetic schema perturbation is feature-level only.
- Methodology limitations reflect deferred V3 Llama scope.

## 2. Label-safe assessment workflow

- Public record views redact ground-truth fields.
- Ground truth remains hidden until fresh inference completes and the user
  explicitly clicks **REVEAL RECORDED OUTCOME**.
- Switching records clears results and re-hides labels.
- Verified presets (`java_10`, `java_14`, `live_multiple_226-100-0`) remain
  covered by tests.

## 3. Architecture boundary

- UI modules do not import `gate`, `joblib`, or `lightgbm`.
- Only `src/slm_toolgate/services/inference_service.py` loads
  `RiskGate.from_artifacts()`; production service obtains the gate via
  `get_risk_gate()`.
- Verified by repository checks and UI/architecture tests.

## 4. Automated verification evidence

- AppTest UI coverage: `tests/test_toolguard_app.py` and
  `tests/test_toolguard_redesign.py` (part of the full pytest suite; includes
  fresh assessment, explicit reveal, V3 tabs, and adjudication review behavior).
- Headless Streamlit server smoke check (`scripts/smoke_test_streamlit.py`):
  server health endpoint `ok`, root HTTP `200` (result recorded in
  `reports/FINAL_COMPLETION_AUDIT.md`).
- Full pytest and repository checks pass after artifact-manifest rebuild; exact
  counts are recorded in `reports/FINAL_COMPLETION_AUDIT.md`.

## 5. Scope and limitations

- No new browser visual QA session or screenshot recapture was performed in
  this sprint; existing browser screenshots under `docs/screenshots/` remain
  from the V2 redesign baseline, and V3 UI changes were verified with AppTest
  and server smoke checks.
- ToolGuard remains a local, single-user Streamlit app; it is not a hosted
  multi-user service.
- Live Qwen generation and live human adjudication labels are not available in
  the UI (honestly labeled `BLOCKED`/`DEFERRED`); no fake outputs are displayed.

**UI verification status:** `COMPLETE` (automated UI and server smoke checks).
