# V3 End-to-End Pipeline Verification

**Date:** 2026-12-30  
**Scope:** Local operational integration of request validation, feature extraction, complete-status fail-closed gate, frozen RiskGate, monitoring, and optional process-isolated controlled execution.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Verified integration chain

```text
InferenceRequest (or precomputed 18-feature vector)
  -> RuntimeProfile + SecurityGuard (API key if required, rate limit, payload limits)
  -> FeatureExtractor (exact 18-feature order, all 18 statuses COMPLETE)
  -> fail-closed all-18-COMPLETE status gate
  -> frozen RiskGate (LightGBM Configuration C + frozen Platt + group CRC lambda)
  -> ProductionInferenceOutcome (COMPLETE with gate decision, or BLOCKED with no score)
  -> MonitoringStore (COMPLETE predictions only; blocked requests never recorded)
  -> ControlledExecutor (only if profile/policy explicitly enable execution and decision == EXECUTE)
```

Frozen policy constants are read from `src/gate/gate_config.py` and unchanged:
`LightGBM Configuration C` -> frozen Platt calibrator -> `group_crc_alpha_0.05`,
`alpha = 0.05`, `lambda = 0.17501723653727247`, loss unit
`near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`.

## 2. Live extraction path (`ProductionInferenceService.analyze`)

| Condition | Observed behavior | Evidence |
|---|---|---|
| Request without generation trace | Returns `BLOCKED` with error `missing_generation_trace`; token statistics remain `None` and are never invented; no monitoring event; no execution. | `tests/test_v3_production_service.py::test_production_service_live_request_without_trace_is_blocked` |
| Request with complete annotated trace (all 18 features `COMPLETE`) | Reaches frozen `RiskGate`; returns `status="COMPLETE"`, non-null decision and raw/calibrated probabilities matching frozen replay logic; records exactly one monitoring event when enabled; no execution unless explicitly enabled. | `tests/test_v3_production_service.py::test_production_service_live_verified_trace_completes_and_records` |
| Any feature status non-`COMPLETE` (e.g., injected `query_tool_cosine=PARTIAL`) | Returns `BLOCKED` with error prefix `partial_or_unverified_features_blocked`; `decision`, raw probability, and calibrated probability are `None`; `rejected_features` lists the non-complete feature; no monitoring event; execution rejected. | `tests/test_v3_production_service.py::test_production_service_fails_closed_on_non_complete_status` |
| Trace missing `name`/`args` token kinds | Returns `BLOCKED` with `missing_required_features`; no gate call; no monitoring event. | `tests/test_v3_production_service.py::test_production_service_live_trace_missing_token_kinds_is_blocked` |
| Protected profile (`staging_controlled`) authentication | Missing/wrong API key raises `ApiKeyError` before extraction/scoring; correct key proceeds to extraction; live traced request then completes because all 18 features are now `COMPLETE`. | `tests/test_v3_production_service.py::test_production_service_requires_api_key_in_protected_profile` |

The fail-closed check in `src/slm_toolgate/services/production_inference.py::_evaluate_features`
iterates every frozen gate feature name and requires
`extraction_status[name] == "COMPLETE"` before calling `RiskGate.evaluate`. Any
other or missing status returns `BLOCKED` without scoring, monitoring, or
execution. This mandatory behavior is still regression-tested with a synthetic
non-`COMPLETE` status even though all 18 shipped extractor statuses are now
`COMPLETE`.

## 3. Precomputed feature-vector path (`evaluate_feature_vector`)

This path accepts an already-extracted caller-verified 18-feature vector (used
for frozen 608-row replay), marks supplied features with explicit `COMPLETE`
provenance for that path, and emits a warning that extraction was not re-run.

| Condition | Observed behavior | Evidence |
|---|---|---|
| Valid frozen vector (`java_10`) | `COMPLETE`, decision `EXECUTE`, policy `group_crc_alpha_0.05`, alpha `0.05`, lambda `0.17501723653727247`, integrity verified, one monitoring event with `features: null` by default. | `test_production_service_precomputed_vector_matches_frozen_replay` |
| Missing required feature (`mean_log_prob=None`) | `BLOCKED` with `missing_required_features`; rejected feature listed; `decision=None`; no monitoring event; execution rejected. | `test_production_service_blocks_bad_feature_vector` |
| Full locked-test replay | `608` records, `0` decision mismatches, `0` probability mismatches against frozen Phase 4 outputs (tolerance `1e-6`). | `scripts/verify_fresh_inference.py`; `scripts/validate_project.py`; `reports/FINAL_V3_EXECUTION_REPORT.md` |

**Contract caveat:** the precomputed path does not re-extract or independently
verify caller-supplied semantic values; it still enforces the frozen 18-feature
schema, approved-missing rules, validation, and frozen hash integrity.

## 4. Monitoring and controlled execution integration

- `MonitoringStore` records only `COMPLETE` outcomes; blocked requests produce no
  event. Default records omit raw prompts, schemas, responses, and reviewer
  notes; feature vectors are stored only when profile `log_features=true`
  (`staging_controlled` only).
- All shipped runtime profiles set `execution.enabled: false`;
  `local_demo` and `production_restricted` also set
  `allow_tool_execution: false`; `staging_controlled` sets
  `allow_tool_execution: true` but ships `execution.enabled: false` with an
  empty allowlist.
- With the default profile, calling `service.execute(...)` after an `EXECUTE`
  outcome returns `REJECTED` with reason `execution_disabled`.
- With an explicitly enabled `ControlledExecutor` (allowlist
  `("add_numbers",)` etc.) and decision `EXECUTE`, allowlisted pure handlers run
  in a fresh killable worker subprocess and return the expected result; any
  non-`EXECUTE` decision is rejected with `gate_decision_not_execute`.
- Evidence: `tests/test_v3_execution.py` and
  `tests/test_v3_production_service.py::test_production_service_controlled_execution_is_disabled_by_default`.

## 5. Test and validation evidence

- Full pytest suite, integrated validation, 608-row replay, repository checks,
  manifest verification, Streamlit smoke test, notebook execution, and wheel
  build/clean-install results are recorded in
  `reports/FINAL_COMPLETION_AUDIT.md` and
  `reports/FINAL_V3_EXECUTION_REPORT.md`.
- Focused V3 pipeline/execution/research tests cover the full chain above:
  `tests/test_v3_production_service.py`, `tests/test_v3_execution.py`,
  `tests/test_v3_research_and_features.py`.

## 6. Honest end-to-end conclusion

| Layer | Status |
|---|---|
| Local software integration (extraction -> fail-closed gate -> frozen RiskGate -> monitoring -> disabled-by-default controlled execution) | `COMPLETE` |
| Live traced request with all 18 `COMPLETE` features reaching the frozen gate | `COMPLETE` (tested with synthetic/annotated trace) |
| Non-`COMPLETE` fail-closed blocking, no score/monitoring/execution | `COMPLETE` |
| Frozen 608-row precomputed replay | `COMPLETE` (`0` mismatches) |
| Actual Qwen generation -> extraction -> gate -> execution | `BLOCKED` (no local weights, CPU-only host; `0` live predictions) |

No synthetic trace test is presented as live Qwen inference.
