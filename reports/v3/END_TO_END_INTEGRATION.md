# V3 End-to-End Integration Verification

**Date:** 2026-12-30  
**Scope:** Local operational integration of extraction, fail-closed validation, frozen RiskGate, monitoring, security, and controlled execution.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Verified integration chain

```text
InferenceRequest / precomputed feature vector
  -> RuntimeProfile + SecurityGuard (API key if protected, rate limit, payload limits)
  -> FeatureExtractor (exact 18-feature order)
  -> fail-closed extraction-status gate (all 18 features must be COMPLETE)
  -> frozen RiskGate (LightGBM Configuration C + frozen Platt + frozen group CRC lambda)
  -> ProductionInferenceOutcome (COMPLETE/decision or BLOCKED, no fabricated score)
  -> MonitoringStore (COMPLETE predictions only; privacy-preserving by default)
  -> ControlledExecutor (only if profile and policy explicitly enable execution)
```

Frozen policy values are read from `src/gate/gate_config.py` and never altered:
`LightGBM Configuration C`, frozen Platt calibrator, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff
calibrated `p_fail <= lambda`.

## 2. Live extraction path (`ProductionInferenceService.analyze`)

| Condition | Observed behavior | Evidence |
|---|---|---|
| Request without a generation trace | Returns `BLOCKED` with `missing_generation_trace`; token statistics remain `None` and are never invented; no monitoring event. | `tests/test_v3_production_service.py::test_production_service_live_request_without_trace_is_blocked` passed. |
| Request with a real/synthetic trace | All 18 features are computed for diagnostics and returned with per-feature statuses; because `arg_grounding_frac` and `query_tool_cosine` are `PARTIAL`, the service returns `BLOCKED` with error prefix `partial_or_unverified_features_blocked`; `decision`, raw probability, and calibrated probability are `None`; no monitoring event and no execution. | `tests/test_v3_production_service.py::test_production_service_live_trace_fails_closed_on_partial_features` passed. |
| Trace with missing token kinds (no `name`/`args` spans) | Still `BLOCKED`; partial feature status is the first fail-closed reason; no gate call. | Same test second assertion passed. |
| Protected profile authentication (`staging_controlled`) | Missing or wrong API key raises `ApiKeyError`; correct key proceeds to extraction and then fails closed on `PARTIAL` features as above. | `tests/test_v3_production_service.py::test_production_service_requires_api_key_in_protected_profile` passed. |

The fail-closed status check was added in this sprint in
`src/slm_toolgate/services/production_inference.py::_evaluate_features`. It
iterates over every frozen gate feature name and requires
`extraction_status[name] == "COMPLETE"`. Any other or missing status produces
`BLOCKED`, populates `rejected_features`, and avoids calling
`RiskGate.evaluate`, recording monitoring events, or routing to execution.

## 3. Precomputed feature-vector path (`evaluate_feature_vector`)

This path accepts an already-extracted, caller-verified 18-feature vector. It
marks the supplied vector as `COMPLETE` with an explicit warning that extractor
approximation statuses were not applied and extraction was not re-run. It is
the integration path used for frozen 608-row replay verification.

| Condition | Observed behavior | Evidence |
|---|---|---|
| Valid frozen vector (`java_10`) | `COMPLETE`, decision `EXECUTE`, policy `group_crc_alpha_0.05`, alpha `0.05`, lambda `0.17501723653727247`, integrity verified, monitoring event recorded once with `features: null` by default. | `test_production_service_precomputed_vector_matches_frozen_replay` passed. |
| Missing required feature (`mean_log_prob=None`) | `BLOCKED` with `missing_required_features`; rejected feature listed; `decision=None`; no monitoring event; execution is rejected. | `test_production_service_blocks_bad_feature_vector` passed. |
| Full locked-test replay | `608` records, `0` decision mismatches, `0` probability mismatches against frozen Phase 4 outputs. | `scripts/verify_fresh_inference.py` / `scripts/validate_project.py` (see `reports/FINAL_V3_EXECUTION_REPORT.md`). |

**Contract caveat:** the precomputed path does not re-extract or independently
verify the semantic correctness of caller-supplied feature values; it trusts
the caller as a verified complete vector while still enforcing the frozen
RiskGate schema, integral/bounds validation, approved-missing rules, and hash
integrity. Approximate extractor values are never silently fed through the live
path.

## 4. Controlled execution integration

- All shipped runtime profiles keep execution disabled
  (`execution.enabled: false`); `local_demo` and `production_restricted` also set
  `allow_tool_execution: false`. `staging_controlled` allows the capability flag
  but ships with `execution.enabled: false` and an empty allowlist.
- With the default profile, an `EXECUTE` outcome followed by
  `service.execute(...)` returns `REJECTED` with `execution_disabled`.
- An explicitly constructed `ControlledExecutor` with `enabled=True` and
  allowlist `("add_numbers",)` executes `add_numbers` only after the gate
  decision is `EXECUTE` and returns `{"sum": 3.0}` in the test.
- Evidence: `tests/test_v3_execution.py` (9 tests) and
  `tests/test_v3_production_service.py::test_production_service_controlled_execution_is_disabled_by_default`
  passed.

## 5. Test evidence observed in this sprint

Focused integration run:

```text
python -m pytest -q tests/test_v3_production_service.py tests/test_v3_execution.py tests/test_v3_research_and_features.py
32 passed
```

The full suite, validation script, Streamlit smoke test, and 608-row replay
results are recorded in `reports/FINAL_V3_EXECUTION_REPORT.md`.

## 6. Honest end-to-end conclusion

- **Local software integration:** `COMPLETE` for the precomputed replay path,
  fail-closed live-extraction path, security guards, monitoring, and controlled
  execution wiring.
- **Live SLM end-to-end execution (Qwen or Llama generating tokens -> extraction
  -> gate -> execution):** `BLOCKED`. No local model weights are available and
  `0` live model predictions were generated. The live path is additionally
  intentionally blocked by the two `PARTIAL` feature statuses until exact
  feature extraction is recovered or explicitly resolved through a reviewed
  release. No synthetic vector or recorded token trace is presented as live SLM
  inference.
