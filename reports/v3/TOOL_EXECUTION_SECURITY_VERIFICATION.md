# V3 Tool Execution and Security Verification

**Date:** 2026-12-30  
**Scope:** Fail-closed inference gating, security profiles/guards, controlled tool execution, audit logging, and privacy-preserving monitoring.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Security control matrix

| Control | Implementation | Verification | Status |
|---|---|---|---|
| Approximate feature fail-closed gate | `ProductionInferenceService._evaluate_features` requires every one of the 18 feature names to have extraction status `COMPLETE` before calling frozen `RiskGate.evaluate`. | Live trace test returns `BLOCKED` with `partial_or_unverified_features_blocked`; no decision, probabilities, monitoring event, or execution. | `COMPLETE` |
| Frozen RiskGate integrity | Loads frozen model, Platt calibrator, CRC table with SHA-256 verification; service also calls `verify_gate_frozen_inputs()`. | `integrity_ok == True` on precomputed replay; 119/119 frozen files verified; 608/608 replay matches. | `COMPLETE` |
| API-key authentication | Protected profiles require `SLM_TOOLGATE_API_KEY` or supplied key; comparison uses `hmac.compare_digest`. No key stored on disk. | `test_production_service_requires_api_key_in_protected_profile`, `test_security_guard_authentication_and_rate_limit` passed. | `COMPLETE` (local env-var model) |
| Rate limit | Thread-safe sliding 60-second window per guard (`rate_limit_per_minute`). | Rate-limit test passes and window reset verified. | `COMPLETE` (in-process local only) |
| Request payload limits | Validates tools/calls types and counts, question length, serialized JSON bytes, nesting depth, and maximum string length recursively. | `test_request_validation_limits_and_sanitization` passed. | `COMPLETE` |
| Allowlist-only execution | `SafeToolRegistry` registers only pure local handlers `echo_text`, `add_numbers`, `risk_band`; `ControlledExecutor` requires enabled policy, allowlist membership, `EXECUTE` decision by default, and approval flag for approval-required tools. | `tests/test_v3_execution.py` (9 tests) passed. | `COMPLETE` |
| Argument validation | Minimal JSON-schema subset: type, required keys, additionalProperties, enum, min/max, maxItems, serialized argument byte limit, and recursive string-leaf limit. **Fixed in this sprint:** hard-coded 4096 limit replaced by active `ExecutionPolicy.max_string_length` supplied to `validate_arguments`; cycle-safe traversal covers top-level and nested strings/keys. | New regression tests cover `max_string_length=16` for top-level and nested leaves and executor rejection with `maximum string length 16`. | `COMPLETE` |
| Timeout handling | Handler runs in a `ThreadPoolExecutor`; `future.result(timeout=...)` returns `TIMEOUT` and result status `FAILED`/`PARTIAL`. | Timeout test completes under 0.4 s with status `TIMEOUT`. | `PARTIAL` |
| Audit log redaction | Append-only JSONL; arguments logged as SHA-256 hash plus redacted copy; sensitive keys (`password`, `secret`, `token`, `api_key`, `authorization`, `cookie`, `credential`, `private_key`, etc.) replaced with `[REDACTED]`; long strings truncated at 120 chars. | `test_audit_redacts_sensitive_keys_and_truncates` passed; audit file rows verified. | `COMPLETE` |
| Monitoring privacy | Event store writes model/policy metadata, probabilities, decision, latency, extraction status, and optional features; raw prompts, tool schemas, model responses, and reviewer notes are not stored. Features are logged only when profile `log_features` is true. Blocked outcomes are not recorded. | Privacy tests and live-blocked tests confirm `features: null` / no events for blocked requests. | `COMPLETE` |
| Offline posture | All shipped profiles set `allow_network=false` and `allow_model_download=false`; adapter defaults to local files only. | Profile loading test and adapter cache tests passed. | `COMPLETE` |
| Execution disabled by default | All shipped profiles have `execution.enabled: false`; default service execute returns `REJECTED` with `execution_disabled`. | `test_production_service_controlled_execution_is_disabled_by_default` passed. | `COMPLETE` |

## 2. Thread timeout limitation (explicit residual risk)

The timeout implementation uses a Python `ThreadPoolExecutor` future with
`future.result(timeout=policy.timeout_seconds)` and
`pool.shutdown(wait=False, cancel_futures=True)`. Obtaining a timeout result
stops blocking the request and marks the call `TIMEOUT`, but **Python cannot
forcibly kill a running thread**; a slow handler may continue executing in the
background after the timeout is reported. Therefore:

- This control is **not** an OS/process sandbox and must not be represented as
  secure isolation.
- Mitigations in this design: execution is disabled by default; only
  allowlisted, pure, local handlers are registered; arguments are size/type
  limited; no external side-effecting tools are provided; `ControlledExecutor`
  is not exposed by default profiles.
- Any future external or side-effecting tool handler requires process/container
  isolation or equivalent out-of-process execution before production use.

## 3. Residual security blockers and non-claims

- No production secrets manager or external identity provider integration; API
  keys are local environment variables (`NOT_APPLICABLE` for local demo,
  `BLOCKED` for production identity integration).
- Local JSONL monitoring/audit files have no tamper-evident remote sink,
  rotation, or access-control layer.
- Docker container runtime hardening is statically defined (`read_only`,
  `cap_drop: ALL`, `no-new-privileges`, non-root user, loopback-only port) but
  image build/run is `PARTIAL` (Docker daemon unavailable).
- No load/penetration testing was performed (`DEFERRED`).

## 4. Test evidence

Focused suite run in this sprint:

```text
python -m pytest -q tests/test_v3_production_service.py tests/test_v3_execution.py tests/test_v3_research_and_features.py
32 passed
```

Security-related test modules also pass in the full suite (recorded in
`reports/FINAL_V3_EXECUTION_REPORT.md`).
