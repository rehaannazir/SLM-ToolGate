# V3 Tool Execution and Security Verification

**Date:** 2026-12-30  
**Scope:** Controlled allowlisted tool execution, process isolation, audit logging, request security guards, runtime profiles, and residual security risks.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Security control matrix

| Control | Implementation | Verification | Status |
|---|---|---|---|
| All-18-`COMPLETE` fail-closed gate | `ProductionInferenceService._evaluate_features` requires every frozen feature name to carry explicit `COMPLETE` status before `RiskGate.evaluate`. | Synthetic `query_tool_cosine=PARTIAL` returns `BLOCKED` with `partial_or_unverified_features_blocked`; no decision, probabilities, monitoring event, or execution. | `COMPLETE` |
| Frozen RiskGate integrity | Loads frozen model, Platt calibrator, CRC table with SHA-256 verification; service calls `verify_gate_frozen_inputs()`. | `integrity_ok=True` on replay; `119/119` frozen files verified; `608/608` replay exact. | `COMPLETE` |
| API-key authentication | Protected profiles (`staging_controlled`, `production_restricted`) require `SLM_TOOLGATE_API_KEY` or supplied key; comparison uses `hmac.compare_digest`; no key on disk. | `test_production_service_requires_api_key_in_protected_profile`, `test_security_guard_authentication_and_rate_limit` pass. | `COMPLETE` (local env-var model) |
| Rate limiting | Thread-safe sliding 60-second window per guard (`rate_limit_per_minute`). | Rate-limit test passes and window reset verified. | `COMPLETE` (in-process local only) |
| Request payload limits | Validates tools/calls types and counts, question length, serialized JSON bytes, nesting depth, and recursive maximum string length. | `test_request_validation_limits_and_sanitization` passes. | `COMPLETE` |
| Offline posture | All shipped profiles set `allow_network=false`, `allow_model_download=false`; HF adapter defaults to `local_files_only=True`. | Profile loading tests and adapter cache tests pass. | `COMPLETE` |
| Execution disabled by default | All shipped profiles set `execution.enabled: false`; default service execution returns `REJECTED` / `execution_disabled`. | `test_production_service_controlled_execution_is_disabled_by_default` passes. | `COMPLETE` |
| Allowlist-only tools | `SafeToolRegistry` registers only pure local handlers `echo_text`, `add_numbers`, `risk_band`; `ControlledExecutor` requires policy enabled, allowlist membership, `EXECUTE` decision by default, and approval flag for approval-required tools. | `tests/test_v3_execution.py` passes. | `COMPLETE` |
| Argument validation | Minimal JSON-schema subset: type, required keys, `additionalProperties`, enum, min/max, `maxItems`, serialized argument byte limit, recursive string-leaf limit using active `ExecutionPolicy.max_string_length` (cycle-safe). | Regression tests cover `max_string_length=16` for top-level/nested leaves and executor rejection with `maximum string length 16`. | `COMPLETE` |
| Process-isolated handler execution | `ControlledExecutor` launches a fresh killable subprocess per allowed call via `src/slm_toolgate/execution/worker.py`: JSON over stdin/stdout, minimal child environment without inherited secrets, temp cwd, timeout kills the whole child process, output bounded by `max_output_bytes`, non-importable handlers (`lambda`, local closures, `__main__`) rejected fail-closed. | `test_timeout_and_handler_error_statuses` (10 s handler killed at 2 s timeout; elapsed < 7 s), `test_process_isolation_rejects_non_importable_handlers_and_bounds_output` passes; audit records `isolation: "process"`. | `COMPLETE` |
| Audit log redaction | Append-only JSONL; arguments stored as SHA-256 hash plus redacted copy; sensitive keys (`password`, `secret`, `token`, `api_key`, `authorization`, `cookie`, `credential`, `private_key`, etc.) replaced with `[REDACTED]`; long strings truncated at 120 chars. | `test_audit_redacts_sensitive_keys_and_truncates` passes; call audit rows verify `isolation=process`. | `COMPLETE` |
| Monitoring privacy | JSONL event store writes model/policy metadata, probabilities, decision, latency, extraction status, optional features only when `log_features=true`; raw prompts, tool schemas, model responses, reviewer notes absent; blocked outcomes not recorded. | Privacy and live-blocked tests confirm `features: null` / no event for blocked requests. | `COMPLETE` |

## 2. Process isolation details and residual boundary

The former thread-based timeout limitation is resolved for the controlled
handler boundary:

- Each allowed call runs in a fresh child process started with a fixed
  bootstrap (`from slm_toolgate.execution.worker import main`); the parent sends
  one JSON object on stdin and reads bounded stdout.
- The child environment is constructed explicitly (`PYTHONPATH`,
  `PYTHONIOENCODING`, `PYTHONDONTWRITEBYTECODE`, and only necessary Windows
  system variables) and does not inherit API keys or other parent secrets.
- On timeout the parent kills the child process; the running handler cannot
  continue as a detached Python thread.
- Child output is read at most `max_output_bytes + 1`; oversize output returns
  `ERROR` with `output_exceeded_limit:<limit>`. `max_output_bytes` is configured
  at `65536` in `staging_controlled` and `16384` in `production_restricted`
  (policy default `65536`).
- Only importable top-level handlers are supported; lambdas/local closures are
  rejected fail-closed with `handler_not_isolatable`.
- Execute-only gating: policy must be enabled, tool must be in the allowlist
  and registered, gate decision must be `EXECUTE`, and approval is required for
  approval-required tools.

**Honest residual boundary:** process isolation provides a killable fresh
process with minimal environment and bounded I/O, not an OS/container security
sandbox with filesystem/network namespaces. The shipped tool registry contains
only pure local handlers with no shell, filesystem, or network access; any
future side-effecting or external tool requires stronger container/OS sandboxing
and authorization before production use.

## 3. Residual blockers and non-claims

- No production secrets manager or external identity provider integration; API
  keys are local environment variables (`NOT_APPLICABLE` for local demo;
  `BLOCKED` for production identity integration).
- Local JSONL monitoring/audit files have no tamper-evident remote sink,
  rotation, or access-control layer.
- Docker runtime hardening is statically defined (`read_only`,
  `cap_drop: ALL`, `no-new-privileges`, non-root user, loopback-only port) but
  image build/run remains `PARTIAL` because the Docker daemon is unavailable.
- No load, stress, penetration, or container-escape testing was performed
  (`DEFERRED`).
- Actual Qwen generation remains `BLOCKED` (no local weights, CPU-only host).

## 4. Evidence

- Focused execution tests: `tests/test_v3_execution.py`.
- Production service tests: `tests/test_v3_production_service.py`.
- Operations/security tests: `tests/test_v3_operations.py`.
- Full-suite, validation, and smoke evidence: `reports/FINAL_COMPLETION_AUDIT.md`
  and `reports/FINAL_V3_EXECUTION_REPORT.md`.
