# V3 Tool Execution and Security Verification

**Date:** 2026-12-30  
**Canonical report:** [`TOOL_EXECUTION_AND_SECURITY.md`](TOOL_EXECUTION_AND_SECURITY.md)  
**Related configuration audit:** [`SECURITY_CONFIGURATION_AUDIT.md`](SECURITY_CONFIGURATION_AUDIT.md).

This file is retained for link compatibility. Current status:

- Controlled execution is allowlist-only, gated on `EXECUTE`, disabled in every
  shipped runtime profile, and runs allowlisted pure handlers in a fresh
  killable worker subprocess (`src/slm_toolgate/execution/worker.py`).
- The previous thread-timeout limitation is resolved for handler execution:
  timeout kills the child process; child receives minimal environment without
  inherited secrets, temp cwd, JSON stdin/stdout, and bounded output
  (`max_output_bytes`; `65536` staging / `16384` production).
- Lambdas, local closures, and `__main__` handlers are rejected fail-closed
  (`handler_not_isolatable`). Audit rows record `"isolation": "process"`.
- Recursive `max_string_length` enforcement from active `ExecutionPolicy`
  remains in place; argument type/required/enum/bounds/size validation passes.
- Security guards (API key constant-time comparison, sliding-window rate limit,
  payload limits, offline posture) pass tests.
- Residual boundary: process isolation is not an OS/container namespace sandbox;
  only pure local handlers exist, and stronger sandboxing is required before
  any side-effecting/external tool is authorized. No load/penetration test was
  performed (`DEFERRED`).
