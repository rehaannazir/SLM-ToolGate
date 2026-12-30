# V3 Security Configuration Audit

**Date:** 2026-12-30  
**Scope:** Runtime security profiles, authentication, rate limiting, payload limits, offline posture, execution defaults, secrets hygiene, architecture boundary, and container hardening flags.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Runtime profiles (`configs/runtime_profiles.yaml`)

Default profile: `local_demo`.

| Setting | `local_demo` | `staging_controlled` | `production_restricted` |
|---|---|---|---|
| `require_api_key` | false | true | true |
| `allow_tool_execution` | false | true (capability flag) | false |
| `execution.enabled` | (no execution block; false) | **false** | **false** |
| Execution allowlist | empty / n/a | `[]` empty | `[]` empty |
| `allow_model_download` | false | false | false |
| `allow_network` | false | false | false |
| `record_monitoring_events` | true | true | true |
| `log_features` | false | true | false |
| `max_question_chars` | 100,000 | 50,000 | 30,000 |
| `max_tools` | 200 | 100 | 64 |
| `max_calls` | 50 | 20 | 10 |
| `max_json_bytes` | 2,000,000 | 1,000,000 | 500,000 |
| `max_json_depth` | 30 | 24 | 20 |
| `max_string_length` | 50,000 | 20,000 | 10,000 |
| `rate_limit_per_minute` | 600 | 120 | 60 |
| Execution `max_calls` | n/a | 8 | 4 |
| Execution `timeout_seconds` | n/a | 2.0 | 1.0 |
| Execution `max_argument_bytes` | n/a | 16,384 | 8,192 |
| Execution `max_string_length` | n/a | 4,096 | 2,048 |
| Execution `max_output_bytes` | n/a | 65,536 | 16,384 |
| Execution `require_execute_decision` | n/a | true | true |
| Execution `allow_requires_approval` | n/a | false | false |

All shipped profiles disable tool execution and network/model downloads.
`staging_controlled` requires an API key and allows execution only if an
operator explicitly enables `execution.enabled` with a reviewed allowlist.

## 2. Guards and validation

- API-key auth (`src/slm_toolgate/security/guards.py`): protected profiles read
  `SLM_TOOLGATE_API_KEY` or accept a supplied key; compare with
  `hmac.compare_digest`; missing/wrong key raises `ApiKeyError` before
  extraction or scoring. No key is persisted to disk.
- Rate limit: thread-safe sliding 60-second window per guard; raises
  `RateLimitError`.
- Payload validation: tool/call types and counts, question character limit,
  serialized JSON byte limit, nesting-depth limit, recursive string-length
  limit; raises `InputLimitError`.
- Log sanitization and audit redaction: sensitive keys replaced with
  `[REDACTED]`; long strings truncated; arguments hashed.
- Execution policy: disabled by default; allowlisted pure handlers only; gate
  decision must be `EXECUTE` by default; argument validation enforced; process
  isolation with killable timeout and bounded output (`max_output_bytes`);
  non-importable handlers rejected fail-closed.

Tests: `tests/test_v3_operations.py`, `tests/test_v3_execution.py`,
`tests/test_v3_production_service.py`; full-suite evidence in
`reports/FINAL_COMPLETION_AUDIT.md`.

## 3. Secrets and repository hygiene

- No `.env` or `.streamlit/secrets.toml` file present; repository checks scan
  for secrets and pass.
- `.gitignore` excludes environment/secrets files and `/data/`, `/models/`,
  `/results/`.
- No credentials, private user data, or API keys are tracked. API key auth uses
  environment variables only.
- `data/`, `models/`, and `results/` remain excluded from Git and from Docker
  build context via `.dockerignore`.

## 4. Architecture boundary

- UI modules never import `gate`, `joblib`, or `lightgbm`.
- Only `src/slm_toolgate/services/inference_service.py` calls
  `RiskGate.from_artifacts()`; `production_inference.py` obtains the gate via
  `get_risk_gate()`.
- Checked by repository checks and tests; passes.

## 5. Container hardening flags (static)

- `Dockerfile`: `python:3.13-slim` base, non-root `toolgate` user, healthcheck,
  Streamlit command; restricted artifacts not copied.
- `docker-compose.yml`: `read_only: true`, `cap_drop: [ALL]`,
  `security_opt: no-new-privileges:true`, port bound to
  `127.0.0.1:8501:8501`, frozen artifacts mounted read-only, writable monitored
  volume and `/tmp` tmpfs, default `local_demo` profile, healthcheck.
- `.dockerignore` excludes `.env`, secrets, `data/`, `models/`, `results/`,
  reports, tests, notebooks, docs, and adjudication.

**Caveat:** static hardening flags are validated; Docker image build/run is
`PARTIAL` because the local Docker daemon is unreachable (see
`reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md`).

## 6. Residual security blockers and non-claims

| Item | Status |
|---|---|
| Local auth/rate-limit/payload/offline/execution controls | `COMPLETE` |
| Production secrets manager / external identity provider integration | `BLOCKED` / `NOT_APPLICABLE` for local scope |
| Process isolation is fresh killable subprocess, not OS/container namespaces sandbox | documented residual boundary; allowlist-only pure handlers |
| Tamper-evident remote audit/monitoring sink and rotation | `BLOCKED` / out of local scope |
| Docker runtime verification | `PARTIAL` (daemon unavailable) |
| Load/penetration/container-escape testing | `DEFERRED` |
| Benchmark licensing/redistribution clearance | `BLOCKED` |

No production security certification is claimed.
