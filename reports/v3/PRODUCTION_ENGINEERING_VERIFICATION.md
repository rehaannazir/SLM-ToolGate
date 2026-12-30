# V3 Production Engineering Verification

**Date:** 2026-12-30  
**Scope:** Registry, monitoring/drift, security profiles, process-isolated execution, Docker assets, packaging, Streamlit UI, and local validation evidence.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Model registry — `COMPLETE`

- `artifacts/model_registry/registry.json`: one immutable entry
  `slm-toolgate-v2-frozen-primary` (version `2.0.0`, `group_crc_alpha_0.05`,
  `alpha=0.05`, `lambda=0.17501723653727247`) with six SHA-256-verified frozen
  artifacts.
- `extraction_status` now records all 18 features `COMPLETE`;
  `model_adapter_status` remains `BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY`.
- `scripts/build_v3_registry.py --verify-only`: `ok=true`,
  `entries_verified=1/1`, `failures=[]`.
- Details: `reports/v3/MODEL_REGISTRY_VERIFICATION.md`.

## 2. Monitoring and drift — local implementation `COMPLETE`

- `src/slm_toolgate/monitoring/`: append-only privacy-preserving JSONL event
  store; only `COMPLETE` predictions recorded; blocked requests produce no
  event; raw prompts/schemas/responses/reviewer notes never stored by default;
  summaries and alerts (abstain rate, imputation rate, latency) tested.
- `src/slm_toolgate/drift/`: PSI (`warn>=0.10`, `fail>=0.25`), two-sample KS
  (`p<0.05` and stat `>=0.10`), missing-rate delta (`>=0.05`), schema-signature
  Jaccard/new-signature detection; heuristic, no labels required.
- Details: `reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md`.
- Production sink/retention/alert routing and live-traffic calibration:
  `DEFERRED`.

## 3. Security profiles and guards — `COMPLETE` (local)

- `configs/runtime_profiles.yaml`: `local_demo` default (no key, execution
  disabled), `staging_controlled` (API key required, execution capability flag
  true but `execution.enabled=false` with empty allowlist),
  `production_restricted` (API key required, execution disabled).
- All profiles: `allow_network=false`, `allow_model_download=false`; API-key
  constant-time comparison; sliding 60-second rate limit; payload size/depth/
  string limits; no secrets tracked.
- Details: `reports/v3/SECURITY_CONFIGURATION_AUDIT.md`.

## 4. Controlled execution — `COMPLETE` (disabled by default)

- `src/slm_toolgate/execution/`: allowlist-only pure handlers (`echo_text`,
  `add_numbers`, `risk_band`), `EXECUTE` gating by default, recursive
  `max_string_length` enforcement from active policy, argument/schema/size
  validation, redacted JSONL audit.
- Handler execution uses a fresh killable subprocess
  (`src/slm_toolgate/execution/worker.py`) with JSON stdin/stdout, minimal child
  environment, temp cwd, timeout process kill, and bounded output
  (`max_output_bytes`). Non-importable handlers (lambdas/local closures) are
  rejected fail-closed. Audit records `isolation=process`.
- Residual boundary: process isolation is not an OS/container namespace sandbox;
  execution remains disabled in all shipped profiles and limited to pure local
  handlers.
- Details: `reports/v3/TOOL_EXECUTION_AND_SECURITY.md`.

## 5. Docker packaging — `PARTIAL`

- `Dockerfile` (`python:3.13-slim`, non-root `toolgate`, healthcheck),
  `docker-compose.yml` (`read_only`, `cap_drop: [ALL]`,
  `no-new-privileges:true`, loopback port, read-only mounts),
  `.dockerignore`, and `scripts/healthcheck.py` statically validated.
- Local Docker CLI present but daemon unreachable; image build and container
  runtime unverified (`SYNTAX_VALIDATED_BUILD_UNVERIFIED`). No build success
  claimed.
- Details: `reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md`.

## 6. Packaging, UI, and QA evidence

- `pyproject.toml` version `3.0.0` including all V3 packages; wheel build and
  clean-install verification recorded in `reports/FINAL_COMPLETION_AUDIT.md`.
- Seven ToolGuard destinations preserved; V3 research completion, adjudication
  review, and operations tabs updated for all-`COMPLETE` features and deferred
  Llama scope; AppTest and Streamlit smoke checks recorded in
  `reports/v3/TOOLGUARD_UI_VERIFICATION.md`.
- Full pytest, repo checks, manifest verification, frozen integrity, 608-row
  replay, notebooks, and validation evidence: `reports/FINAL_COMPLETION_AUDIT.md`.

## 7. Overall engineering status

Local operational reference implementation is `COMPLETE` where locally
verifiable and explicitly `PARTIAL`/`BLOCKED`/`DEFERRED` elsewhere. It is **not
production-ready**: live Qwen weights/runtime, real human adjudication labels,
Docker build/run, licensing clearance, load testing, and production operations
remain open. See `reports/V3_PRODUCTION_READINESS_MATRIX.md`.
