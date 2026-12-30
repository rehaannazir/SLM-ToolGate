# V3 Production Engineering Verification

**Date:** 2026-12-30  
**Scope:** Registry, monitoring, drift detection, runtime security profiles, Docker assets, packaging, Streamlit UI, and local validation evidence.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Model registry

- File: `artifacts/model_registry/registry.json` (`registry_version 1.0`).
- One immutable entry: `slm-toolgate-v2-frozen-primary`, version `2.0.0`,
  policy `group_crc_alpha_0.05`, `alpha=0.05`, `lambda=0.17501723653727247`.
- Six registered artifacts with SHA-256 verification: frozen LightGBM C model,
  frozen Platt calibrator, CRC threshold results, feature/model/CRC YAML configs.
- Feature schema records all 18 feature names and approved missing features;
  extraction status records 16 `COMPLETE` and 2 `PARTIAL`; adapter status is
  `BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY`.
- Measured `verify_registry()` result: `ok=True`, `entries_verified=1/1`,
  `failures=[]`.
- Tests cover append-only duplicate rejection, explicit idempotent identical
  re-registration, changed-record rejection, and hash tamper detection.
- **Status:** `COMPLETE` (local registry).

## 2. Monitoring and alerting

- `MonitoringStore` appends JSONL prediction events for `COMPLETE` outcomes
  only; blocked requests produce no event.
- Default privacy posture does not store raw prompts, tool schemas, responses,
  or reviewer notes; feature vectors are stored only when profile
  `log_features=true` (`staging_controlled` only; `local_demo` and
  `production_restricted` false).
- `summarize_events` reports counts, decision rates, probability/latency
  summaries, missing-feature imputation counts, and alerts for high abstain
  rate, elevated imputation rate, and high mean latency.
- Tests verify empty read does not create directories, malformed JSONL lines
  are skipped, privacy fields are absent/null, and alerts trigger correctly.
- **Status:** `COMPLETE` (local file store); remote aggregation/retention is
  `DEFERRED`/out of local scope.

## 3. Drift detection

- Implemented in `src/slm_toolgate/drift/`:
  - `compute_psi` with reference quantile bins and epsilon smoothing.
  - `compute_ks_drift` using two-sample KS (SciPy, with pure-Python fallback).
  - `evaluate_feature_drift` combining PSI (`warn>=0.10`, `fail>=0.25`), KS
    (`p<0.05` and stat `>=0.10`), and missing-rate delta (`>=0.05`).
  - `schema_signature` stable SHA-256 of offered tool/named-call shapes and
    `schema_signature_drift` Jaccard/new-signature status.
  - `DriftDetector` baseline fit/evaluate with explicit heuristic/no-label note.
- Tests verify identical vs shifted distributions, missingness, schema
  reorder invariance and change detection, baseline preconditions.
- **Status:** `COMPLETE` (heuristic monitoring aids; thresholds require
  operational calibration before production use).

## 4. Runtime profiles, authentication, and limits

Profiles in `configs/runtime_profiles.yaml` (default `local_demo`):

| Profile | API key | Tool execution profile flag | `execution.enabled` | `log_features` | network/model download |
|---|---:|---:|---:|---:|---:|
| `local_demo` | no | false | n/a (disabled) | false | false / false |
| `staging_controlled` | yes | true | false (empty allowlist) | true | false / false |
| `production_restricted` | yes | false | false | false | false / false |

Limits are enforced for question chars, tool/call counts, JSON bytes, nesting
depth, string length, and per-minute request rate. `SecurityGuard` uses
constant-time HMAC comparison for API keys and raises explicit `ApiKeyError`,
`RateLimitError`, and `InputLimitError`. Tests pass for all profiles and
guards.

## 5. Controlled execution and audit

Execution is disabled by default; only allowlisted pure handlers exist; gate
decision must be `EXECUTE`; schema/type/limit validation applies recursively to
all strings via active `ExecutionPolicy.max_string_length` (fixed this sprint);
audit JSONL redacts sensitive keys and truncates long strings; thread timeout
limitation is documented in `reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md`.
**Status:** `COMPLETE` (disabled-by-default implementation) / `PARTIAL` (process
isolation not provided).

## 6. Docker packaging

Static validation observed:

- `Dockerfile`: `python:3.13-slim` base, non-root `toolgate` user, healthcheck,
  streamlit CMD, excluded data/models/results not copied; installs dependencies
  and creates mount directories.
- `docker-compose.yml`: YAML valid; `read_only: true`, `cap_drop: [ALL]`,
  `no-new-privileges:true`, port bound to `127.0.0.1:8501:8501`, frozen
  data/models/results and registry/manifest mounted `:ro`, monitored volume and
  `/tmp` tmpfs, `local_demo` profile, healthcheck.
- `.dockerignore` excludes `.env`, secrets, data/models/results/reports/tests/
  notebooks/docs/adjudication.
- Local Docker daemon probe: unavailable (`failed to connect to docker API`).
- **Status:** `PARTIAL` — syntax/structure validated via
  `scripts/validate_project.py`; image build and container runtime unverified,
  no build success claimed.

## 7. Packaging, notebooks, Streamlit, and QA evidence

- Package version `3.0.0`; `pyproject.toml` includes V3 packages; wheel
  build/clean-install and notebook checks are recorded in
  `reports/FINAL_V3_EXECUTION_REPORT.md`.
- Streamlit keeps seven destinations: Overview, Risk Assessment, Model
  Performance, Dataset Explorer, Methodology, Research Experiments, System
  Diagnostics. V3 tabs: **V3 - Research completion** and **V3 - Adjudication
  review** in Research Experiments; **V3 operations** in System Diagnostics.
- UI architecture boundary check passes: UI modules do not import `gate`,
  `joblib`, or `lightgbm`; only `services/inference_service.py` loads
  `RiskGate.from_artifacts()`.
- Final validation counts (pytest, repository checks, manifest, frozen
  integrity, 608-row replay, wheel, notebooks, Streamlit smoke) are recorded
  with measured outputs in `reports/FINAL_V3_EXECUTION_REPORT.md`.

## 8. Overall engineering status

Local operational reference implementation is `COMPLETE`/`PARTIAL` as itemized
above; it is **not production-ready** because Docker runtime, live SLM
execution, human adjudication, licensing, and production operations remain
open. See `reports/V3_PRODUCTION_READINESS_MATRIX.md`.
