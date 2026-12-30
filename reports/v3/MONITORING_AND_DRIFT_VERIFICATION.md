# V3 Monitoring and Drift Verification

**Date:** 2026-12-30  
**Scope:** Privacy-preserving local prediction monitoring, summaries/alerts, and PSI/KS/missing-rate/schema-signature drift detection.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Monitoring store

Implementation: `src/slm_toolgate/monitoring/monitoring.py`.

- Append-only local JSONL event store (`artifacts/monitoring/prediction_events.jsonl`
  by default); empty read does not create directories.
- Writes events only for `COMPLETE` outcomes from `ProductionInferenceService`;
  `BLOCKED` requests (missing trace, missing required features, non-complete
  extraction status, integrity failure) produce **no** monitoring event.
- Event fields: request ID, timestamp, release ID, model/policy name, decision,
  raw/calibrated probability, lambda, alpha, policy ID, latency, missing-imputed
  features, extraction status/warnings, optional features when explicitly
  enabled, request features hash, and caller metadata.
- Privacy posture: raw prompts, tool schemas, model responses, and reviewer
  notes are never stored by default. Feature vectors are stored only when the
  active profile has `log_features=true` (`staging_controlled` only;
  `local_demo` and `production_restricted` set `false`).
- Malformed JSONL lines are skipped safely on read.

`summarize_events` reports event count, decision rates, probability/latency
summaries, missing-feature imputation counts, and alerts for high abstain rate,
elevated imputation rate, and high mean latency (`status="COMPLETE"` with zero
events and no alerts).

Verification evidence: `tests/test_v3_operations.py` (event privacy fields,
blocked-request absence, malformed-line skipping, summaries, alerts) and
`tests/test_v3_production_service.py` (live traced complete outcome records one
event; blocked outcomes record none). All pass in the full suite recorded in
`reports/FINAL_COMPLETION_AUDIT.md`.

## 2. Drift detection

Implementation: `src/slm_toolgate/drift/detector.py`.

| Method | Definition |
|---|---|
| PSI | Population Stability Index with reference quantile bins and epsilon smoothing; warnings at `>= 0.10`, failures at `>= 0.25` |
| KS | Two-sample Kolmogorov-Smirnov test (SciPy with pure-Python fallback); drift when `p < 0.05` and statistic `>= 0.10` |
| Missing-rate delta | Drift when absolute missing-rate change `>= 0.05` |
| Schema signature | Stable SHA-256 of offered tool/named-call shapes; Jaccard/new-signature comparison detects schema change/reorder behavior |
| `DriftDetector` | Baseline fit and evaluation with explicit heuristic/no-label note |

Verification evidence: `tests/test_v3_operations.py` covers identical vs shifted
distributions, missingness changes, schema reorder invariance and change
detection, and baseline preconditions. Tests pass in the full suite.

## 3. Operational limits and honest scope

- Monitoring and drift are local heuristic monitoring aids; they do not provide
  distribution-free guarantees and have not been calibrated on production
  traffic.
- There is no production traffic, alert routing, retention policy, or remote
  tamper-evident sink in this local deliverable; remote aggregation/retention
  and production threshold calibration are `DEFERRED`.
- No live Qwen predictions were recorded because live Qwen inference is
  `BLOCKED` (see `reports/v3/QWEN_RUNTIME_VERIFICATION.md`); monitoring tests use
  local fixtures and deterministic frozen-vector replay outcomes only.

## 4. Status summary

| Capability | Status |
|---|---|
| Local privacy-preserving monitoring store and summaries/alerts | `COMPLETE` |
| Local PSI/KS/missing-rate/schema-signature drift implementation | `COMPLETE` |
| Production alert routing, retention, remote sink, and live-traffic calibration | `DEFERRED` |
