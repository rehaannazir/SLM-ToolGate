# Research Completion Status (V3)

**Date:** 2026-12-30  
**Baseline:** V3 implementation `86b4e96` (`release: implement SLM-ToolGate V3 operational ML system`) on top of frozen research baseline `fad7af7bc45f4e706cb68dbd7a31405ec09ca2bd`  
**Frozen policy (unchanged):** `LightGBM Configuration C` → `Platt` →
`group_crc_alpha_0.05`, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff
calibrated `p_fail <= lambda`.

**Final audit evidence:** [`reports/V3_FINAL_GAP_AUDIT.md`](reports/V3_FINAL_GAP_AUDIT.md) and the six verification reports under [`reports/v3/`](reports/v3/): [feature extraction](reports/v3/FEATURE_EXTRACTION_VERIFICATION.md), [end-to-end integration](reports/v3/END_TO_END_INTEGRATION.md), [SLM runtime](reports/v3/SLM_RUNTIME_VERIFICATION.md), [execution/security](reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md), [research completion](reports/v3/RESEARCH_COMPLETION_AUDIT.md), and [production engineering](reports/v3/PRODUCTION_ENGINEERING_VERIFICATION.md).

## Status vocabulary

Every status in this document uses the six-status vocabulary defined in
[`reports/ADVANCEMENT_BASELINE_AUDIT.md`](reports/ADVANCEMENT_BASELINE_AUDIT.md):
`COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.
Historic statuses inside frozen V1/V2 artifacts are preserved and not rewritten.

## 1. Outstanding research and engineering tasks

| Task | Status | Evidence and exact outcome |
|---|---|---|
| Stage 3 repeated-split realized-risk audit | `COMPLETE` | 1,000 group-disjoint splits of 1,216 frozen out-of-sample rows using frozen LightGBM C, frozen Platt calibrator, and fresh per-split group CRC selection (`alpha = 0.05`). Mean lambda `0.191040`, mean execution coverage `0.5896`, mean empirical joint risk `0.0468`, group-bound exceedance rate `0.4960`, calibration-bound violation rate `0.0`. Outputs isolated under [`results/v3/stage3_repeated_splits/`](results/v3/stage3_repeated_splits/) and reported in [`reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`](reports/REPEATED_SPLIT_ANALYSIS_REPORT.md). |
| Stage 4 live Qwen schema-drift re-inference | `BLOCKED` | Local `Qwen/Qwen2.5-3B-Instruct` cache contains tokenizer/config only (0 weight files, 0 weight bytes) and the host is CPU-only. The reproducible runner [`src/run_qwen_schema_drift.py`](src/run_qwen_schema_drift.py) records `BLOCKED` with **0 predictions generated** in [`results/v3/stage4_qwen_schema_drift/status.json`](results/v3/stage4_qwen_schema_drift/status.json) and [`reports/v3/STAGE4_QWEN_SCHEMA_DRIFT.md`](reports/v3/STAGE4_QWEN_SCHEMA_DRIFT.md). Existing synthetic Phase 5A outputs are untouched and are not substituted as live inference. |
| Stage 5 Llama cross-model live inference | `BLOCKED` | No local Llama weights; `vllm`, `llama_cpp`, and `bitsandbytes` are not installed; torch is CPU-only (`2.9.1+cpu`). The runner [`src/run_llama_cross_model.py`](src/run_llama_cross_model.py) records `BLOCKED` with **0 predictions generated** in [`results/v3/stage5_llama_cross_model/status.json`](results/v3/stage5_llama_cross_model/status.json) and [`reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`](reports/v3/STAGE5_LLAMA_CROSS_MODEL.md). Existing Phase 5C blocked record is untouched. |
| Exact 18-feature extraction | `PARTIAL` | 16 features `COMPLETE`; `arg_grounding_frac` and `query_tool_cosine` are documented `PARTIAL` reconstructions because the original feature-generation source is absent. Full-row verification (`scripts/verify_v3_features.py --cosine-limit 0`): structural counts exact `3,975/3,975`; schema-alignment features exact `3,175/3,175`; `schema_complexity` and `argument_count_ratio` exact `3,134/3,134`; `arg_grounding_frac` exact `2,704/3,175` (471 mismatches, MAE `0.060968`); `query_tool_cosine` exact `0/3,134` (MAE `0.117568`, max abs error `0.446000`). Live extraction is fail-closed: any non-`COMPLETE` status blocks the frozen `RiskGate` with `partial_or_unverified_features_blocked`; approximate values are never silently scored. See [`reports/v3/FEATURE_EXTRACTION_VERIFICATION.md`](reports/v3/FEATURE_EXTRACTION_VERIFICATION.md). |
| Qwen/Llama model adapter layer | `COMPLETE` (code) / `BLOCKED` (live generation) | Local-only Hugging Face adapter implemented with explicit `local_files_only` behavior, no silent downloads, greedy/token-statistic traces, and approximate name/args span annotation. Cache availability now requires real locally cached weight files (`>= 100 MiB` via `inspect_local_model`); tokenizer/config-only caches return unavailable and refuse load. Unit-tested refusal when local weights are absent. Live generation is blocked by the Stage 4/5 resource blockers above. |
| Human label adjudication results | `BLOCKED` | No reviewer labels exist; **no labels were fabricated**. [`reports/v3/ADJUDICATION_STATUS.md`](reports/v3/ADJUDICATION_STATUS.md) reports `BLOCKED` with 0 label files, 0 label rows, 0 reviewers, 0 items. |
| Human adjudication infrastructure and UI | `COMPLETE` | Schemas, validation, 40-row blank pilot template, register, rubric, reviewer instructions, per-reviewer label storage, Cohen kappa, Krippendorff nominal alpha, CLI report script, and a local Streamlit **V3 – Adjudication review** workflow are implemented and tested. Labels remain isolated under `adjudication/labels/` and require an explicit reviewer save. |
| Controlled allowlisted tool execution | `COMPLETE` (implemented/tested; disabled by default) | `src/slm_toolgate/execution/` implements allowlist-only pure handlers (`echo_text`, `add_numbers`, `risk_band`), `EXECUTE`-gated execution, argument/type/limit validation, timeout/error handling, and redacted JSONL audit logs. Argument validation now enforces the active `ExecutionPolicy.max_string_length` recursively across top-level and nested string leaves (fixed in final audit sprint). All shipped runtime profiles keep execution disabled; no external tools are called. |
| Execution timeout isolation | `PARTIAL` | Handler timeout uses a `ThreadPoolExecutor` future; a timed-out running Python thread cannot be forcibly killed, so this is not an OS/process sandbox. Execution is disabled by default and limited to allowlisted pure handlers; residual risk documented in [`reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md`](reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md). |
| Immutable frozen model registry | `COMPLETE` | [`artifacts/model_registry/registry.json`](artifacts/model_registry/registry.json) contains one verified frozen release (`slm-toolgate-v2-frozen-primary`) pinning model, calibrator, CRC table, and configs by SHA-256. Append-only/idempotent registration and tamper detection are tested. |
| Monitoring and alerting | `COMPLETE` | Privacy-preserving local JSONL event store, summary statistics, and alert thresholds implemented in `src/slm_toolgate/monitoring/`; raw prompts/schemas/responses/reviewer notes are not stored by default. |
| Drift detection | `COMPLETE` | PSI, KS, missing-rate delta, and schema-signature drift detection implemented in `src/slm_toolgate/drift/`; explicitly heuristic monitoring aids, not distribution-free guarantees. |
| Security profiles and request guards | `COMPLETE` | `configs/runtime_profiles.yaml` defines `local_demo` (default, no API key, execution disabled), `staging_controlled`, and `production_restricted` (API key required via `SLM_TOOLGATE_API_KEY`, execution disabled by default). API-key auth, rate limiting, payload size/depth/string limits, and log sanitization are tested. |
| Production inference service | `COMPLETE` (local integration; live path fail-closed) | `src/slm_toolgate/services/production_inference.py` composes extraction, the frozen `RiskGate` (via `get_risk_gate()`), monitoring, security, and optional execution. Verified on frozen precomputed replay and annotated live traces. Live extraction blocks requests lacking required token statistics and now also blocks any feature whose extraction status is not `COMPLETE` (`partial_or_unverified_features_blocked`); precomputed frozen-vector replay remains exact. |
| Streamlit ToolGuard V3 upgrades | `COMPLETE` | Existing seven-page navigation and labels preserved. Added **V3 – Research completion** and **V3 – Adjudication review** tabs in Research Experiments and **V3 operations** tab in System Diagnostics. |
| Docker packaging | `PARTIAL` | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, and `scripts/healthcheck.py` are present and syntax/structure validated. Image build is unverified because the local Docker daemon is unavailable; `scripts/validate_project.py` reports `SYNTAX_VALIDATED_BUILD_UNVERIFIED`. |
| Python packaging and local validation | `COMPLETE` (see final report) | Package version `3.0.0`; all V3 packages listed in `pyproject.toml`; compile, import, repository, manifest, frozen-integrity, fresh 608-row inference, wheel build/clean-install, Streamlit smoke, and full pytest results are recorded in [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md). |
| Benchmark/data licensing and public redistribution | `BLOCKED` | Upstream BFCL/Gorilla provenance and third-party reference PDF terms remain unresolved. `data/`, `models/`, and `results/` remain excluded from Git; no public redistribution or remote/GitHub operation was performed. |

## 2. Feature extraction verification status (18 features)

| Feature | Status | Basis |
|---|---|---|
| `prompt_token_len` | `COMPLETE` | Taken from real trace/generation metadata; never synthesized when absent. |
| `gen_token_len` | `COMPLETE` | Taken from real trace/generation metadata. |
| `num_available_tools` | `COMPLETE` | Exact structural count from offered tools. |
| `num_pred_calls` | `COMPLETE` | Exact structural count from predicted calls. |
| `mean_log_prob` | `COMPLETE` | Mean of real per-token log-probabilities from trace. |
| `min_token_prob` | `COMPLETE` | Exponential of minimum real token log-probability. |
| `mean_entropy` | `COMPLETE` | Mean real token predictive entropy from trace. |
| `max_entropy` | `COMPLETE` | Maximum real token predictive entropy from trace. |
| `mean_margin` | `COMPLETE` | Mean real top-1/top-2 logit margin from trace. |
| `name_mean_log_prob` | `COMPLETE` | Mean real token log-probability over annotated tool-name span. |
| `args_mean_log_prob` | `COMPLETE` | Mean real token log-probability over annotated arguments span. |
| `name_in_schema_frac` | `COMPLETE` | Frozen `phase5_common.compute_schema_features` definition. |
| `required_coverage` | `COMPLETE` | Frozen `phase5_common.compute_schema_features` definition. |
| `unknown_param_frac` | `COMPLETE` | Frozen `phase5_common.compute_schema_features` definition. |
| `arg_grounding_frac` | `PARTIAL` | Deterministic documented reconstruction; full-row measured `2,704/3,175` exact (`471` mismatches, MAE `0.060968`, p95 `0.5`, max `1.0`; 43 no-value rows all target `1.0`). Original generation source absent; live extraction blocked fail-closed. |
| `schema_complexity` | `COMPLETE` | Verified 3,134/3,134 exact matches against non-missing frozen raw-master values (max abs error `8.88e-16`). |
| `argument_count_ratio` | `COMPLETE` | Verified 3,134/3,134 exact matches against non-missing frozen raw-master values (max abs error `1.11e-16`). |
| `query_tool_cosine` | `PARTIAL` | Local offline MiniLM reconstruction; full-row measured `0/3,134` exact (MAE `0.117568`, p95 `0.261503`, max abs error `0.446000`); original text serialization/pooling recipe absent; missing when no call matches a tool; live extraction blocked fail-closed. |

## 3. Stage 3 repeated-split key results

| Metric across 1,000 splits | Mean | Std | P05 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Selected lambda | 0.191040 | 0.026727 | 0.155807 | 0.182906 | 0.236988 |
| Held-out execution coverage | 0.5896 | 0.0340 | 0.5362 | 0.5872 | 0.6431 |
| Empirical joint risk | 0.0468 | 0.0124 | 0.0280 | 0.0461 | 0.0691 |
| Group mean bounded loss | 0.0488 | 0.0128 | 0.0294 | 0.0478 | 0.0708 |
| Conditional failure rate | 0.0786 | 0.0169 | 0.0511 | 0.0783 | 0.1082 |

The frozen threshold as a fixed reference achieved mean evaluation coverage
`0.5764` and mean empirical joint risk `0.0426`. Group-level CRC controls an
expectation under exchangeability; individual split bounds and conditional
failure rates are descriptive and not guaranteed. No model was retrained, no
calibrator was refit, and no frozen threshold, split, or label was changed.

## 4. Preservation and honesty guarantees

- The 119 frozen Phase 1–4 files remain unchanged; the 608 locked-test
  predictions are reproduced exactly (0 decision mismatches, 0 probability
  mismatches).
- No model retraining, calibrator refit, CRC threshold change, split change,
  label change, or overwrite of frozen reports/results occurred.
- All new V3 research/operational outputs are in separate paths
  (`results/v3/`, `reports/v3/`, `artifacts/model_registry/`, `adjudication/`).
- Final audit sprint pre-edit external backup:
  `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_v3_final_pre`
  (ZIP SHA-256 `75D60C4669CACEA9CE9DD346ABACD1F4AA8AC65967AD2B16760079707B0DE22A`).
- Live approximate feature values are blocked fail-closed from the frozen
  `RiskGate`; only precomputed frozen vectors (exact 608-row replay) and fully
  `COMPLETE` extraction statuses can reach `RiskGate.evaluate`.
- No live Qwen/Llama predictions, token probabilities, human labels, agreement
  results, Docker build success, or licensing permission were fabricated.
- No remote Git/GitHub operation or cloud deployment was performed.
