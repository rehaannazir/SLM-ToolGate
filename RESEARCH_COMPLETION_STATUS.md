# Research Completion Status (V3 Historical + V4 Release-Candidate Addendum)

**V3 baseline date:** 2026-12-30
**V4 addendum date:** 2027-01-02

> **Historic snapshot notice.** Sections 1–5 preserve the V3 research-completion
> status as recorded on 2026-12-30. Section 6 adds the V4 release-candidate
> addendum without rewriting V3 history, statuses, or evidence tables.
**Baseline:** V3 operational layer on top of frozen research baseline `fad7af7bc45f4e706cb68dbd7a31405ec09ca2bd`  
**Sprint start commit:** `575d001fbf2782ceb24ea47f5643133d26cf763e`  
**Frozen policy (unchanged):** `LightGBM Configuration C` → `Platt` →
`group_crc_alpha_0.05`, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff
calibrated `p_fail <= lambda`.

**Final evidence:** [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md),
[`reports/V3_FINAL_GAP_AUDIT.md`](reports/V3_FINAL_GAP_AUDIT.md), and the
verification reports under [`reports/v3/`](reports/v3/):
[complete feature verification](reports/v3/COMPLETE_FEATURE_VERIFICATION.md),
[Qwen runtime](reports/v3/QWEN_RUNTIME_VERIFICATION.md),
[end-to-end pipeline](reports/v3/END_TO_END_PIPELINE_VERIFICATION.md),
[tool execution and security](reports/v3/TOOL_EXECUTION_AND_SECURITY.md),
[Qwen schema-drift results](reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md),
[human adjudication](reports/v3/HUMAN_ADJUDICATION_COMPLETION.md),
[data and model provenance](reports/v3/DATA_AND_MODEL_PROVENANCE.md),
[monitoring and drift](reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md),
[model registry](reports/v3/MODEL_REGISTRY_VERIFICATION.md),
[security configuration](reports/v3/SECURITY_CONFIGURATION_AUDIT.md),
[ToolGuard UI](reports/v3/TOOLGUARD_UI_VERIFICATION.md), and
[packaging and deployment](reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md).

## Status vocabulary

Every status in this document uses the six-status vocabulary defined in
[`reports/ADVANCEMENT_BASELINE_AUDIT.md`](reports/ADVANCEMENT_BASELINE_AUDIT.md):
`COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.
Historic statuses inside frozen V1/V2 artifacts are preserved and not rewritten.

## 1. Outstanding research and engineering tasks

| Task | Status | Evidence and exact outcome |
|---|---|---|
| Stage 3 repeated-split realized-risk audit | `COMPLETE` | 1,000 group-disjoint splits of 1,216 frozen out-of-sample rows using frozen LightGBM C, frozen Platt calibrator, and fresh per-split group CRC selection (`alpha = 0.05`). Mean lambda `0.191040`, mean execution coverage `0.5896`, mean empirical joint risk `0.0468`, calibration-bound violation rate `0.0`, zero-coverage fallbacks `0`. Outputs isolated under [`results/v3/stage3_repeated_splits/`](results/v3/stage3_repeated_splits/) and reported in [`reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`](reports/REPEATED_SPLIT_ANALYSIS_REPORT.md). |
| Stage 4 live Qwen schema-drift re-inference | `BLOCKED` | Local `Qwen/Qwen2.5-3B-Instruct` cache (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`) contains tokenizer/config only (0 weight files, 0 weight bytes) and the host is CPU-only (`torch 2.9.1+cpu`). The runner [`src/run_qwen_schema_drift.py`](src/run_qwen_schema_drift.py) records `BLOCKED` with **0 predictions generated** in [`results/v3/stage4_qwen_schema_drift/status.json`](results/v3/stage4_qwen_schema_drift/status.json) and [`reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md`](reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md). Existing synthetic Phase 5A outputs are untouched and are not substituted as live inference. |
| Stage 5 Llama cross-model live inference | `DEFERRED` | Out of scope for this single-model release. `DEFERRED — Single-model research scope selected for this release.` No Llama implementation, download, or run. Runner records `DEFERRED` with **0 predictions generated** in [`results/v3/stage5_llama_cross_model/status.json`](results/v3/stage5_llama_cross_model/status.json) and [`reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`](reports/v3/STAGE5_LLAMA_CROSS_MODEL.md). Existing Phase 5C historical blocked record is untouched. |
| Exact 18-feature extraction | `COMPLETE` | All 18/18 features `COMPLETE`. The original V5.2 feature-generation notebook was recovered; exact formulas for `arg_grounding_frac` and `query_tool_cosine` are implemented and verified over the frozen raw master (`3,975` rows): `arg_grounding_frac` `3,175/3,175` present values exact with `0` missing-pattern mismatches; `query_tool_cosine` `3,134/3,134` within `1e-6` (MAE `8.05e-8`, max abs error `5.30e-7`, local CPU time `217.569 s`) with `0` missing-pattern mismatches; structural counts `3,975/3,975` exact; schema alignment `3,175/3,175` exact; `schema_complexity`/`argument_count_ratio` `3,134/3,134` within `1e-12`; recorded-value identity replay `71,550` cell checks with `0` mismatches. See [`reports/v3/COMPLETE_FEATURE_VERIFICATION.md`](reports/v3/COMPLETE_FEATURE_VERIFICATION.md). |
| Qwen/Llama model adapter layer | `COMPLETE` (code) / `BLOCKED` (live generation) | Single-model local-only Hugging Face adapter implemented with explicit `local_files_only` behavior, no silent downloads, greedy/token-statistic traces, and approximate name/args span annotation. Cache availability requires real locally cached weight files (`>= 100 MiB` via `inspect_local_model`); tokenizer/config-only caches return unavailable and refuse load. Unit-tested refusal when local weights are absent. Live Qwen generation is blocked by the Stage 4 blockers above. |
| Human label adjudication results | `BLOCKED` | No reviewer labels exist; **no labels were fabricated**. [`reports/v3/ADJUDICATION_STATUS.md`](reports/v3/ADJUDICATION_STATUS.md) reports `BLOCKED` with 0 label files, 0 label rows, 0 reviewers, 0 items. |
| Human adjudication infrastructure and UI | `COMPLETE` | Schemas, validation, 40-row blank pilot template, register, rubric, reviewer instructions, per-reviewer label storage, Cohen kappa, Krippendorff nominal alpha, CLI report script, and a local Streamlit **V3 — Adjudication review** workflow are implemented and tested. Labels remain isolated under `adjudication/labels/` and require an explicit reviewer save. |
| Controlled allowlisted tool execution | `COMPLETE` (implemented/tested; disabled by default) | `src/slm_toolgate/execution/` implements allowlist-only pure handlers (`echo_text`, `add_numbers`, `risk_band`), `EXECUTE`-gated execution, argument/type/limit validation, and redacted JSONL audit logs. Handler execution runs in a fresh killable worker subprocess (`src/slm_toolgate/execution/worker.py`) with minimal environment, temp cwd, timeout process kill, and bounded output (`max_output_bytes`; `65536` staging / `16384` production); non-importable handlers (`lambda`, local closures, `__main__`) are rejected fail-closed (`handler_not_isolatable`). All shipped runtime profiles keep execution disabled; no external tools are called. |
| Execution timeout isolation | `COMPLETE` (process isolation) | Handler execution uses a fresh killable subprocess per call; the prior thread-timeout limitation is resolved for handler execution. Residual boundary: this is not an OS/container namespace sandbox; only pure local handlers exist and execution remains disabled by default. See [`reports/v3/TOOL_EXECUTION_AND_SECURITY.md`](reports/v3/TOOL_EXECUTION_AND_SECURITY.md). |
| Immutable frozen model registry | `COMPLETE` | [`artifacts/model_registry/registry.json`](artifacts/model_registry/registry.json) contains one verified frozen release (`slm-toolgate-v2-frozen-primary`) pinning model, calibrator, CRC table, and configs by SHA-256. `extraction_status` records all 18 features `COMPLETE`; `model_adapter_status` remains `BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY`. `scripts/build_v3_registry.py --verify-only` returns `ok=true`, 1/1 verified. Append-only/idempotent registration and tamper detection are tested. |
| Monitoring and alerting | `COMPLETE` | Privacy-preserving local JSONL event store, summary statistics, and alert thresholds implemented in `src/slm_toolgate/monitoring/`; raw prompts/schemas/responses/reviewer notes are not stored by default; blocked requests produce no event. |
| Drift detection | `COMPLETE` | PSI, KS, missing-rate delta, and schema-signature drift detection implemented in `src/slm_toolgate/drift/`; explicitly heuristic monitoring aids, not distribution-free guarantees. Production sink/retention/alert routing `DEFERRED`. |
| Security profiles and request guards | `COMPLETE` | `configs/runtime_profiles.yaml` defines `local_demo` (default, no API key, execution disabled), `staging_controlled`, and `production_restricted` (API key required via `SLM_TOOLGATE_API_KEY`, execution disabled by default). API-key auth, rate limiting, payload size/depth/string limits, and log sanitization are tested. See [`reports/v3/SECURITY_CONFIGURATION_AUDIT.md`](reports/v3/SECURITY_CONFIGURATION_AUDIT.md). |
| Production inference service | `COMPLETE` (local integration; live Qwen path blocked) | `src/slm_toolgate/services/production_inference.py` composes extraction, the frozen `RiskGate` (via `get_risk_gate()`), monitoring, security, and optional execution. Fully traced live requests whose extraction supplies all 18 `COMPLETE` features now complete through the frozen gate; any non-`COMPLETE` status still fails closed (`partial_or_unverified_features_blocked`) with no score, monitoring event, or execution. Precomputed frozen-vector replay remains exact (608/608). |
| Streamlit ToolGuard V3 upgrades | `COMPLETE` | Existing seven-page navigation and labels preserved. Added **V3 — Research completion** and **V3 — Adjudication review** tabs in Research Experiments and **V3 operations** tab in System Diagnostics; Stage 5 `DEFERRED` and blocked Qwen status honestly displayed. |
| Docker packaging | `PARTIAL` | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, and `scripts/healthcheck.py` are present and syntax/structure validated. Image build is unverified because the local Docker daemon is unavailable; `scripts/validate_project.py` reports `SYNTAX_VALIDATED_BUILD_UNVERIFIED`. |
| Python packaging and local validation | `COMPLETE` | V3 package version `3.0.0` (historical; V4 candidate metadata is `4.0.0rc1` / `4.0.0-rc.1`); all V3 packages listed in `pyproject.toml`; compile, import, repository, manifest, frozen-integrity, fresh 608-row inference, wheel build/clean-install, Streamlit smoke, notebook, and full pytest results are recorded in [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md) and [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md). |
| Benchmark/data licensing and public redistribution | `BLOCKED` | Upstream BFCL/Gorilla provenance and third-party reference PDF terms remain unresolved. `data/`, `models/`, and `results/` remain excluded from Git; no public redistribution or remote/GitHub operation was performed. |

## 2. Feature extraction verification status (18 features)

All 18 features are `COMPLETE` (0 `PARTIAL`, 0 `BLOCKED`, 0 `DEFERRED`).

| Feature | Status | Basis |
|---|---|---|
| `prompt_token_len` | `COMPLETE` | Metadata field; 3,975/3,975 present; trace contract tests. |
| `gen_token_len` | `COMPLETE` | Metadata field; 3,975/3,975 present; trace contract tests. |
| `num_available_tools` | `COMPLETE` | Exact structural count; 3,975/3,975 exact. |
| `num_pred_calls` | `COMPLETE` | Exact structural count; 3,975/3,975 exact. |
| `mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests. |
| `min_token_prob` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests. |
| `mean_entropy` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests. |
| `max_entropy` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests. |
| `mean_margin` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests. |
| `name_mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,180 present / 795 absent; contract tests. |
| `args_mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,180 present / 795 absent; contract tests. |
| `name_in_schema_frac` | `COMPLETE` | Frozen schema definition; 3,175/3,175 exact. |
| `required_coverage` | `COMPLETE` | Frozen schema definition; 3,175/3,175 within `1e-12`. |
| `unknown_param_frac` | `COMPLETE` | Frozen schema definition; 3,175/3,175 within `1e-12`. |
| `arg_grounding_frac` | `COMPLETE` | Recovered exact V5.2 predicate; 3,175/3,175 present exact; 0 missing-pattern mismatches. |
| `schema_complexity` | `COMPLETE` | 3,134/3,134 within `1e-12`. |
| `argument_count_ratio` | `COMPLETE` | 3,134/3,134 within `1e-12`. |
| `query_tool_cosine` | `COMPLETE` | Recovered exact V5.2 formula; 3,134/3,134 within `1e-6`; 0 missing-pattern mismatches. |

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
- Pre-sprint clean baseline commit:
  `575d001fbf2782ceb24ea47f5643133d26cf763e`; external backup
  `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_qwen_final_pre.zip`
  (`52,783,590` bytes, SHA-256 `8a1e398d4a0f192d30bfb0413bb3c0687d578f80d33984402942e8d47f9cc1a8`).
- Fail-closed behavior preserved: any non-`COMPLETE` feature status stops the
  live pipeline before `RiskGate` scoring with `BLOCKED`, no misleading
  probability, no tool execution, and no monitoring success event.
- No live Qwen outputs, token probabilities, human labels, agreement results,
  Docker build success, or licensing permission were fabricated.
- No remote Git/GitHub operation or cloud deployment was performed.

## 5. Final classifications (kept distinct)

| Classification | Result |
|---|---|
| **ACADEMIC RESEARCH PROJECT COMPLETE** | **YES (`COMPLETE`)** for in-scope deliverables: frozen Phase 1–5 research preserved, Stage 3 repeated-split audit `COMPLETE`, exact 18-feature extractor all `COMPLETE`, operational V3 engineering and verification completed; external-resource-dependent live Qwen run (`BLOCKED`), human labels (`BLOCKED`), and out-of-scope Llama work (`DEFERRED`) are documented with zero fabricated outputs. |
| **LIVE QWEN TOOL-GATE SYSTEM VERIFIED** | **NO (`BLOCKED`)**: 0 live Qwen predictions; no local Qwen weight files; CPU-only host; Stage 4 not executed. Synthetic-trace contract tests are not live Qwen verification. |
| **PRODUCTION READY** | **NO**: local validation passes, but live Qwen runtime, human adjudication labels, Docker build/run, licensing clearance, load testing, and production operations remain open. |

## 6. V4 release-candidate addendum (2027-01-02)

**Candidate identity:** `v4.0.0-rc.1` / Python package `4.0.0rc1`. Tags
`v3.0.0` (historical, at `48d17d4`) and `v4.0.0-rc.1` are planned in the release
proposal and must not be created before owner approval.

**What V4 adds (without changing frozen research):**

- **Eight Streamlit destinations:** the seven offline research pages remain
  offline/no-Qwen/no-tool-execution; a new explicit opt-in **Live Playground**
  destination routes arbitrary text through the pinned `Qwen/Qwen2.5-3B-Instruct`
  adapter (FP16 CUDA, no CPU fallback), strict V5.2 parser, fail-closed 18-feature
  extractor, unchanged frozen `RiskGate`, allowlist/argument policy, controlled
  worker-subprocess execution only on `EXECUTE`, monitoring, and JSONL audit.
- **Live demo tooling:** notebooks 03 (GPU preflight) and 04 (live GPU demo with
  mutually exclusive Route A Streamlit / Route B notebook paths), bundle builder,
  launcher, diagnostics, and honest `--status-only` probe.
- **Documentation and reproducibility:** five required engineering/release docs
  (`PROJECT_ARCHITECTURE`, `DEVELOPER_ONBOARDING_GUIDE`, `FILE_REFERENCE`,
  `INSTALLATION_AND_REPRODUCIBILITY`, `RELEASE_AND_VERSIONING`), updated index,
  README, CHANGELOG, VERSION_HISTORY, reproducibility/reference guides, encoding
  and stale-scope repairs, offline-default notebook runner, and refreshed
  excluded inventory/deterministic manifest.

**Status boundaries kept honest:**

- **Local offline validation:** at the release candidate, 294 tests pass, 8/8
  repository checks pass, 11/11 integrated validation checks pass, 608/608 fresh
  frozen inference records match with 0 mismatches, and all 119 frozen Phase 1–4
  files remain unchanged.
- **Live Qwen demo evidence:** the archived T4 run under `results/live_demo/`
  (`live-demo-A-797c3fe80d`) is notebook/kernel Route B only and is explicitly
  labelled as such. Local CPU checks and deterministic fake-tensor tests do not
  prove live Qwen inference. Browser Colab iframe rendering and live GPU Live
  Playground execution were not independently verified in this workspace; that
  boundary, together with unresolved upstream licensing and external EDA PDF
  terms, is why the candidate is `v4.0.0-rc.1` rather than `v4.0.0`.
- **Unchanged V3 blockers/scope:** Stage 4 Qwen schema-drift re-inference remains
  `BLOCKED` locally with 0 predictions; Stage 5 Llama remains `DEFERRED` with
  0 predictions; human adjudication labels remain `BLOCKED`; Docker image build
  remains unverified; CRC still does not control conditional failure rate and
  gives no per-call safety guarantee; worker process isolation is not an OS
  sandbox.

**Cross-references:** [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md),
[`docs/LIVE_PLAYGROUND_GUIDE.md`](docs/LIVE_PLAYGROUND_GUIDE.md),
[`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md), [`CHANGELOG.md`](CHANGELOG.md),
and [`VERSION_HISTORY.md`](VERSION_HISTORY.md).
