# 03 · System Guide

This guide explains how ToolGuard is put together, how a prediction flows end-to-end, and how the application preserves scientific integrity.

## 1. Design goals

1. **One source of truth for inference.** ToolGuard never implements a second model, calibrator, feature validator, or threshold rule. It calls the existing `src/gate/risk_gate.py` `RiskGate`.
2. **Frozen artifacts stay frozen.** Original Phase 1–5 files remain in their existing paths. Application code reads them; nothing is moved, retrained, refit, re-split, or overwritten.
3. **Transparent evidence scopes.** Training CV, calibration-partition CRC, locked-test evaluation, Weeks 7–8 replay, and Phase 5 exploratory diagnostics remain separated in the UI and docs.
4. **Honest limitations.** No fabricated Qwen schema-drift re-inference, no simulated Llama predictions, no deployment guarantee claims.
5. **Local and offline by default.** No GitHub/remote operations, no external API calls, and no secret storage. The seven offline destinations never generate Qwen responses or execute tools. The eighth destination, **Live Playground**, is an explicit opt-in live route requiring a CUDA GPU and pinned local weights; it fails closed otherwise and only executes allowlisted pure handlers after an `EXECUTE` decision.
6. **Modular presentation.** A thin router (`app.py`) dispatches to page modules; reusable UI components, caching, state, analytics, and a service layer keep concerns separated.

## 2. Module architecture

```mermaid
flowchart TD
    APP[app.py thin router] --> NAV[ui/navigation.py sidebar shell]
    NAV --> STATE[ui/state.py label-safe state]
    NAV --> PAGES[ui/pages/* eight destinations]
    PAGES --> COMP[ui/components/* layout, features, figures, result]
    PAGES --> CACHE[ui/cache.py cached read-only services + single Playground runtime]
    PAGES --> THEME[ui/theme.py palette + CSS]
    CACHE --> SVC[services/* dataset, evaluation, integrity, system]
    CACHE --> INF[services/inference_service.py]
    CACHE --> LIVE[services/live_playground.py + stage_events.py]
    LIVE --> PROD[services/production_inference.py]
    PROD --> INF
    PROD --> EXEC[execution/* + monitoring/* + audit]
    STATE --> REPO[data/data_repository.py reveal_ground_truth]
    INF --> VEC[get_feature_vector: exact 18 features]
    INF --> GATECFG[config/settings.py]
    INF --> GATE[src/gate RiskGate.from_artifacts]
    GATE --> EVAL[RiskGate.evaluate feature_vector]
    INF --> CMP[compare frozen Phase 4 row]
    SVC --> CFG[config/settings.py + utils/paths.py]
    SVC --> FROZEN[frozen data/models/results artifacts]
    REPO --> FROZEN
```

```text
Streamlit presentation layer
  app.py                          thin router: theme, session state, sidebar, page dispatch
  src/slm_toolgate/ui/
    theme.py                      palette constants, global CSS, status tones
    navigation.py                 eight exact destinations, grouped sidebar buttons
    state.py                      page/record/inference/reveal/verification state transitions
    cache.py                      Streamlit cached config/data/metrics/figures, RiskGate resources, and the single Playground runtime
    components/
      layout.py                   escaped HTML/CSS helpers: headers, cards, tables, callouts, badges
      features.py                 grouped exact-18 feature inspector
      figures.py                  Plotly rendering helper
      result.py                   decision panel, probability gauge, decision tones
    pages/
      overview.py                 headline evidence, risk-coverage, decision flow, presets
      live_playground.py          explicit opt-in live route UI, six tabs, session history, Scenario B/C panels
      risk_assessment.py          label-safe record inspection, explicit inference, explicit reveal
      model_performance.py        frozen evaluation and selection evidence
      dataset_explorer.py         frozen cohort, categories, features, missingness, EDA
      methodology.py              pipeline, schema, calibration/CRC rule, scopes, limitations
      research_experiments.py     replay and Phase 5A/5B/5C diagnostics
      system_diagnostics.py       availability, integrity, config, schema, hashes, 608-row check

Service and support layer
  src/slm_toolgate/services/
    dataset_service.py            frozen summary loaders, verified presets
    evaluation_service.py         frozen metric/result tables and JSON access
    inference_service.py          exact 18 features -> RiskGate.evaluate(); Phase 4 comparison
    integrity_service.py          frozen gate verification + artifact manifest verification
    system_service.py             availability, dependency, environment, docs catalog, status snapshot
  src/slm_toolgate/analytics/
    metrics.py                    chart-data transforms and feature grouping helpers
    visualizations.py             shared dark Plotly figure builders
  src/slm_toolgate/config/settings.py   read-only YAML loading + consistency validation
  src/slm_toolgate/data/data_repository.py  read-only frozen data access + label redaction
  src/slm_toolgate/domain/schemas.py    InferenceOutcome, IntegrityCheck, tolerance constant
  src/slm_toolgate/utils/         paths.py + formatting.py
  src/slm_toolgate/{model,metrics,integrity,paths}.py  compatibility re-export shims

Existing frozen implementation (unchanged)
  src/gate/gate_config.py         hashes, feature names, policy constants, verification
  src/gate/risk_gate.py           validation + LightGBM + Platt + CRC decision
  src/gate/schemas.py             GateConfig / GateResult
  frozen data/, models/, results/
```

### Why a service layer?

`app.py` stays a thin router focused on theme injection, session state initialization, sidebar rendering, and page dispatch. Page modules contain presentation logic only and never import joblib, LightGBM, or `src/gate` directly. The service layer centralizes read-only access to files and wraps `RiskGate` without duplicating its prediction logic. YAML files under `configs/` describe paths, features, model/calibrator hashes, and policy constants for display/tooling, but `validate_config_consistency()` checks them against `src/gate/gate_config.py` at runtime. `scripts/repo_checks.py` enforces the UI/service architecture boundary.

### Compatibility shims

Flat modules `src/slm_toolgate/model.py`, `metrics.py`, `integrity.py`, and `paths.py` remain as thin re-export shims so existing imports continue to work. `config` and `data` are now packages (`config/settings.py`, `data/data_repository.py`) with `__init__.py` re-exports. No duplicate logic exists in the shims.

## 3. Fresh inference flow

When a user selects a locked-test record and clicks **RUN RISK ASSESSMENT**:

1. `ui/pages/risk_assessment.py` calls `services/inference_service.py` `run_fresh_inference(record_id)`.
2. The service confirms the record is in the 608-row locked test.
3. It verifies frozen artifacts with `verify_all_frozen_artifacts()` and `verify_gate_frozen_inputs()`.
4. `data/data_repository.py` `get_feature_vector()` reads the exact 18 Configuration C values from `phase2_official_ast_v1.csv`.
5. `RiskGate.from_artifacts()` loads the frozen model/calibrator/policy, and `RiskGate.evaluate(feature_vector)`:
   - validates exact feature names, rejects unexpected/missing names, rejects non-numeric/boolean/infinite/out-of-range values, enforces integral counts;
   - permits missing values only for the three approved structural features and records which were imputed by the frozen median imputer;
   - computes raw failure probability with LightGBM C;
   - applies frozen Platt calibration;
   - applies the frozen CRC decision rule: execute iff calibrated `p_fail <= lambda`.
6. The service times the actual `RiskGate.evaluate()` call and compares fresh raw probability, calibrated probability, and decision with the frozen Phase 4 row for that ID (tolerance `1e-6`; current outputs match exactly).
7. The UI records the inference bundle in session state and renders the decision panel, probabilities, λ, timing, integrity status, policy reason, and Phase 4 comparison. **Ground truth is not fetched.**
8. A separate explicit click on **REVEAL RECORDED OUTCOME** calls `ui/state.py` `reveal_current_outcome(selected_id)`, which requires an inference bundle for that same record before calling `data/data_repository.py` `reveal_ground_truth()`.

### Label-hiding design

`get_public_record()` returns only safe metadata, question/tools/parsed calls/raw response, public field inventory, and the 18 features. It excludes label/ground-truth fields (`y_loss`, ground truth JSON, label fields, AST error details). `ui/cache.py` strips `y_loss` even from UI preset metadata. `reveal_ground_truth()` is called only through the explicit post-inference state transition. Selecting a different record calls `clear_inference_state()` so both inference and revealed outcome are discarded. `risk_assessment.py` never calls `reveal_ground_truth()` directly.

## 4. Input schema and validation

Exact 18 features, in fixed order:

`prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`.

Approved structural missing features only:

- `schema_complexity`
- `argument_count_ratio`
- `query_tool_cosine`

All other missing, non-finite, out-of-bounds, boolean, string, or non-integral count values are rejected by existing `RiskGate` validation. Prohibited predictors include IDs, labels, group IDs, benchmark metadata, raw text/responses, ground truth, and leakage fields (42 forbidden names audited in Phase 1–2).

## 5. Frozen model and calibrator

- **Model:** LightGBM Configuration C pipeline (`models/lightgbm/C_lightgbm.joblib`), SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`. Selected using training grouped 5-fold CV mean AP `0.685749` vs Logistic Regression C `0.670017` and Random Forest C `0.682078`; only a marginal advantage, no superiority claim.
- **Calibrator:** Platt scaling (`models/phase3/selected_calibrator.joblib`), SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`. Fitted on training OOF predictions only. Grouped-CV pooled Brier `0.124344`, ECE `0.018652`; locked-test descriptive Brier `0.107116`, ECE `0.049859`.
- **No refit at runtime.** The joblib artifacts are loaded as-is.

## 6. Decision policy and guarantee scope

```text
Policy: group_crc_alpha_0.05
Loss unit: near_duplicate_groups
Alpha: 0.05
Lambda: 0.17501723653727247
Rule: EXECUTE iff calibrated p_fail <= lambda; otherwise ABSTAIN/escalate
Decision: empirical_joint_risk = 0.039474; group bounded loss = 0.041522; coverage = 0.575658; conditional_failure_rate = 0.068571
Bounds: calibration-partition corrected risk bound ≈ 0.049652
Deferred/unsupported claims: no deployment guarantee...
```

**What it targets:** expected bounded joint/group-level execution-failure loss under stated exchangeability assumptions for the frozen model and calibrator.

**What it does not control:**

- conditional failure rate among executed calls (`0.0686 > alpha` on the frozen locked test);
- performance under distribution shift or schema drift;
- correctness of arbitrary downstream tool execution;
- deployment safety from a single locked-test split.

## 7. Integrity architecture

Three layers:

1. **Frozen snapshot/manifests** in `src/gate/gate_config.py` verify:
   - official cohort, frozen split, model, Platt calibrator, CRC threshold table;
   - Phase 2 snapshot (71 files), Phase 3 manifest (28 artifacts), Phase 4 manifest (18 artifacts + generated hashes);
   - 119 frozen files combined unchanged.
2. **App runtime checks** in `services/integrity_service.py` call the existing verification functions, never replace them. Failed checks are shown as failures, not swallowed.
3. **Deliverable manifest** `artifacts/manifest.json` hashes frozen outputs, supporting reports/figures, PDF reference, app/config/docs/notebooks/scripts/tests. `scripts/verify_artifacts.py` verifies it.

## 8. Evidence scopes

| Scope | Source | Interpretation |
|---|---|---|
| Training grouped 5-fold CV | `results/phase2/`, `results/phase3/` OOF | Model/calibrator selection only |
| Calibration-partition CRC | `results/phase3/crc_threshold_results.csv` | Threshold selection and corrected bound |
| Locked-test evaluation | `results/phase4/` | Single-split descriptive evaluation |
| Weeks 7–8 replay/comparison | `results/gate/`, `results/comparison/` | Exact replay (0 mismatches) and consolidated tables |
| Phase 5 exploratory | `results/phase5/` | Synthetic feature-level drift, window diagnostics, blocked Llama check |
| V3 isolated research | `results/v3/` | Stage 3 repeated-split audit (`COMPLETE`, 1,000 splits), Stage 4 Qwen feasibility status (`BLOCKED`, 0 predictions), Stage 5 Llama (`DEFERRED`, 0 predictions) |
| V3 operational artifacts | `artifacts/model_registry/`, `adjudication/`, `reports/v3/` | Immutable frozen release registry, adjudication templates/status, V3 reports |

## 9. Limitations engineered into the product

- The seven offline research destinations have no free-text Qwen prompt box and
  no tool-execution button; they evaluate recorded locked-test feature vectors
  and display decisions only.
- **Live Playground** is the explicit opt-in exception: it provides a free-text
  query form and an execution toggle for allowlisted pure tools, but requires a
  compatible CUDA GPU and pinned local weights, fails closed otherwise, runs
  only after explicit **LOAD PINNED QWEN MODEL**, and executes only after the
  frozen `RiskGate` returns `EXECUTE` and ToolGuard validation passes. Shipped
  runtime profiles remain execution-disabled, and worker process isolation is
  not a full OS/container sandbox.
- Phase 5A is explicitly labeled synthetic feature-level diagnostic.
- Phase 5C is explicitly `BLOCKED` with zero predictions; V3 Stage 5 Llama is
  `DEFERRED — Single-model research scope selected for this release.` with zero
  predictions.
- V3 completes the Phase 3 repeated-split audit in an isolated path
  (`results/v3/stage3_repeated_splits/`, 1,000 splits) without modifying frozen
  Phase 3 artifacts.
- V3 adds local operational infrastructure (`features/`, `adapters/`,
  `adjudication/`, `execution/`, `registry/`, `monitoring/`, `drift/`,
  `security/`, `services/production_inference.py`). All 18 feature definitions
  are `COMPLETE`. The local validation workstation is CPU-only and lacks pinned
  Qwen weights, so the offline/v3 live path remains blocked there rather than
  fabricating predictions; the explicit Live Playground route and GPU notebooks
  are available for a properly provisioned CUDA runtime. Real human adjudication
  remains blocked by reviewer input.
- Benchmark licensing/provenance remains unresolved; `data/`, `models/`, and
  `results/` stay excluded from source distribution.

## 10. V3 operational modules and boundaries

| Module | Responsibility | Default posture |
|---|---|---|
| `features/extractor.py` | Exact 18-feature extraction with per-feature statuses | All 18 `COMPLETE` (exact V5.2 notebook provenance for `arg_grounding_frac` and `query_tool_cosine`); fail-closed gate preserved |
| `adapters/local_hf.py` | Local-only pinned Qwen generation with token statistics | CUDA FP16 only, no CPU fallback, no silent weight download; fails closed if weights/CUDA absent |
| `adapters/parsing.py` | Strict V5.2 `<tool_call>` parser, coercion, malformed diagnostics, span/token helpers | Used by both live routes; malformed arguments handled fail-closed |
| `adjudication/` | Templates, label validation, Cohen kappa, Krippendorff alpha | Infrastructure ready; no labels invented |
| `execution/executor.py` + `worker.py` + `audit.py` | Allowlist-only pure tool execution gated by `EXECUTE`, fresh worker subprocess, bounded output, redacted JSONL audit | Disabled in all shipped profiles; redacted audit with `isolation=process`; not an OS sandbox |
| `registry/model_registry.py` | Hash-verified frozen release registry | Append-only; 1 verified frozen entry |
| `monitoring/monitoring.py` | Privacy-preserving prediction event store/summaries | No raw prompts/schemas/responses stored |
| `drift/detector.py` | PSI, KS, missing-rate delta, schema-signature drift | Heuristic monitoring aids, no labels required |
| `security/guards.py` | Runtime profiles, API key, rate limit, payload limits | Local-first; network/downloads disabled |
| `services/production_inference.py` | Extraction + frozen `RiskGate` + monitoring + optional execution | Delegates to `get_risk_gate()`; blocks any non-`COMPLETE` feature and missing trace stats |
| `services/live_playground.py` + `stage_events.py` | Streamlit-independent Live Playground pipeline orchestration, stage events, evidence/audit reads | Requires loaded pinned runtime; fails closed on CPU/weights absence |
| `services/live_demo.py` | Notebook/CLI live demo orchestration and scenarios A/B/C | Scenario B manual security test and frozen replay C are explicitly labelled non-live |
| `ui/pages/live_playground.py` | Live Playground page UI and six tabs | Explicit **LOAD PINNED QWEN MODEL** action; no model load on page render |

The architecture boundary is preserved: UI modules never import `gate`,
`joblib`, or `lightgbm`; only `services/inference_service.py` calls
`RiskGate.from_artifacts()`, and `production_inference.py` (including the Live
Playground path) obtains the gate via `inference_service.get_risk_gate()`.
`ui/cache.py` owns at most one cached Playground runtime per Streamlit server
process; Route A (Streamlit server) and Route B (notebook kernel) must never own
Qwen simultaneously in one GPU runtime.

See [02 · ToolGuard User Guide](02_TOOLGUARD_USER_GUIDE.md), [04 · Data and Features](04_DATA_AND_FEATURES.md), and [reports/FINAL_PROJECT_REPORT.md](../reports/FINAL_PROJECT_REPORT.md).
