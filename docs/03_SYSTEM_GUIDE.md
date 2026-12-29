# 03 · System Guide

This guide explains how ToolGuard is put together, how a prediction flows end-to-end, and how the application preserves scientific integrity.

## 1. Design goals

1. **One source of truth for inference.** ToolGuard never implements a second model, calibrator, feature validator, or threshold rule. It calls the existing `src/gate/risk_gate.py` `RiskGate`.
2. **Frozen artifacts stay frozen.** Original Phase 1–5 files remain in their existing paths. New code reads them; nothing is moved, retrained, refit, re-split, or overwritten.
3. **Transparent evidence scopes.** Training CV, calibration-partition CRC, locked-test evaluation, Weeks 7–8 replay, and Phase 5 exploratory diagnostics remain separated in the UI and docs.
4. **Honest limitations.** No fabricated Qwen schema-drift re-inference, no simulated Llama predictions, no deployment guarantee claims.
5. **Local and offline.** No GitHub/remote operations, no external API calls, no secret storage, no tool execution.

## 2. Component architecture

```text
Streamlit UI (app.py)
  ├── System Overview / Live Risk / Performance / Dataset / How It Works / Experiments / System Info
  └── imports src/slm_toolgate services
        ├── config.py      read YAML + verify consistency with gate constants
        ├── data.py        read frozen cohort/split/raw/predictions; redact pre-inference labels
        ├── model.py       extract 18 features → RiskGate.evaluate(); compare frozen Phase 4 row
        ├── metrics.py     read frozen result tables/JSON/figures (no metric re-computation)
        ├── integrity.py   reuse gate frozen verification + verify artifacts/manifest.json
        └── paths.py       repository path resolution

Existing frozen implementation (unchanged)
  ├── src/gate/gate_config.py    hashes, feature names, policy constants, verification
  ├── src/gate/risk_gate.py      validation + LightGBM + Platt + CRC decision
  ├── src/gate/schemas.py        GateConfig / GateResult
  └── frozen data/models/results under data/, models/, results/
```

### Why a service layer?

`app.py` stays focused on presentation and session state. The `slm_toolgate` package centralizes read-only access to files and wraps `RiskGate` without duplicating its prediction logic. YAML files under `configs/` describe paths, features, model/calibrator hashes, and policy constants for display/tooling, but `validate_config_consistency()` checks them against `src/gate/gate_config.py` at runtime.

## 3. Fresh inference flow

When a user selects a locked-test record and clicks **Run fresh inference**:

1. `run_fresh_inference(record_id)` confirms the record is in the 608-row locked test.
2. It verifies frozen artifacts with `verify_all_frozen_artifacts()` and `verify_gate_frozen_inputs()`.
3. `data.get_feature_vector()` reads the exact 18 Configuration C values from `phase2_official_ast_v1.csv`.
4. `RiskGate.evaluate(feature_vector)`:
   - validates exact feature names, rejects unexpected/missing names, rejects non-numeric/boolean/infinite/out-of-range values, enforces integral counts;
   - permits missing values only for the three approved structural features and records which were imputed by the frozen median imputer;
   - computes raw failure probability with LightGBM C;
   - applies frozen Platt calibration;
   - applies `apply_frozen_decision(p_cal, lambda)`: execute iff `p_cal <= lambda`.
5. `model.py` times the actual `RiskGate.evaluate()` call and compares the fresh raw probability, calibrated probability, and decision with the frozen Phase 4 row for that ID (tolerance `1e-6`; current outputs match exactly).
6. The UI displays results; only then does `reveal_ground_truth()` return the recorded `y_loss` and revealed details.

### Label-hiding design

`data.get_public_record()` returns only safe metadata, question/tools/parsed calls/raw response, public field inventory, and the 18 features. It excludes label/ground-truth fields (`y_loss`, ground truth JSON, label fields, AST error details). `reveal_ground_truth()` is called only after inference completes. Switching records clears the current inference bundle.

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
2. **App runtime checks** in `slm_toolgate.integrity` call the existing verification functions, never replace them. Failed checks are shown as failures, not swallowed.
3. **Deliverable manifest** `artifacts/manifest.json` hashes frozen outputs, supporting reports/figures, PDF reference, app/config/docs/notebooks/scripts/tests. `scripts/verify_artifacts.py` verifies it.

## 8. Evidence scopes

| Scope | Source | Interpretation |
|---|---|---|
| Training grouped 5-fold CV | `results/phase2/`, `results/phase3/` OOF | Model/calibrator selection only |
| Calibration-partition CRC | `results/phase3/crc_threshold_results.csv` | Threshold selection and corrected bound |
| Locked-test evaluation | `results/phase4/` | Single-split descriptive evaluation |
| Weeks 7–8 replay/comparison | `results/gate/`, `results/comparison/` | Exact replay (0 mismatches) and consolidated tables |
| Phase 5 exploratory | `results/phase5/` | Synthetic feature-level drift, window diagnostics, blocked Llama check |

## 9. Limitations engineered into the product

- No free-text prompt box that pretends to call Qwen; only recorded locked-test records can be evaluated.
- No execute-tool button; decisions are labels/decisions from frozen policy.
- Phase 5A is explicitly labeled synthetic feature-level diagnostic.
- Phase 5C is explicitly `BLOCKED` with zero predictions.
- Phase 3 repeated-split analysis remains deferred and is not backfilled.
- Benchmark licensing/provenance and human label adjudication remain outstanding.

See [02 · ToolGuard User Guide](02_TOOLGUARD_USER_GUIDE.md), [04 · Data and Features](04_DATA_AND_FEATURES.md), and [reports/FINAL_PROJECT_REPORT.md](../reports/FINAL_PROJECT_REPORT.md).
