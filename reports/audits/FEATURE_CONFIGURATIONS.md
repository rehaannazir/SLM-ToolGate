# Phase 2 Feature Configurations (v1)

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Status:** Defined for frozen Phase 2 cohorts (`phase2_v1`); no model training performed  
**Machine-readable source:** `results/phase2_feature_configurations.json`  
**Canonical code definitions:** `src/phase2_common.py`

All configurations use `y_loss` as the target and `group_id_near_0.9` as the evaluation/split grouping key. None of the metadata, target, ID, grouping, ground-truth, raw-response, or post-execution columns may enter a feature matrix. Every configuration is checked by `assert_no_forbidden_predictors()` before use.

## 1. Configuration A - uncertainty-only (7 features)

**Status:** Deployable-candidate experiment (subject to calibrated evaluation and leakage-safe preprocessing).  
**Purpose:** Establish whether model-internal uncertainty alone carries useful failure-risk signal.

1. `mean_log_prob`
2. `min_token_prob`
3. `mean_entropy`
4. `max_entropy`
5. `mean_margin`
6. `name_mean_log_prob`
7. `args_mean_log_prob`

**Scope/risks:** Uses token-level generation uncertainty summaries and call-name/argument log-probability summaries. It avoids parser-gate, schema, and length metadata. Still requires calibrated probability evaluation and fold-safe preprocessing; no raw responses, IDs, or labels may be joined in.

## 2. Configuration B - uncertainty plus schema/argument consistency (12 features)

**Status:** Deployable-candidate experiment for ablation against A.  
**Definition:** All 7 features of Configuration A plus the following 5 schema/argument-consistency features:

8. `name_in_schema_frac`
9. `required_coverage`
10. `unknown_param_frac`
11. `arg_grounding_frac`
12. `argument_count_ratio`

**Scope/risks:** The five added features summarize schema-name validity, required-argument coverage, unknown-parameter fraction, argument grounding, and argument-count consistency. They may act as **rubric proxies** because the target is AST checker failure; report the B-vs-A ablation and subgroup error analysis. Excludes token length, call counts, tool counts, schema complexity, query-tool similarity, and all five parser-integrity gate indicators.

## 3. Configuration C - existing reduced 18-feature set (caveated comparison)

**Status:** Approved for Phase 2 comparison under explicit caveats; **not automatically deployable**.  
**Definition:** Exact existing 18-feature reduced set from `PHASE_2_READINESS_REPORT.md` / Experiment C, i.e. the original 23 supplied features minus the five parser-integrity gate indicators. Order matches the frozen cohort feature block:

1. `prompt_token_len`
2. `gen_token_len`
3. `num_available_tools`
4. `num_pred_calls`
5. `mean_log_prob`
6. `min_token_prob`
7. `mean_entropy`
8. `max_entropy`
9. `mean_margin`
10. `name_mean_log_prob`
11. `args_mean_log_prob`
12. `name_in_schema_frac`
13. `required_coverage`
14. `unknown_param_frac`
15. `arg_grounding_frac`
16. `schema_complexity`
17. `argument_count_ratio`
18. `query_tool_cosine`

Nesting is exact: A (7) is a subset of B (12), and B (12) is a subset of C (18). Configuration C equals `REDUCED_FEATURE_COLUMNS` in `src/audit_common.py` and is the only feature block stored in the frozen cohort files; smaller configurations are projected by exact column selection.

**Documented risks for Configuration C:**

- **Rubric-proxy risk:** It retains schema/argument consistency features (`name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`) that overlap conceptually with what the AST checker evaluates, plus length, call-count, tool-count, and query-tool similarity features that may encode benchmark artifacts.
- **Parser-gate exclusion rationale:** The omitted features are `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, and `hit_max_tokens`. They encode response-integrity/parser gate rules and can act as target proxies; they are not in any approved config or frozen cohort file.
- **Correlation and multiplicity:** Phase 1 audit identified 24 deterministic gate rules across AST scopes and 14 correlated feature pairs (`|r| >= 0.7`); report correlated-feature ablation and subgroup error analysis alongside Experiment C results.
- **Missingness:** Three features have structural missingness in the official and sensitivity cohorts (6 rows each for `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`, on the same rows). Missing values were preserved as empty cells; any imputation must be fit inside training folds only, never on validation/test data.
- **No leakage proof from zero overlap:** Zero direct intersection with the forbidden list does not by itself establish deployability; evaluation must use the grouped split protocol and leakage/subgroup diagnostics.

## 4. Full 23-feature set - diagnostic only, never deployable

The full 23-feature set (Configuration C plus `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`) is documented **only as a diagnostic reference** (`status: diagnostic_only_never_deployable`). It is not included in the frozen cohort files and must not be presented or used as a deployable model.

## 5. Forbidden predictors and automated assertion

`assert_no_forbidden_predictors(feature_names, context=...)` rejects:

- any forbidden column name,
- duplicate predictor names,
- non-string/empty names.

It is called by the cohort builder, feature-config validation, cohort validator, split preparation, and tests. It rejects **42** forbidden columns grouped as follows (the canonical category mapping is in `results/phase2_feature_configurations.json`):

- **Target leakage (`target_leakage`):** `y_loss`, `loss`, `loss_name_only`, `label_correct`, `label_status`, `label_method`, `label_name_ok`, `label_args_ok`, `label_reason`, `ast_error_type`, `ast_errors_json`.
- **Ground-truth leakage (`ground_truth_leakage`):** `ground_truth_json`.
- **Raw-response leakage (`raw_response_leakage`):** `raw_response`, `parsed_calls_json`, `question_json`, `tools_json`.
- **Sample-ID leakage (`sample_id_leakage`):** `id`, `sample_key`, `source_file`, `answer_source_file`, `source_line`, `candidate_row_index`, `normalized_question_sha256_16`.
- **Grouping metadata (`grouping_metadata`):** `category_short`, `group_id`, `group_id_exact`, `group_id_near_0.9`, `group_size_exact`, `group_size_near_0.9`, `source_group_size_exact`, `source_group_size_near_0.9`.
- **Post-execution outcome leakage (`post_execution_outcome_leakage`):** `status`, `error`, `infer_seconds`, `retry_count`, `model_id`, `model_revision`, `run_info`.
- **Prompt/benchmark metadata (`prompt_and_benchmark_metadata`):** `benchmark_category`, `task_type`, `evaluation_type`, plus provenance flag `is_integrity_guard`.

Non-predictive metadata (`id`, `candidate_row_index`, `evaluation_type`, `label_status`, `is_integrity_guard`, `y_loss`, `category_short`, group IDs/sizes) is retained in the frozen cohort files only for traceability, auditing, guard flagging, and grouped splitting; it is never eligible as a model feature.
