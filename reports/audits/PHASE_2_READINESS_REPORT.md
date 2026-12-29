# Phase 2 Readiness Report — AST-Focused Supervised Learning Plan

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Status:** `CONDITIONAL — PLANNING ONLY; HUMAN ADJUDICATION AND LABEL-POLICY FREEZE REQUIRED BEFORE FINAL SPLIT OR MODELING`  
**Scope guardrail:** No model training, probability calibration, or conformal risk control was performed. No split assignments were generated or persisted. No master/candidate labels or original datasets were modified.

## 1. What the AI-assisted audit changes

The integrated 100-row AI-assisted review passes all 11 validation checks (`results/ai_label_audit_validation.json`):

- Original sample: 100 rows × 58 columns (85 AST, 15 RELEVANCE); all 15 human-review columns are blank.
- AI-reviewed CSV: 100 rows × 66 columns; all 58 original columns and cells are preserved exactly; 8 appended `ai_*` review columns.
- Correction register: 9 records; every ID exists in the original sample and agrees with the reviewed row fields.
- Human adjudication queue: 13 records marked `ai_requires_human_adjudication = Yes`; human decision columns are blank.
- Excel workbook contains all five required sheets: `Summary`, `Review_Decisions`, `Original_Source`, `Adjudication_Register`, `Methodology`.

Policy consequences are detailed in `LABEL_POLICY_DECISIONS.md`. The key planning rules are:

1. Keep official AST labels separate from whole-response integrity guards.
2. Keep `simple_363` unresolved until exact BFCL function-name normalization is adjudicated.
3. Do not flip relevance labels automatically; the relevance/abstention policy is not yet frozen.
4. Keep the three incomplete relevance rows unlabeled.
5. Keep RELEVANCE out of primary supervised training pending a semantic labeling policy.

## 2. Cohort definitions (planning baseline, before final label freeze)

The existing AST candidate in `data/processed/primary_ast_dataset_candidate.csv` has 2,465 rows and 2,329 `group_id_near_0.9` groups. It contains 33 guard rows (not the full 50 guard rows in the master because the syntactic-valid candidate filter excludes 17 malformed rows). Cohort counts below are actual current candidate counts and are **not** final modeling cohorts until adjudication is closed.

| Planning cohort | Rows | y=0 (valid/correct) | y=1 (loss/failure) | Near-0.9 groups | Group-size distribution |
|---|---:|---:|---:|---:|---|
| Official-AST-only, current candidate | 2,432 | 1,838 | 594 | 2,296 | 2,168×1, 120×2, 8×3 |
| Official-AST-only excluding unresolved `simple_363` | 2,431 | 1,838 | 593 | 2,296 | 2,169×1, 119×2, 8×3 |
| Integrity guards only | 33 | 0 | 33 | 33 | 33×1 |
| Official AST + guards (combined candidate) | 2,465 | 1,838 | 627 | 2,329 | 2,201×1, 120×2, 8×3 |

Additional facts:

- `simple_363` is currently in the official-AST subset with `y_loss = 1` and `is_disputed_label = True`. Excluding it until resolution gives the conservative 2,431-row cohort above. If human adjudication accepts the alias and a versioned correction sets it to `0`, the official-AST cohort would remain 2,432 rows (1,839 y=0 / 593 y=1).
- All 33 guard rows are in 33 separate singleton groups; there are **0 mixed official/guard groups** under `group_id_near_0.9`. A guard-inclusive sensitivity cohort can therefore be constructed without splitting any group.
- Actual category distribution for current official-AST-only (2,432): `live_multiple` 1,042; `simple` 400; `live_simple` 244; `multiple` 200; `parallel` 188; `parallel_multiple` 181; `java` 95; `javascript` 43; `live_parallel_multiple` 24; `live_parallel` 15.
- Actual category distribution for guards (33): `parallel_multiple` 18; `parallel` 12; `live_multiple` 1; `live_simple` 1; `live_parallel` 1.
- The combined candidate is imbalanced: 627/2,465 = 25.44% positive (`y_loss = 1`); the official-only cohort is 594/2,432 = 24.42% positive. Final training/calibration/test rates must be recomputed after label freeze.

## 3. Supervised target and cohort separation

Primary target for Phase 2: binary AST failure risk `y_loss` on the frozen official-AST-only cohort. All preprocessing, feature selection, and threshold/risk decisions must fit on training data only (or, where required, training + calibration data only); test data must remain untouched until final evaluation.

Two parallel analyses must be kept explicit and never silently mixed:

- **Primary official-AST cohort:** official BFCL AST correctness labels only. Use the conservative cohort excluding unresolved `simple_363` until adjudication closes.
- **Guard-inclusive sensitivity cohort:** official AST plus the 33/50 integrity-guard rows, with guard rows identified as a separate subgroup. Sensitivity results must report official-only, guard-only, and combined views. A guard loss must never be presented as an official AST checker failure.

If the final frozen policy chooses a different guard-inclusive target, create a new named label version/cohort and rerun both views; do not overwrite the canonical master labels.

**RELEVANCE is excluded from primary training** (and from primary calibration/test) until a semantic relevance/abstention policy is approved and applied consistently across the full relevance cohort. The existing rule labels encode call presence/absence and currently conflict with safe clarification (`live_relevance_13-13-0`, `live_relevance_4-4-0`).

## 4. Proposed experiments (no training in this task)

All experiments must use the same frozen dataset version, the same grouped train/calibration/test split, and the same evaluation protocol. Any feature transformation requiring fitted parameters must be fit on training data only. Full 23-feature results are diagnostic only.

### Experiment A — Uncertainty features

Purpose: test whether model-internal uncertainty alone carries useful AST failure-risk signal.

Proposed feature block (7 features):

`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`.

Report calibration and selective-risk behavior on train/calibration/test without using test data for tuning. Evaluate on official-AST-only primary cohort and guard-inclusive sensitivity cohort.

### Experiment B — Uncertainty + schema/argument consistency ablation

Purpose: quantify incremental signal from schema/argument consistency features beyond uncertainty.

Proposed feature set: Experiment A's 7 uncertainty features plus the schema/argument consistency block:

`name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `argument_count_ratio` (12 features total).

This is a controlled ablation against Experiment A: same model family, same split, same hyperparameter search budget. Also report an ablation removing any schema/argument feature individually if it behaves like a direct rubric proxy. Do not add parser-integrity gate indicators to the primary experiment.

### Experiment C — Existing reduced feature set (caveated)

Purpose: reproduce/compare the existing 18-feature reduced set from Phase 1:

`prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`.

Caveats that must appear with every Experiment C result:

- The reduced set omits the five parser-integrity indicators, but it still includes schema/argument-derived features and similarity/length features that may act as rubric proxies or encode benchmark-specific artifacts.
- `gen_token_len` and `num_pred_calls` have medium leakage-risk flags; schema/argument consistency features have high or medium leakage-risk flags under the Phase 1 audit. Zero direct overlap with the 31 forbidden columns does **not** establish deployability.
- The Phase 1 audit identified 24 deterministic gate rules across AST scopes and 14 high-correlation feature pairs (`|r| >= 0.7`). Experiment C must be accompanied by correlated-feature ablation, univariate/leakage diagnostics, and subgroup error analysis.
- Experiment C results must not be described as an automatically deployable feature set or as independent confirmation of generalization.

### Full 23-feature diagnostic (not an experiment candidate for deployment)

The full 23-feature set adds the five parser-integrity indicators:

`syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`.

These are deterministic gate indicators that directly encode the response-integrity failure rule and can act as target proxies. The full 23-feature model is **diagnostic only, never automatically deployable**, and must not be selected as the production feature set. If reported, it must be labelled as an upper-bound/diagnostic comparison and excluded from deployment claims.

## 5. Forbidden predictive features

The following must never be used as model inputs, feature-engineering inputs, imputation targets, or selection criteria:

- The target/label and target-derived fields: `loss`, `loss_name_only`, `label_correct`, `label_status`, `label_method`, `label_name_ok`, `label_args_ok`, `label_reason`, `ast_error_type`, `ast_errors_json`.
- Ground-truth or gold-answer content: `ground_truth_json`, and any field parsed from it.
- Raw model output/text: `raw_response`, `parsed_calls_json` (textual/structured response content is used only by the precomputed feature-extraction pipeline, never as a direct predictive feature).
- Identifiers and provenance: `id`, `sample_key`, `source_file`, `answer_source_file`, `source_line`, `model_id`, `model_revision`, `run_info`.
- Post-execution or runtime outcome fields: `status`, `error`, `infer_seconds`, `retry_count`.
- Prompt/benchmark metadata restricted to grouping/reporting only: `question_json`, `tools_json`, `benchmark_category`, `category_short`, `task_type`, `evaluation_type`. These may be used for stratification, grouping, or reporting, not as predictive inputs.
- Grouping/split metadata: `group_id`, `group_id_exact`, `group_id_near_0.9`, `group_size_exact`, `group_size_near_0.9`, `candidate_row_index`, normalized question hashes. Use only for group-aware splitting and audit traceability, never as predictors.

The Phase 1 `data/processed/primary_ast_dataset_candidate.csv` already contains 23 numeric features plus `y_loss` and grouping/category metadata. Any future modeling script must explicitly select only the approved experiment feature list and assert zero intersection with the forbidden-column registry (`FORBIDDEN_FEATURE_COLUMNS` in `src/audit_common.py`, with grouping metadata handled separately).

## 6. Grouped split strategy (defined, not executed)

Final split must **not** be performed until (a) human adjudication of the 13 queue records is complete, (b) `simple_363` is resolved or formally excluded, (c) guard-cohort policy is frozen, and (d) relevance policy is frozen and RELEVANCE is formally excluded or separately approved.

Once frozen, use:

- **Grouping key:** `group_id_near_0.9` (never split any group across train, calibration, or test).
- **Target ratios:** approximately 50% train / 25% calibration / 25% test (row shares; group shares should also be reported).
- **Determinism:** `random_state=42`; persist the generated group/fold assignment and its hash as a versioned split artifact.
- **Suggested procedure:** group-aware stratified 4-fold assignment (`StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)` using group IDs and row labels, stratified by label and with category balance checked), then combine two folds as train (~50%) and use the remaining two folds as calibration (~25%) and test (~25%), with the fold pairing chosen deterministically by `random_state=42`. Group integrity must be asserted after assignment.
- **Mandatory reported distributions after execution:** actual rows, unique groups, group-size distribution, positive rate, and category distribution for each of train, calibration, and test; verify zero groups overlap across splits; verify test is not used for model selection/calibration. All strata must be reported even if a category is missing from a split; use a documented deterministic fallback (e.g., label-stratified group assignment) if a joint category×label strata is too small.
- **Current split status:** **not executed**. No final split file exists. The actual pre-split cohort sizes/distributions are reported in Section 2 above; final per-split sizes/distributions will be reported immediately after label freeze and deterministic split execution.

## 7. Phase 2 readiness blockers and closure criteria

| Blocker | Required action | Blocking what |
|---|---|---|
| `simple_363` unresolved | Human adjudication of function-name normalization; versioned correction or exclusion decision | Final official-AST cohort and split |
| Guard policy not frozen | Human approval of guard-cohort definition and sensitivity reporting | Guard-inclusive cohort and split |
| Relevance policy unresolved | Approve semantic relevance/abstention policy; rerun relevance labels across full cohort | Any use of RELEVANCE data |
| 13 human adjudication decisions blank | Complete `HUMAN_ADJUDICATION_QUEUE.csv`; record reviewer identity/date and final decisions | Label/policy freeze |
| Parser false-positive rule not finalized | Specify tag-delimited actual-call rule; rerun relevance parser/labels | Relevance correction (`live_irrelevance_67-2-55`) and cohort freeze |
| Three relevance rows remain missing | Apply finalized incomplete-output scoring policy or keep excluded | Relevance cohort completeness |
| Feature risk caveats not closed | Select approved feature set and document leakage/rubric-proxy limitations | Experiment C and deployment claims |
| Final split not executed | Freeze labels first, then execute deterministic grouped split with `random_state=42` and report actual distributions | Training, calibration, CRC |

**Readiness conclusion:** `CONDITIONAL — READY FOR HUMAN ADJUDICATION AND LABEL-POLICY DECISION; NOT READY FOR MODEL TRAINING, PROBABILITY CALIBRATION, FINAL SPLIT, OR CRC`. The audit-integration and queue deliverables are complete; Phase 2 modeling remains blocked on human decisions and policy freeze. This AI-assisted review is not a substitute for human annotation or reviewer sign-off.
