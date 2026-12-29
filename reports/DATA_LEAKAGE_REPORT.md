# Data Leakage Audit Report

Scope: full BFCL V5.2 master (3,975 rows, 54 columns), with emphasis on the proposed primary AST candidate (2,465 rows). No model training and no split execution were performed. Companion feature-level report: `reports/feature_leakage_report.md`.

## 1. Leakage taxonomy and verdicts

| Leakage type | Present? | Evidence | Mitigation |
|---|---|---|---|
| Label / target used as feature | No | All 10 label/provenance columns are excluded from the 23 candidate features; overlap between FEATURE_COLUMNS and FORBIDDEN_FEATURE_COLUMNS = 0. `loss` is only used as `y_loss` in the candidate. | Enforce schema validation in tests and candidate builder. |
| Ground truth / raw response / tool schema text as feature | No | `ground_truth_json`, `raw_response`, `parsed_calls_json`, `question_json`, `tools_json`, `label_reason`, `ast_error_type`, `ast_errors_json` excluded from numeric feature list. | Do not add text embeddings without separate leakage review. |
| Post-hoc rubric proxies | Yes (in 23 features) | `parse_complete`, `malformed_tool_blocks`, `syntax_valid`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `argument_count_ratio`, `num_pred_calls` are derived from comparing model output to schemas/gold answers or from output completeness. | Report full vs reduced (18-feature) vs pre-generation/uncertainty-only ablations; never claim rubric-proxy performance as deployment performance. |
| One-sided deterministic gates | Yes | 24 gate rules in AST (full/candidate scopes) match only loss=1 rows; `parse_complete==0` == `malformed_tool_blocks>0` == 50 AST integrity-guard positives (33 in candidate). | Keep flags only as sensitivity/diagnostic variables; exclude from primary predictive feature set. |
| Structural missingness leaks output/name failure | Yes | `query_tool_cosine`/`schema_complexity`/`argument_count_ratio` missing iff `num_pred_calls==0` or `name_in_schema_frac==0` (841 rows; all 41 missing AST rows loss=1). | Preserve NaN; no zero-imputation-only analysis; report schema-matched subset separately. |
| Relevance label is feature function | Yes (secondary relevance task) | Presence rule accuracy 100% on abstain (1,075) and call_any (17); `num_pred_calls` AUC 0.987; `syntax_valid`/`tool_call_attempted` AUC 0.987. | Relevance must be separate; use pre-generation features only; never report parser-feature relevance AUC as predictive performance. |
| Duplicate / near-duplicate prompts across split | Yes | Master: 248 duplicate extra normalized-question rows (3,727 unique questions). AST candidate: 122 extra exact-normalized duplicates in 118 groups (240 rows, max 3); near-dup TF-IDF 0.90 merges to 2,329 groups (128 multi-row groups, 264 rows). 118/118 exact groups have differing tools_json; 99 span categories; 11 mixed loss; 21 groups span evaluation types. | Grouped split by `group_id_near_0.9` (provided); never row-level random split. Split not executed here. |
| Identifier / metadata leakage | No in features | `id`, `sample_key`, `source_*`, `category_*`, `task_type`, `evaluation_type`, `status`, `error`, `model_*`, `run_info`, `infer_seconds`, `retry_count` excluded from X. Category metadata retained only for stratification/grouping. | Validate feature matrix columns in tests and candidate builder. |
| Target encoding / leakage through labels | No in X | No target encoding is computed; labels are only present in master, not in candidate feature matrix (candidate has `y_loss` explicitly separated). | Keep candidate schema fixed; verify in tests. |
| Leakage via ID ordering / temporal split | Not applicable | No timestamps in dataset; `source_line` is metadata only and correlates with source ordering, excluded from features; split should be grouped. | Grouped split by question; record manifest. |

## 2. Prompt duplication audit

### 2.1 Duplicate counts by evaluation type (normalized user-question text)

| Scope | Rows | Unique normalized questions | Duplicate extra rows | Exact JSON duplicate extra rows | Groups >1 | Rows in groups >1 | Max group size |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 3975 | 3727 | 248 | 230 | 195 | 443 | 14 |
| AST | 2500 | 2377 | 123 | 120 | 119 | 242 | 3 |
| AST_candidate | 2465 | 2343 | 122 | 120 | 118 | 240 | 3 |
| RELEVANCE | 1135 | 1031 | 104 | 90 | 61 | 165 | 14 |
| EXECUTION | 240 | 240 | 0 | 0 | 0 | 0 | 1 |
| SQL | 100 | 100 | 0 | 0 | 0 | 0 | 1 |

### 2.2 AST candidate duplicate composition (exact normalized question groups)

- Duplicate groups: **118** (240 rows; sizes: 114 groups of 2 + 4 groups of 3).
- Groups whose members have different `tools_json`: **118 / 118** — identical user question texts recur with different tool lists (live benchmark templates), so they are distinct AST tasks with related prompt wording.
- Groups with different `ground_truth_json`: **57**; groups spanning multiple categories: **99**; groups with mixed labels: **11**.
- Exact groups split across near-duplicate components: **0** (near-dup components are a safe superset).

### 2.3 Near-duplicate analysis (TF-IDF word 1-2 grams on normalized user question, AST candidate)

| Cosine threshold | Pairs >= threshold | Groups | Groups >1 | Rows in groups >1 | Max group size |
|---|---:|---:|---:|---:|---:|
| 0.99 | 132 | 2338 | 122 | 249 | 3 |
| 0.95 | 133 | 2337 | 123 | 251 | 3 |
| 0.9 | 143 | 2329 | 128 | 264 | 3 |
| 0.85 | 147 | 2327 | 129 | 267 | 3 |

Thresholds above 0.95 are almost saturated (7 non-identical normalized pairs at 0.95; 132 pairs at 0.99), reflecting repeated benchmark templates. `0.90` is chosen for the proposed `group_id_near_0.9` because it captures near-identical templates without merging topically unrelated tasks (max group size remains 3).

### 2.4 Cross-evaluation-type prompt overlap

- 21 normalized-question groups (51 rows) occur in more than one evaluation type: `{'AST|RELEVANCE': 21}`.
- These are never merged into one training target; they confirm that evaluation types must be processed independently and that any future multi-task dataset must group by question hash across tasks.

### 2.5 How duplicate groups differ (AST candidate examples)

| Normalized group hash | Members (id, category, loss) | Tools unique | Ground truth unique |
|---|---|---:|---:|
| 00fe93668815325a | live_multiple_1003-232-2 (live_multiple, loss=0); live_multiple_1036-263-1 (live_multiple, loss=0) | 2 | 2 |
| 02bcb92e0ca4e6c6 | live_multiple_244-108-0 (live_multiple, loss=0); live_multiple_251-115-0 (live_multiple, loss=0) | 2 | 1 |
| 06d1fce25f2a3446 | multiple_149 (multiple, loss=0); simple_216 (simple, loss=0) | 2 | 2 |
| 07be5263da9bd615 | live_multiple_198-90-0 (live_multiple, loss=0); live_multiple_206-91-0 (live_multiple, loss=0) | 2 | 2 |
| 081818e73e554bfe | multiple_108 (multiple, loss=0); multiple_195 (multiple, loss=0); simple_52 (simple, loss=0) | 3 | 1 |
| 0c26183771755f61 | multiple_147 (multiple, loss=0); simple_208 (simple, loss=0) | 2 | 2 |
| 0c58734499f16311 | multiple_104 (multiple, loss=0); simple_36 (simple, loss=0) | 2 | 2 |
| 0cb713de531dc28f | multiple_122 (multiple, loss=0); simple_108 (simple, loss=0) | 2 | 2 |

Full row-level group assignments: `data/processed/question_duplicate_groups.csv`; AST candidate assignments: `data/interim/ast_candidate_group_assignments.csv`. Figures: `reports/figures/duplicate_group_sizes_ast_candidate.png`, `reports/figures/leakage_ast_gate_rules.png`.

## 3. Grouped split proposal (not executed)

- Primary AST candidate: **N = 2465** rows; **2329** near-duplicate groups; **2343** exact normalized-question groups; largest group = 3 rows.
- Proposed split ratios: **50% train / 25% validation / 25% test** by rows, assigned at whole-group level using `group_id_near_0.9` (conservative, includes exact duplicates).
- Use a deterministic random seed (`random_state=42`) with grouped splitting (`GroupShuffleSplit` or `StratifiedGroupKFold` on `group_id_near_0.9`); if stratification is applied, stratify jointly by `category_short` and `y_loss` where group counts permit, otherwise stratify by outcome only and report category distribution per split.
- Verification gates before modeling: zero `group_id_near_0.9` overlap between train/val/test; report row and positive counts per split; verify label prevalence per split; keep the split assignment manifest under version control; never use test for calibration/model selection; conformal calibration must be separate from evaluation.
- Note that 118 exact-duplicate groups all have differing tool lists; grouping is intentionally conservative (it keeps near-identical prompt templates together), and group counts still allow ~1,150/570/570 row targets.
- Alert: because the AST candidate (2,465) includes 33 integrity-guard rows (all loss=1, `parse_complete=0`), the split should record whether guard rows are included. Sensitivity runs on the clean official-label subset (2,432 rows minus disputed `simple_363` = 2,431) must share the same group key to keep comparisons valid.

## 4. Additional leakage checks

- The candidate table must contain only the feature columns plus `y_loss`, `group_id` metadata (`group_id_exact`, `group_id_near_0.9`), `category_short` metadata (if desired), and no ID/raw_text/ground_truth/label columns. Validation is implemented in `dataset_audit.py` and `tests/test_dataset_audit.py`.
- `question_duplicate_groups.csv` contains hashes and group sizes only, no raw question text.
- No duplicate rows were deleted; all membership flags are preserved.
- Duplicate ID collisions from upstream source (`live_relevance_3-3-0`) are documented in `reports/dataset_integrity_report.md`; the master ID set is unique.

## 5. Leakage issues register

| Issue | Sample ID(s) | Category | Problem | Why it matters | Recommended correction | Automated safe | Manual review | Severity |
|---|---|---|---|---|---|---|---|---|
| LEAK-REL-001 | ALL relevance rows | leakage/relevance_label_is_feature_function | Relevance label_correct is a deterministic function of num_pred_calls / presence of a decoded call: rule accuracy is 100% on 1,075 abstain rows and 100% on 17 call_any rows; num_pred_calls alone separates relevance loss  | For the secondary relevance experiment, any parser-output feature (num_pred_calls, syntax_valid, tool_call_attempted, malformed flags) reconstructs the label by construction. Reporting high AUC/risk control performance f | Treat relevance as a separate secondary analysis using only pre-generation features (prompt/schema/length) and clearly state labels are rule-derived. Never claim official semantic relevance evaluation. | False | False | critical |
| LEAK-PARSER-001 | ALL AST rows | leakage/one_sided_deterministic_label_gates | Multiple parser-integrity and schema/availability flags are one-sided deterministic gates for AST loss=1 (zero false positives within AST): AST_all:syntax_valid == 0 (n=35, loss_rate=1.00); AST_all:parse_complete == 0 (n | Gate features partition off subsets of positives with 100% precision; tree models can carve these out and inflate performance. parse_complete/malformed_tool_blocks are exactly the research-defined integrity-guard labels, | Report observations with and without these gates; exclude the 5 parser-integrity indicators in the reduced set; do not interpret gate-driven accuracy as generalizable uncertainty. | False | True | high |
| LEAK-SCHEMA-001 | 41 AST rows; 841 rows overall | leakage/structural_missingness_label_signal | query_tool_cosine/schema_complexity/argument_count_ratio are missing iff num_pred_calls==0 OR name_in_schema_frac==0 (841 rows overall: 800 zero-call + 41 with calls but no schema match). Every one of the 41 missing-cosi | Missingness is computed after parsing the model's own output and reveals name failure; zero-imputation or complete-case filtering injects label information or removes positives. | Keep NaN; include explicit missingness analysis; report metrics on schema-matched subset and with imputation sensitivity (fit inside folds). Flag missingness as output-availability leakage, not a pre-generation feature. | False | False | high |
| LEAK-RUBRIC-001 | ALL AST rows | leakage/rubric_proxy_features | Schema alignment features directly mirror AST rubric components: name_in_schema_frac==0 (6 rows) and required_coverage!=1 / unknown_param_frac>0 etc. have 100% loss=1 precision; argument_count_ratio encodes call/argument | These are post-hoc rubric proxies derived from comparing parsed calls to gold schemas. A classifier using them implicitly reads the checker's error categories. | Keep as diagnostic audit features; define separate feature sets and perform ablation. Never present models using rubric proxies as deployable pre-execution risk predictors. | False | True | high |
| LEAK-COL-002 | ALL columns | leakage/forbidden_columns_excluded | All 31 non-feature columns (ID, category/task/evaluation metadata, raw text, schemas, ground truth, raw/parsed responses, and 10 label/provenance/error columns) are explicitly classified as forbidden for the feature matr | Prevents obvious label, identifier, and raw-text leakage into ML features. | Keep features restricted to FEATURE_COLUMNS (or documented subset); retain metadata columns only for grouping/stratification/reporting. Validate candidate file schema in tests. | True | False | info |
| LEAK-DUP-001 | 118 AST-candidate groups / 240 rows | leakage/duplicate_prompts | Normalized user-question duplicates exist across the data: master has 248 duplicate extra rows (3727 unique questions for 3,975 rows); AST candidate has 122 extra duplicate rows in 118 groups (240 rows; sizes 2-3), 99 gr | A random row split would put the same prompt (often with different tool lists/ground truths) in both train and test, producing optimistically biased performance and invalid conformal coverage estimates. Differences in to | Use grouped splitting by normalized question hash and near-duplicate components (`group_id_near_0.9`); keep `group_id_exact` and `group_id_near_0.9` in the candidate metadata; report group-aware cross-validation. No spli | True | False | high |
| LEAK-DUP-002 | 21 groups / 51 rows | leakage/cross_evaluation_type_prompt_overlap | 21 normalized question groups (51 rows) occur in multiple evaluation types: {'AST|RELEVANCE': 21}. | Prompt templates overlap across AST and relevance/SQL/execution tasks; mixing evaluation types in any dataset or split would leak task content and invalidate task-specific labels. | Never combine AST and relevance rows into one target; keep evaluation types separate. If multi-task analysis is done, group by question hash across tasks. | True | False | medium |
| LEAK-TEXT-001 | ALL rows | leakage/raw_text_and_ground_truth | raw_response, parsed_calls_json, question_json, tools_json, ground_truth_json, label_reason, ast_error_type and ast_errors_json are excluded from numeric features because they contain the answer, exact call names/argumen | Any TF-IDF/string encoding of these fields would directly encode label components and tool/argument correctness, producing near-perfect but meaningless performance. | Never encode these fields as ML features. If text embeddings are studied, treat them as a separate experiment with prompt/tool text only (no raw_response/ground_truth/errors) and grouped splits. | True | False | critical |
| LEAK-SPLIT-001 | ALL AST candidate rows | leakage/split_proposal | Grouped split proposal only (not executed): N=2465 AST candidate rows fall into 2329 near-duplicate groups (TF-IDF word 1-2 gram cosine threshold 0.90) / 2343 exact normalized-question groups; largest group size 3. Propo | Conformal risk control and validation guarantees require calibration/evaluation data independent of training at the prompt/template level; row-level random splits violate exchangeability because duplicate/near-duplicate  | In Phase 2, generate a deterministic grouped split (random_state=42) with GroupShuffleSplit or StratifiedGroupKFold on group_id_near_0.9, verify zero group overlap across splits, stratify approximately by category/label, | True | False | high |
