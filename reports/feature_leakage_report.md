# Feature and Label Leakage Report

Scope: all 54 columns of `BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`. All 23 supplied numeric features are allowed in the feature matrix conditionally; 31 non-feature columns are forbidden as model inputs. See `reports/DATA_LEAKAGE_REPORT.md` for duplicate-prompt and split-leakage analysis.

## 1. Column classification summary

| Group | Columns | Allowed as feature | Critical-risk columns | High-risk columns |
|---|---:|---:|---:|---:|
| candidate numeric features | 23 | True | 3 | 7 |
| non-feature (metadata/text/label) | 31 | False | 19 | 3 |

Feature list (`FEATURE_COLUMNS`, 23 columns): `prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`

Non-feature columns (31) are classified in `data/interim/leakage_feature_classification.csv` with role, risk, and reason.

## 2. Full column classification

| Column | Group | Role | Feature allowed | Leakage risk | Why |
|---|---|---|---|---|---|
| `ast_error_type` | non_feature | label_provenance | False | critical | Official AST checker error category; only populated for incorrect rows. |
| `ast_errors_json` | non_feature | label_provenance | False | critical | Official AST checker detailed errors; produced after model output evaluation. |
| `evaluation_type` | non_feature | metadata_label_defining | False | critical | Determines which evaluator and label column applies; rows with different evaluation types are not comparable. |
| `ground_truth_json` | non_feature | ground_truth | False | critical | Ground-truth possible answers: direct label source. |
| `id` | non_feature | identifier | False | critical | Record identifier; encodes category/name and row index. No legitimate generalisation; using ID-based models is meaningless. |
| `label_args_ok` | non_feature | label_component | False | critical | AST argument-correctness label component. |
| `label_correct` | non_feature | label | False | critical | Binary correctness label; `loss = 1 - label_correct`. |
| `label_method` | non_feature | label_provenance | False | critical | Evaluator method name; identifies label status and failure class. |
| `label_name_ok` | non_feature | label_component | False | critical | AST name-correctness label component (direct target decomposition). |
| `label_reason` | non_feature | label_provenance | False | critical | Text reason for label outcome; names the exact error. |
| `label_status` | non_feature | label_provenance | False | critical | Label provenance status. `ast_output_integrity_failure` is exactly the 50 AST rows with loss=1; deterministic partial label leak. |
| `loss` | non_feature | target | False | critical | Target variable itself (0/1). |
| `loss_name_only` | non_feature | label_component | False | critical | Name-only loss label component. |
| `parsed_calls_json` | non_feature | parsed_output_text | False | critical | Parsed call list with exact tool names/arguments; these are the objects evaluated by AST/SQL. Only derived aggregates (audited separately) may be used. |
| `question_json` | non_feature | raw_text_prompt | False | critical | Raw user question. Text embeddings are a separate controlled experiment; raw/string identity leaks prompt duplication and schema-bound answers. |
| `raw_response` | non_feature | raw_generation_text | False | critical | Raw model text; contains tool names, arguments and occasionally explicit answers. Text features would leak label components and duplicate templates. |
| `sample_key` | non_feature | identifier | False | critical | Composite identifier `benchmark_category::id`; duplicate of ID semantics. |
| `task_type` | non_feature | metadata_label_defining | False | critical | Directly defines label semantics: relevance `abstain` vs `call_any` flips the correctness rule. |
| `tools_json` | non_feature | raw_text_schema | False | critical | Gold tool schemas offered to the model; contains exact function names/parameters used by the AST checker. Must not be encoded as categorical feature. |
| `malformed_tool_blocks` | candidate_numeric_feature | parser_integrity | True | critical | malformed_tool_blocks>0 equals parse_complete==0 and exactly the 50 AST integrity-guard loss=1 rows. |
| `num_pred_calls` | candidate_numeric_feature | parser_output | True | critical | Number of decoded calls. For relevance labels it is a deterministic function of the label; for AST zero-call implies loss=1. Unsafe as an unexamined feature. |
| `parse_complete` | candidate_numeric_feature | parser_integrity | True | critical | parse_complete==0 equals malformed_tool_blocks>0 and exactly the 50 AST integrity-guard loss=1 rows; deterministic partial label component. |
| `benchmark_category` | non_feature | metadata_label_defining | False | high | Category name defines which evaluator/label applies; category associations with loss are task difficulty priors, not deployment-safe signal unless treated as explicit context. |
| `category_short` | non_feature | metadata_label_defining | False | high | Category determines evaluator branch (simple/multiple/parallel/live_*). Allowed only as metadata for stratification/grouping, not as a model feature. |
| `error` | non_feature | pipeline_metadata | False | high | Inference error message; missingness/values encode run failures; forbidden. |
| `argument_count_ratio` | candidate_numeric_feature | rubric_proxy | True | high | Predicted/expected argument count; directly reflects argument-count rubric; NaN when no schema match. |
| `hit_max_tokens` | candidate_numeric_feature | parser_integrity | True | high | Truncation flag; all 5 positive AST rows have loss=1 (one-sided gate). |
| `name_in_schema_frac` | candidate_numeric_feature | schema_alignment | True | high | Fraction of calls matching a schema name; zero/NaN implies loss=1 in AST (100% precision, n=41 incl. NaN). Closely tied to AST name criterion. |
| `required_coverage` | candidate_numeric_feature | schema_alignment | True | high | Fraction of required parameters covered; directly mirrors AST argument-check rubric and gates NaN schema features. |
| `syntax_valid` | candidate_numeric_feature | parser_integrity | True | high | 1 iff any valid call block decoded. Candidate filter; zero implies loss=1 in AST; one-sided deterministic gate. |
| `tool_call_attempted` | candidate_numeric_feature | parser_integrity | True | high | Whether a tool-call tag was emitted; zero implies loss=1 in AST; overlaps syntax_valid. |
| `unknown_param_frac` | candidate_numeric_feature | schema_alignment | True | high | Fraction of unexpected argument names; positive values imply AST argument error (loss=1), directly mirroring checker rubric. |
| `answer_source_file` | non_feature | metadata | False | medium | Upstream answer-file provenance; metadata only. |
| `infer_seconds` | non_feature | runtime_metadata | False | medium | Wall-clock inference time; hardware-dependent, not reproducible and potentially proxy for output length/retries. |
| `retry_count` | non_feature | runtime_metadata | False | medium | Inference retry count; irrelevant here (likely constant) and operational. |
| `run_info` | non_feature | pipeline_metadata | False | medium | Serialized run metadata; may encode environment/time. |
| `source_file` | non_feature | metadata | False | medium | Source file path correlates 1:1 with benchmark category and row ordering. |
| `source_line` | non_feature | metadata | False | medium | Row position in source file; may correlate with dataset ordering/splits in upstream releases. |
| `status` | non_feature | pipeline_metadata | False | medium | Inference status; constant `ok` here; could act as error indicator if errors existed. |
| `arg_grounding_frac` | candidate_numeric_feature | schema_alignment | True | medium | Fraction of arguments grounded in query; overlaps value checks in AST checker; moderate signal (AUC ~0.61) but derived post-hoc. |
| `args_mean_log_prob` | candidate_numeric_feature | uncertainty_call_spans | True | medium | Call-argument token confidence; missing when no call exists; availability depends on parser output. |
| `gen_token_len` | candidate_numeric_feature | length_output | True | medium | Generated token count; post-generation and correlated with completion/truncation; monitor but allowed in post-generation setting. |
| `name_mean_log_prob` | candidate_numeric_feature | uncertainty_call_spans | True | medium | Call-name token confidence; missing when no call exists (795 NaNs; 5 near-zero artifacts). Availability depends on parser output. |
| `query_tool_cosine` | candidate_numeric_feature | similarity_derived | True | medium | Query-tool embedding similarity; NaN for 800 zero-call + 41 unmatched-name rows. Missingness itself is structurally tied to name failure (all 41 missing AST rows loss=1). |
| `schema_complexity` | candidate_numeric_feature | task_context_derived | True | medium | Schema complexity; NaN (841 rows) exactly when no decoded call matches a schema, so missingness is output-dependent. |
| `model_id` | non_feature | pipeline_metadata | False | low | Model identifier; constant for this release; not a predictor. |
| `model_revision` | non_feature | pipeline_metadata | False | low | Model revision hash; constant; not a predictor. |
| `max_entropy` | candidate_numeric_feature | uncertainty | True | low | Legitimate predictive entropy feature. |
| `mean_entropy` | candidate_numeric_feature | uncertainty | True | low | Legitimate predictive entropy feature. |
| `mean_log_prob` | candidate_numeric_feature | uncertainty | True | low | Legitimate model-confidence feature; strongest continuous signal (AUC ~0.82) and not label-derived. |
| `mean_margin` | candidate_numeric_feature | uncertainty | True | low | Legitimate top1-top2 margin feature. |
| `min_token_prob` | candidate_numeric_feature | uncertainty | True | low | Legitimate token confidence feature. |
| `num_available_tools` | candidate_numeric_feature | task_context | True | low | Number of offered tools; known before generation. |
| `prompt_token_len` | candidate_numeric_feature | length_context | True | low | Prompt length is known before generation; allowed, low leakage risk. |

## 3. Deterministic and one-sided feature-to-label gates (AST)

Rules are applied to all 2,500 AST rows and to the 2,465 AST candidate (`syntax_valid==1`). `deterministic_subset` = no loss=0 row satisfies the rule. Single-feature AUCs are in `data/interim/leakage_feature_target_auc.csv`; low AUC can coexist with 100%-precision deterministic gates because the gated rows are a small subset of positives.

| Scope | Rule | Matching rows | % of scope | Loss rate in matching | Recall of loss=1 | Share of loss=0 matching | Deterministic subset |
|---|---|---:|---:|---:|---:|---:|---|
| AST_all | syntax_valid == 0 | 35 | 1.40% | 1.0000 | 0.0529 | 0.0000 | True |
| AST_all | parse_complete == 0 | 50 | 2.00% | 1.0000 | 0.0755 | 0.0000 | True |
| AST_all | malformed_tool_blocks > 0 | 50 | 2.00% | 1.0000 | 0.0755 | 0.0000 | True |
| AST_all | num_pred_calls == 0 | 35 | 1.40% | 1.0000 | 0.0529 | 0.0000 | True |
| AST_all | tool_call_attempted == 0 | 18 | 0.72% | 1.0000 | 0.0272 | 0.0000 | True |
| AST_all | name_in_schema_frac == 0 | 6 | 0.24% | 1.0000 | 0.0091 | 0.0000 | True |
| AST_all | name_in_schema_frac is missing | 35 | 1.40% | 1.0000 | 0.0529 | 0.0000 | True |
| AST_all | query_tool_cosine is missing | 41 | 1.64% | 1.0000 | 0.0619 | 0.0000 | True |
| AST_all | schema_complexity is missing | 41 | 1.64% | 1.0000 | 0.0619 | 0.0000 | True |
| AST_all | hit_max_tokens == 1 | 5 | 0.20% | 1.0000 | 0.0076 | 0.0000 | True |
| AST_all | name_mean_log_prob is missing | 33 | 1.32% | 1.0000 | 0.0498 | 0.0000 | True |
| AST_all | required_coverage != 1 | 53 | 2.12% | 1.0000 | 0.0801 | 0.0000 | True |
| AST_all | required_coverage == 0 | 6 | 0.24% | 1.0000 | 0.0091 | 0.0000 | True |
| AST_all | unknown_param_frac > 0 | 41 | 1.64% | 1.0000 | 0.0619 | 0.0000 | True |
| AST_all | arg_grounding_frac < 1 | 523 | 20.92% | 0.4493 | 0.3550 | 0.1567 | False |
| AST_candidate_syntax_valid | parse_complete == 0 | 33 | 1.34% | 1.0000 | 0.0526 | 0.0000 | True |
| AST_candidate_syntax_valid | malformed_tool_blocks > 0 | 33 | 1.34% | 1.0000 | 0.0526 | 0.0000 | True |
| AST_candidate_syntax_valid | name_in_schema_frac == 0 | 6 | 0.24% | 1.0000 | 0.0096 | 0.0000 | True |
| AST_candidate_syntax_valid | query_tool_cosine is missing | 6 | 0.24% | 1.0000 | 0.0096 | 0.0000 | True |
| AST_candidate_syntax_valid | schema_complexity is missing | 6 | 0.24% | 1.0000 | 0.0096 | 0.0000 | True |
| AST_candidate_syntax_valid | hit_max_tokens == 1 | 3 | 0.12% | 1.0000 | 0.0048 | 0.0000 | True |
| AST_candidate_syntax_valid | required_coverage != 1 | 18 | 0.73% | 1.0000 | 0.0287 | 0.0000 | True |
| AST_candidate_syntax_valid | required_coverage == 0 | 6 | 0.24% | 1.0000 | 0.0096 | 0.0000 | True |
| AST_candidate_syntax_valid | unknown_param_frac > 0 | 41 | 1.66% | 1.0000 | 0.0654 | 0.0000 | True |
| AST_candidate_syntax_valid | arg_grounding_frac < 1 | 523 | 21.22% | 0.4493 | 0.3748 | 0.1567 | False |
| AST_candidate_syntax_valid | argument_count_ratio != 1 | 787 | 31.93% | 0.2668 | 0.3349 | 0.3139 | False |
| AST_candidate_syntax_valid | argument_count_ratio < 1 | 773 | 31.36% | 0.2536 | 0.3126 | 0.3139 | False |
| AST_candidate_syntax_valid | argument_count_ratio > 1 | 8 | 0.33% | 1.0000 | 0.0128 | 0.0000 | True |

### Key gate findings

- `parse_complete == 0` and `malformed_tool_blocks > 0` are identical (150 rows overall; 50 AST rows = all `ast_output_integrity_failure` rows) and have **100% loss=1 precision** both in AST (50/50) and the AST candidate (33/33).
- `syntax_valid == 0`, `num_pred_calls == 0`, `tool_call_attempted == 0`, `name_in_schema_frac` missing and `query_tool_cosine` missing each isolate small all-loss=1 AST subsets.
- `name_in_schema_frac == 0` (6 AST rows, all loss=1) and `query_tool_cosine` missing (41 AST rows, all loss=1) are output-dependent schema-matching artifacts.
- `unknown_param_frac > 0` and `required_coverage != 1` identify AST argument-error rows with 100% precision. These are rubric proxies, not pre-execution predictors.

## 4. Relevance label is a function of parser output

- Labelled relevance rows: **1092** (1,075 abstain + 17 call_any).
- Presence-rule accuracy: abstain **1.000**, call_any **1.000**.
- Single-feature AUC vs relevance loss: `num_pred_calls` **0.9875**, `syntax_valid` **0.9869**, `tool_call_attempted` **0.9869**.
- Crosstab `num_pred_calls == 0` vs `label_correct`: `{0.0: {False: 370, True: 2}, 1.0: {False: 15, True: 705}}`. The 17 call_any rows reverse the direction of the abstain rule, which is why the pooled single-feature AUC is 0.987 rather than 1.000.
- **Implication:** `num_pred_calls`, `syntax_valid`, `tool_call_attempted` cannot be used to predict relevance correctness; the label is defined from them. Relevance must be a separate secondary experiment using pre-generation features only.

## 5. Single-feature diagnostic AUCs (AST candidate, n=2,465)

| Feature | Non-missing | Direct AUC | |AUC-0.5|+0.5 | Missing-indicator AUC | Missing-indicator precision(loss=1) | Missing-indicator recall(loss=1) |
|---|---:|---:|---:|---:|---:|---:|
| mean_entropy | 2465 | 0.827 | 0.827 | NA | NA | NA |
| max_entropy | 2465 | 0.824 | 0.824 | NA | NA | NA |
| mean_log_prob | 2465 | 0.182 | 0.818 | NA | NA | NA |
| mean_margin | 2465 | 0.184 | 0.816 | NA | NA | NA |
| min_token_prob | 2465 | 0.188 | 0.812 | NA | NA | NA |
| args_mean_log_prob | 2465 | 0.225 | 0.775 | NA | NA | NA |
| gen_token_len | 2465 | 0.639 | 0.639 | NA | NA | NA |
| arg_grounding_frac | 2465 | 0.388 | 0.612 | NA | NA | NA |
| name_mean_log_prob | 2465 | 0.422 | 0.578 | NA | NA | NA |
| prompt_token_len | 2465 | 0.576 | 0.576 | NA | NA | NA |
| query_tool_cosine | 2459 | 0.434 | 0.566 | 0.505 | 1.000 | 0.010 |
| unknown_param_frac | 2465 | 0.533 | 0.533 | NA | NA | NA |
| schema_complexity | 2459 | 0.531 | 0.531 | 0.505 | 1.000 | 0.010 |
| num_pred_calls | 2465 | 0.530 | 0.530 | NA | NA | NA |
| parse_complete | 2465 | 0.474 | 0.526 | NA | NA | NA |
| malformed_tool_blocks | 2465 | 0.526 | 0.526 | NA | NA | NA |
| num_available_tools | 2465 | 0.522 | 0.522 | NA | NA | NA |
| required_coverage | 2465 | 0.486 | 0.514 | NA | NA | NA |
| name_in_schema_frac | 2465 | 0.487 | 0.513 | NA | NA | NA |
| argument_count_ratio | 2459 | 0.511 | 0.511 | 0.505 | 1.000 | 0.010 |
| hit_max_tokens | 2465 | 0.502 | 0.502 | NA | NA | NA |
| syntax_valid | 2465 | NA | NA | NA | NA | NA |
| tool_call_attempted | 2465 | NA | NA | NA | NA | NA |

The strongest legitimate continuous signals are uncertainty features (`mean_entropy` directed AUC 0.827, `max_entropy` 0.824, `mean_log_prob` 0.818, `mean_margin` 0.816, `min_token_prob` 0.812, `args_mean_log_prob` 0.775). Parser flags have near-0.5 ranking AUC within the candidate because they cover few positives, but remain 100%-precision partial label leaks.

## 6. Recommended feature sets

- **Full supplied set (23):** for audit/diagnostic only. Contains 5 parser-integrity indicators (`syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`) and rubric proxies.
- **Reduced set (18):** excludes parser-integrity indicators; still contains rubric/availability features and must be reported with ablations.
- **Pre-generation-only set (proposal):** `prompt_token_len`, `num_available_tools` (and any schema-only feature that can be computed from offered tools before model output), with category metadata for stratification only. This is the only set that is genuinely available for selective-execution routing decisions made before seeing the model's call.
- **Post-generation label-free set (proposal):** pre-generation set + uncertainty features (`mean_*`, `min_token_prob`, `gen_token_len`), excluding all schema-matching/rubric features and parser-integrity gates; still not causal for AST label but available after generation without comparing to gold answer.
- No feature values were changed, imputed, or removed from the master data.

## 7. Issues recorded

| Issue | Category | Problem | Automated safe | Manual review | Severity |
|---|---|---|---|---|---|
| LEAK-REL-001 | leakage/relevance_label_is_feature_function | Relevance label_correct is a deterministic function of num_pred_calls / presence of a decoded call: rule accuracy is 100% on 1,075 abstain rows and 100% on 17 call_any rows; num_pred_calls alone separates relevance loss with single-feature AUC 0.987 (syntax_va | False | False | critical |
| LEAK-PARSER-001 | leakage/one_sided_deterministic_label_gates | Multiple parser-integrity and schema/availability flags are one-sided deterministic gates for AST loss=1 (zero false positives within AST): AST_all:syntax_valid == 0 (n=35, loss_rate=1.00); AST_all:parse_complete == 0 (n=50, loss_rate=1.00); AST_all:malformed_ | False | True | high |
| LEAK-SCHEMA-001 | leakage/structural_missingness_label_signal | query_tool_cosine/schema_complexity/argument_count_ratio are missing iff num_pred_calls==0 OR name_in_schema_frac==0 (841 rows overall: 800 zero-call + 41 with calls but no schema match). Every one of the 41 missing-cosine AST rows has loss=1; all 6 missing sc | False | False | high |
| LEAK-RUBRIC-001 | leakage/rubric_proxy_features | Schema alignment features directly mirror AST rubric components: name_in_schema_frac==0 (6 rows) and required_coverage!=1 / unknown_param_frac>0 etc. have 100% loss=1 precision; argument_count_ratio encodes call/argument count correctness. | False | True | high |
| LEAK-COL-002 | leakage/forbidden_columns_excluded | All 31 non-feature columns (ID, category/task/evaluation metadata, raw text, schemas, ground truth, raw/parsed responses, and 10 label/provenance/error columns) are explicitly classified as forbidden for the feature matrix. Candidate FEATURE_COLUMNS (23) overl | True | False | info |
| LEAK-DUP-001 | leakage/duplicate_prompts | Normalized user-question duplicates exist across the data: master has 248 duplicate extra rows (3727 unique questions for 3,975 rows); AST candidate has 122 extra duplicate rows in 118 groups (240 rows; sizes 2-3), 99 groups span categories, all 118 differ in  | True | False | high |
| LEAK-DUP-002 | leakage/cross_evaluation_type_prompt_overlap | 21 normalized question groups (51 rows) occur in multiple evaluation types: {'AST|RELEVANCE': 21}. | True | False | medium |
| LEAK-TEXT-001 | leakage/raw_text_and_ground_truth | raw_response, parsed_calls_json, question_json, tools_json, ground_truth_json, label_reason, ast_error_type and ast_errors_json are excluded from numeric features because they contain the answer, exact call names/arguments, or checker error text. | True | False | critical |
| LEAK-SPLIT-001 | leakage/split_proposal | Grouped split proposal only (not executed): N=2465 AST candidate rows fall into 2329 near-duplicate groups (TF-IDF word 1-2 gram cosine threshold 0.90) / 2343 exact normalized-question groups; largest group size 3. Proposed proportions 50/25/25 (train/val/test | True | False | high |
