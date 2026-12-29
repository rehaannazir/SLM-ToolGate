# Label Quality and Category-Aware Evaluation Report

## 1. Evaluation methodology actually present in the supplied data

### A. AST evaluation
- Checker source supplied in project: `data/raw/BFCL_ML_Project_V5_2/bfcl_v3_official_checker/bfcl_eval/eval_checker/ast_eval/ast_checker.py` (+ type converters and type mappings).
- Pinned checker commit in run metadata: `cd9429c` (dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`, model `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`).
- Function signature: `ast_checker(func_description, model_output, possible_answer, language, test_category, model_name)`.
- Inputs used in re-validation: `func_description = json.loads(tools_json)`; `model_output = [{call['name']: call['arguments']} for call in parsed_calls_json]`; `possible_answer = json.loads(ground_truth_json)`; `language` = Java for `java`, JavaScript for `javascript`, Python otherwise; `test_category` = `category_short` (so live_* categories route through the same simple/multiple/parallel branches); `model_name = Qwen/Qwen2.5-3B-Instruct`.
- The official checker validates function names, required/unexpected parameters, types, values, list/dict nested structures, and multiple/parallel call counts. Language-specific conversion is handled by the supplied Java/JavaScript type converters.

### B. Relevance / Irrelevance
- Supplied rule (`bfcl_v3_compatible_relevance_presence_rule`):
  - For `task_type == abstain` (irrelevance, live_irrelevance): `label_correct = 1` iff there are **zero** decoded function calls (`num_pred_calls == 0`).
  - For `task_type == call_any` (live_relevance): `label_correct = 1` iff there is **at least one** decoded function call (`num_pred_calls > 0`).
- This is a **research-specific presence rule**. It does not verify semantic appropriateness of the tool or arguments. It is kept separate from AST evaluation and must not be described as an official BFCL semantic relevance score.

### C. Execution categories (`exec_simple`, `exec_multiple`, `exec_parallel`, `exec_parallel_multiple`)
- No execution evaluator or candidate function implementations are present in the supplied archive (only the AST checker snapshot exists).
- All 240 execution rows retain original question, tool schema, ground truth, response, extracted features, and are marked `needs_execution_evaluator`.
- No loss value is fabricated.

### D. SQL category
- SQL correctness can allow different textual statements with equivalent database results; argument-string equality is not a valid evaluator.
- All 100 SQL rows are preserved with `needs_sql_evaluator` and no invented loss value.

## 2. Counts by label status

| Label status | Rows | Defined loss |
|---|---:|---:|
| official_ast_label | 2450 | 2450 |
| bfcl_relevance_rule_label | 1092 | 1092 |
| needs_execution_evaluator | 240 | 0 |
| needs_sql_evaluator | 100 | 0 |
| ast_output_integrity_failure | 50 | 50 |
| relevance_output_incomplete | 43 | 0 |

- Total defined loss rows: **3592**; missing loss rows: **383**.
- AST: 2450 official AST labels (1838 correct, 612 incorrect) + 50 output-integrity guard labels (all loss=1).
- Relevance: 1092 defined labels, 43 missing (incomplete output).
- Execution pending: 240/240; SQL pending: 100/100.
- Pending rows with any non-null supervised label field: **0** (must be 0).

## 3. Official BFCL V3 AST checker re-validation

- AST rows checked with supplied official checker: **2500**; exceptions: **0**.
- Official-label rows where checker result contradicts existing `label_correct`: **1**.
- AST integrity-guard rows whose **partial parsed calls** pass the official checker in isolation: **15 of 50**.

### Discrepancy detail

| ID | Category | Existing label_correct | Official checker valid | Existing label_reason |
|---|---|---:|---:|---|
| simple_363 | BFCL_v3_simple | 0.0 | 1.0 | official_ast_valid;function_name_or_call_count_mismatch |

Root cause of `simple_363`: tool schema function name is `restaurant_search.find_closest`, while the ground-truth possible-answer key is `find_closest`. The official AST checker's simple-function branch checks the schema function name against model output and returns valid; the supplied V5.2 wrapper added a `function_name_or_call_count_mismatch` check that overrode the official result without populating `ast_error_type`/`ast_errors_json`. **This label requires manual resolution; it was not silently modified.**

## 4. Internal label consistency checks

- Total row-level rule violations found: **1** (3974/3975 rows clean).
- Verified rules: binary domain; `label_correct = 1 - loss` for all defined rows; missingness parity; AST `name_ok`/`args_ok` relation; `loss_name_only = 1 - label_name_ok`; status↔method mapping; status↔evaluation-type; pending rows have no labels; relevance presence rule and reason; AST incorrect label has error metadata; `label_reason` prefix equals `ast_error_type`; error metadata non-empty.
- `label_correct = 1 - loss` passed for all 3,592 labelled rows.
- Relevance presence rule passed for all 1,092 defined relevance labels (0 mismatches).
- Two relevance rows have `label_status = relevance_output_incomplete` despite `parse_complete = 1`: `live_irrelevance_368-81-29` (hit_max_tokens=1) and `live_irrelevance_386-81-47` (hallucinated continuation after tool call). Parser completeness alone does not detect generation truncation/continuation.

## 5. Label issues requiring attention

| Issue | Sample ID(s) | Severity | Automated fix safe | Manual review | Problem |
|---|---|---|---|---|---|
| LBL-AST-DISC-simple_363 | simple_363 | high | False | True | Official AST checker disagrees with existing AST label (existing correct=0, checker valid=1). |
| LBL-AST-GUARD-001 | 50 rows (e.g. java_36, java_50, java_82, java_83, javascript_19, javascript_35, javascript | medium | False | True | 50 AST rows are labelled loss=1 by a research-defined output-integrity guard rather than the official AST checker. |
| LBL-REL-001 | 43 rows (e.g. irrelevance_1, irrelevance_10, irrelevance_101, irrelevance_115, irrelevance | medium | False | False | 43 relevance rows have no label because output parsing/decoding was incomplete. |
| LBL-REL-UNTAG-live_irrelevance_67-2-55 | live_irrelevance_67-2-55 | high | False | True | Fenced illustrative JSON without <tool_call> tags was parsed as a tool call and labelled as an incorrect relevance response. |
| LBL-REL-RULE-001 | ALL | medium | False | False | Relevance labels use the research-specific BFCL-v3-compatible presence rule, not an official semantic relevance checker. |
| LBL-EXEC-001 | 240 rows (all EXECUTION) | medium | False | False | Execution categories have 240 rows with no supervised labels; official execution evaluator and function implementations are unavailable. |
| LBL-SQL-001 | 100 rows (all SQL) | medium | False | False | SQL category has 100 rows with no supervised labels; SQL semantic/equivalence evaluator is unavailable. |

## 6. Recommended label handling

1. **Primary AST experiment**: use official AST labels plus explicitly documented integrity-guard labels, or run primary on official labels (2,432 candidate rows after excluding the disputed row) with a sensitivity analysis on guard rows. Never call guard labels 'official AST labels'.
2. **Manual review**: resolve `simple_363`; verify the 15 guard rows whose partial calls pass the checker; review `live_irrelevance_67-2-55` (untagged fenced JSON treated as a call); verify the 2 incomplete outputs with parse_complete=1.
3. **Keep relevance separate** as a secondary experiment with the documented presence-rule definition.
4. **Keep execution and SQL pending**; do not merge them into the primary AST target.
5. **Never treat missing labels as correct**. Use explicit exclusion masks and report missing-label counts.
