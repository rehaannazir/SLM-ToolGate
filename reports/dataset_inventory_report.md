# Dataset Inventory Report

Scope: all files under `data/raw/BFCL_ML_Project_V5_2/` were inspected without modifying any original file.

## 1. File inventory summary

- Files inspected: **47**
- Master dataset: **3975 rows × 54 columns**, **3975 unique IDs**, duplicate IDs: **0**
- Original archive extracted from supplied ZIP; all 26 archive members with loose copies match by SHA-256: **True**

| File | Role | Rows | Columns/Notes | Size (bytes) |
|---|---|---:|---|---:|
| BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv | master_inference_output | 3975 | cols=54 | 13455279 |
| BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.json | master_inference_output | 3975 | cols=54 | 17003692 |
| BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.jsonl | master_inference_output | 3975 | cols=54 | 17003691 |
| BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.parquet | master_inference_output | 3975 | cols=54 | 2560306 |
| BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.xlsx | master_inference_output | 3975 | cols=54 | 2743845 |
| BFCL_Qwen25_V5_2_COMPLETE_outputs.zip | master_output_archive | 25 |  | 19847466 |
| BFCL_V5_2_AST_only_candidate_calls.csv | derived_audit_subset | 2465 | cols=54 | 8837061 |
| BFCL_V5_2_inference_errors_or_not_run.csv | derived_audit_subset | 0 | cols=54 | 783 |
| BFCL_V5_2_pending_execution_sql_evaluation.csv | derived_audit_subset | 340 | cols=54 | 848877 |
| BFCL_V5_2_primary_candidate_calls.csv | derived_audit_subset | 2850 | cols=54 | 10239140 |
| BFCL_V5_2_relevance_rule_rows.csv | derived_audit_subset | 1135 | cols=54 | 3661642 |
| excel_patches_500_rows/BFCL_V5_2_patch_01.xlsx | master_excel_patch | 500 | cols=54 | 322927 |
| excel_patches_500_rows/BFCL_V5_2_patch_02.xlsx | master_excel_patch | 500 | cols=54 | 341782 |
| excel_patches_500_rows/BFCL_V5_2_patch_03.xlsx | master_excel_patch | 500 | cols=54 | 386645 |
| excel_patches_500_rows/BFCL_V5_2_patch_04.xlsx | master_excel_patch | 500 | cols=54 | 384612 |
| excel_patches_500_rows/BFCL_V5_2_patch_05.xlsx | master_excel_patch | 500 | cols=54 | 321036 |
| excel_patches_500_rows/BFCL_V5_2_patch_06.xlsx | master_excel_patch | 500 | cols=54 | 367441 |
| excel_patches_500_rows/BFCL_V5_2_patch_07.xlsx | master_excel_patch | 500 | cols=54 | 393932 |
| excel_patches_500_rows/BFCL_V5_2_patch_08.xlsx | master_excel_patch | 475 | cols=54 | 260614 |
| inference_progress.jsonl | pipeline_metadata | 3975 | cols=53 | 17464473 |
| prepared_source_3975.csv | source_or_supporting_input | 3975 | cols=11 | 9062856 |
| prepared_source_3975.jsonl | source_or_supporting_input | 3975 | cols=11 | 9793788 |
| quality_report_v5_2.json | pipeline_metadata |  | cols=27 | 1422 |
| query_tool_cosine_v5_2.csv | source_or_supporting_input | 3975 | cols=2 | 139975 |
| run_manifest.json | pipeline_metadata |  | cols=11 | 1845 |
| source_duplicate_id_audit.csv | source_or_supporting_input | 1 | cols=8 | 1570 |
| source_excluded_rows_audit.csv | source_or_supporting_input | 5 | cols=6 | 2065 |

Official evaluator source snapshot files: **20** under `bfcl_v3_official_checker/` (AST checker, type mappings, Java/JS type converters; commit recorded as `cd9429c`).

## 2. Master dataset verification (A–F)

- Total rows: **3975**
- Unique IDs: **3975**
- Duplicate IDs: **0**
- Missing IDs: **0** (checked against prepared source and all derived files)
- Status: all 3,975 rows have `status == 'ok'`; `error` column has 0 non-null values.
- Batch consistency: benchmark_category ↔ category_short match: **True**; source_file match: **True**; sample_key pattern match: **True**

### Missing values by column (non-zero only)

| Column | Missing | Missing % |
|---|---:|---:|
| error | 3975 | 100.00% |
| ast_error_type | 3364 | 84.63% |
| label_args_ok | 1653 | 41.58% |
| label_name_ok | 1525 | 38.36% |
| loss_name_only | 1525 | 38.36% |
| ast_errors_json | 1525 | 38.36% |
| answer_source_file | 1375 | 34.59% |
| ground_truth_json | 1135 | 28.55% |
| schema_complexity | 841 | 21.16% |
| argument_count_ratio | 841 | 21.16% |
| query_tool_cosine | 841 | 21.16% |
| name_in_schema_frac | 800 | 20.13% |
| required_coverage | 800 | 20.13% |
| unknown_param_frac | 800 | 20.13% |
| arg_grounding_frac | 800 | 20.13% |
| name_mean_log_prob | 795 | 20.00% |
| args_mean_log_prob | 795 | 20.00% |
| label_correct | 383 | 9.64% |
| loss | 383 | 9.64% |

## 3. Export consistency (H)

All exports were compared by stable `id`. Semantic comparison treats `NaN`, empty string and `'null'` as equivalent missing markers, and allows a 1e-7 float tolerance for JSON rounding.

| Export | Rows | Missing IDs | Extra IDs | Dup IDs | Raw mismatched cells | Semantic mismatched cells | Max float diff | Semantically consistent |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| json | 3975 | 0 | 0 | 0 | 33294 | 0 | 5.00e-11 | True |
| jsonl | 3975 | 0 | 0 | 0 | 33849 | 0 | 5.00e-11 | True |
| parquet | 3975 | 0 | 0 | 0 | 15780 | 0 | 8.88e-16 | True |
| xlsx | 3975 | 0 | 0 | 0 | 16060 | 0 | 1.78e-15 | True |
| xlsx_patches_combined | 3975 | 0 | 0 | 0 | 16060 | 0 | 1.78e-15 | True |

Notes: raw mismatches in JSON/JSONL are caused by ~10-decimal rounding and alternate null spellings; Parquet raw mismatches are alternate null strings; XLSX and the 8 patches match the CSV exactly. No substantive value differences were found.

## 4. Derived dataset relationships

| Derived file | Rows | Unique IDs | Subset of master | Missing vs master | Missing IDs / Duplicates | Exact master columns |
|---|---:|---:|---|---:|---|---:|
| BFCL_V5_2_AST_only_candidate_calls.csv | 2465 | 2465 | True | 1510 | 0 | 53/54 |
| BFCL_V5_2_primary_candidate_calls.csv | 2850 | 2850 | True | 1125 | 0 | 53/54 |
| BFCL_V5_2_relevance_rule_rows.csv | 1135 | 1135 | True | 2840 | 0 | 49/54 |
| BFCL_V5_2_pending_execution_sql_evaluation.csv | 340 | 340 | True | 3635 | 0 | 51/54 |
| BFCL_V5_2_inference_errors_or_not_run.csv | 0 | 0 | True | 3975 | 0 | 21/54 |

- Prepared source JSONL/CSV: 3975 rows, IDs match master, semantic mismatches: {}
- Query-tool cosine file: 3975 rows; 841 missing values; matches master column on common IDs: True
- Source duplicate-ID audit: 1 collision (`live_relevance_3-3-0`); kept ID present in master: ['live_relevance_3-3-0']
- Source excluded-rows audit: 5 rows excluded upstream; none present in master: True

## 5. Category and evaluation-type distributions (I, J)

| Category | Evaluation type | Rows | Task type | Defined loss rows |
|---|---|---:|---|---:|
| exec_multiple | EXECUTION | 50 | call=50 | 0 |
| exec_parallel | EXECUTION | 50 | call=50 | 0 |
| exec_parallel_multiple | EXECUTION | 40 | call=40 | 0 |
| exec_simple | EXECUTION | 100 | call=100 | 0 |
| irrelevance | RELEVANCE | 240 | abstain=240 | 232 |
| java | AST | 100 | call=100 | 100 |
| javascript | AST | 50 | call=50 | 50 |
| live_irrelevance | RELEVANCE | 878 | abstain=878 | 843 |
| live_multiple | AST | 1052 | call=1052 | 1052 |
| live_parallel | AST | 16 | call=16 | 16 |
| live_parallel_multiple | AST | 24 | call=24 | 24 |
| live_relevance | RELEVANCE | 17 | call_any=17 | 17 |
| live_simple | AST | 258 | call=258 | 258 |
| multiple | AST | 200 | call=200 | 200 |
| parallel | AST | 200 | call=200 | 200 |
| parallel_multiple | AST | 200 | call=200 | 200 |
| simple | AST | 400 | call=400 | 400 |
| sql | SQL | 100 | call=100 | 0 |

### Evaluation type totals

| Evaluation type | Rows |
|---|---:|
| AST | 2500 |
| RELEVANCE | 1135 |
| EXECUTION | 240 |
| SQL | 100 |

### Label status totals

| Label status | Rows | Label method |
|---|---:|---|
| official_ast_label | 2450 | official_bfcl_v3_ast_checker |
| bfcl_relevance_rule_label | 1092 | bfcl_v3_compatible_relevance_presence_rule |
| needs_execution_evaluator | 240 | pending_bfcl_execution_evaluator |
| needs_sql_evaluator | 100 | pending_sql_equivalence_evaluator |
| ast_output_integrity_failure | 50 | official_bfcl_v3_ast_plus_output_integrity_guard |
| relevance_output_incomplete | 43 | bfcl_v3_compatible_relevance_presence_rule |

## 6. Cross-check against supplied quality report

- Supplied `quality_report_v5_2.json` matches recomputed totals: **True**
- `run_manifest.json` expected_total: **3975**; actual: **3975**

## 7. Important inventory notes

- All 3,975 source records are present in the master CSV/JSON/JSONL/Parquet/XLSX and 8 Excel patches; no duplicate or missing IDs were found.
- JSON/JSONL represent missing values inconsistently ('' or 'null') and round floats to ~10 decimals; Parquet preserves floats but uses '' for missing strings. XLSX/patches match the CSV exactly.
- Source duplicate-ID audit documents one ID collision (live_relevance_3-3-0) with a different question; the kept copy is in the master. Upstream source JSON files are not supplied, so this cannot be re-verified against upstream BFCL.
- query_tool_cosine is missing for 841 rows: exactly all 800 rows with num_pred_calls == 0, plus 41 rows with parsed calls; this is not missing at random.
