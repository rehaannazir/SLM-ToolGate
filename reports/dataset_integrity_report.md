# Dataset Integrity Audit

Canonical master: `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`

## Comparison summary

| Comparison | Rows | Missing IDs | Extra IDs | Dup IDs | Raw mismatch cells | Semantic mismatch cells | Consistent |
|---|---:|---:|---:|---:|---:|---:|---|
| json | 3975 | 0 | 0 | 0 | 33294 | 0 | True |
| jsonl | 3975 | 0 | 0 | 0 | 33849 | 0 | True |
| parquet | 3975 | 0 | 0 | 0 | 15780 | 0 | True |
| xlsx | 3975 | 0 | 0 | 0 | 16060 | 0 | True |
| xlsx_patches_combined | 3975 | 0 | 0 | 0 | 16060 | 0 | True |
| derived:ast_only_candidate_calls | 2465 | 1510 | 0 | 0 | 0 | 0 | True |
| derived:primary_candidate_calls | 2850 | 1125 | 0 | 0 | 0 | 0 | True |
| derived:relevance_rule_rows | 1135 | 2840 | 0 | 0 | 0 | 0 | True |
| derived:pending_execution_sql | 340 | 3635 | 0 | 0 | 0 | 0 | True |
| derived:inference_errors_or_not_run | 0 | 3975 | 0 | 0 | 0 | 0 | True |
| inference_progress_log | 3975 | 0 | 0 | 0 | 26214 | 0 | False |

- AST-only filter exact (`AST & syntax_valid==1`): **True** (2465 rows)
- Primary candidate filter exact: **True** (2850 rows)
- Quality report claim checks: **13/13 passed**
- Inference progress log rows: **3975**; matches master semantically: **False**

## Integrity issues recorded

| ID | Sample ID | Problem | Automated safe | Manual needed | Severity |
|---|---|---|---|---|---|
| INT-REP-001 | ALL | JSON/JSONL/Parquet exports encode missing strings differently ('' or 'null') and JSON/JSONL floats are rounded to ~10 decimals. | True | False | low |
| INT-PROGRESS | ALL | Inference-progress log differs from final master output. | False | True | medium |
| SRC-001 | live_relevance_3-3-0 | Upstream source has one duplicate ID (live_relevance_3-3-0) with two different questions; only the first was kept. | False | True | medium |
| SRC-002 | live_irrelevance_120-9-0,live_irrelevance_121-9-1,live_irrel | 5 upstream rows were excluded because of missing ID/question/function or missing ground truth; excluded IDs are absent from master. | False | True | medium |
| SRC-003 | ALL | Upstream BFCL source JSON files are not supplied; only prepared_source_3975.{csv,jsonl} and the pinned revision metadata are present. | False | True | low |
