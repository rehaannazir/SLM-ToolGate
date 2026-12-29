# 05 · Exploratory Data Analysis Report

**Project:** SLM-ToolGate / ToolGuard  
**Frozen cohort:** `data/processed/phase2_official_ast_v1.csv` (2,431 rows × 32 columns)  
**Supplied source PDF:** preserved at [`docs/references/EDA_Original_Report.pdf`](../docs/references/EDA_Original_Report.pdf)  
**Extracted PDF text:** [`docs/references/EDA_Extracted_Text.txt`](../docs/references/EDA_Extracted_Text.txt)  
**Report date:** 2026-12-30

## 1. Source material, extraction, and limitations

The project was supplied with an external six-page EDA PDF titled **“AST loss EDA in simple English”** (source path `C:\Users\User\Desktop\EDA_AST.pdf`, 402,119 bytes, SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`). The PDF was copied byte-for-byte to `docs/references/EDA_Original_Report.pdf`.

**Material and extraction limitations**

- Direct visual PDF reading was unavailable in the assistant interface; local `PyMuPDF 1.26.7` text extraction succeeded (6 pages, ~5.8k characters) and was saved to `docs/references/EDA_Extracted_Text.txt`.
- The extracted text includes document footers with a date/time (`29/12/2026, 20:58`) and a Claude chat URL. That URL is metadata from the supplied artifact, not a project dependency; it was not fetched.
- The original PDF’s charts are not reproduced here. This report links to the project’s existing figures under `reports/figures/` and provides numeric cross-checks directly from the frozen cohort.
- The PDF reports rounded numbers (typically 2–3 decimals) and does not ship its analysis code. Where a PDF statement could be checked, it was recomputed from the frozen CSV; where recomputation differs due to binning/definitions, both are shown explicitly.
- The PDF is a **supplied EDA reference**, not an authoritative label source and not a replacement for Phase 2–5 reports. Labels remain governed by `DATA_CARD.md` and the frozen Phase 1–2 audit trail.
- No rows were added, deleted, or relabeled while preparing this report.

## 2. Cohort shape and cleanliness

| Check | Frozen cohort result | Supplied EDA PDF statement | Status |
|---|---:|---:|---|
| Rows | 2,431 | 2,431 | Matches |
| Columns | 32 | 32 | Matches |
| Duplicate rows | 0 | 0 | Matches |
| Duplicate IDs | 0 | Not stated | Verified |
| Unique `y_loss` failures | 593 (24.39%) | 593 (24.4%) | Matches |
| Passes (`y_loss=0`) | 1,838 | 1,838 | Matches |
| Near-duplicate groups | 2,296 | Not stated | Verified |
| Constant columns | `evaluation_type`, `label_status`, `is_integrity_guard` | Same three named as uninformative | Matches |
| Missing cells | 6 each in `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` (18 total) | Same six rows per column | Matches |

The supplied PDF notes that row numbers go up to 2,464 while 2,431 rows exist (34 missing row indices), and that the file does not explain the gap. In the frozen project, this corresponds to excluded integrity-guard/unresolved rows documented in `DATA_CARD.md`; this report does not invent an additional explanation beyond the frozen audit trail.

The 6 rows with missing structural features are all in `live_multiple`; all 6 have `name_in_schema_frac = 0` and `y_loss = 1` (wrong function name in the original AST call). Their IDs are:

`live_multiple_226-100-0`, `live_multiple_259-123-0`, `live_multiple_27-7-0`, `live_multiple_32-10-2`, `live_multiple_718-165-5`, `live_multiple_722-165-9`.

Only these three features are approved for structural missingness; ToolGuard/RiskGate rejects missingness anywhere else. This also makes `live_multiple_226-100-0` a useful verified ABSTAIN/missingness demonstration preset.

## 3. Target and category structure

`y_loss = 1` means the recorded call failed the official AST evaluation; `y_loss = 0` means it passed.

| Category | Rows | Failures | Failure rate | Groups |
|---|---:|---:|---:|---:|
| `live_multiple` | 1,042 | 301 | 28.89% | 1,024 |
| `simple` | 399 | 20 | 5.01% | 397 |
| `live_simple` | 244 | 68 | 27.87% | 237 |
| `multiple` | 200 | 18 | 9.00% | 196 |
| `parallel` | 188 | 39 | 20.74% | 187 |
| `parallel_multiple` | 181 | 34 | 18.78% | 181 |
| `java` | 95 | 66 | 69.47% | 95 |
| `javascript` | 43 | 29 | 67.44% | 43 |
| `live_parallel_multiple` | 24 | 12 | 50.00% | 24 |
| `live_parallel` | 15 | 6 | 40.00% | 13 |

This confirms the PDF’s main category message: `java` and `javascript` fail roughly 67–69% of the time, while `simple` fails only about 5%. The smallest categories (`live_parallel`, 15 rows; `live_parallel_multiple`, 24 rows; `javascript`, 43 rows) have wide uncertainty; Phase 4 suppresses unstable category diagnostics rather than reporting them as precise.

See `reports/figures/category_failure_rates.png` and `reports/figures/category_execution_coverage.png` for existing project visuals.

## 4. Univariate feature association with failure

The table below compares the PDF’s rounded AUC values with ROC-AUC recomputed from the frozen cohort. For AUC values below 0.5, the feature is inversely associated with failure (lower values indicate higher risk); the PDF lists the raw orientation.

| Feature | PDF AUC | Recomputed AUC | Direction / median (pass vs fail) |
|---|---:|---:|---|
| `mean_entropy` | 0.819 | 0.819 | Higher entropy → failure; median 0.00481 vs 0.02733 |
| `max_entropy` | 0.815 | 0.815 | Higher max entropy → failure; 0.12488 vs 0.68355 |
| `mean_log_prob` | 0.190 | 0.190 | Lower log-probability → failure; -0.00077 vs -0.01215 |
| `mean_margin` | 0.193 | 0.193 | Lower margin → failure; 0.9986 vs 0.9809 |
| `min_token_prob` | 0.197 | 0.197 | Lower minimum token probability → failure; 0.97576 vs 0.66799 |
| `args_mean_log_prob` | 0.213 | 0.213 | Lower argument log-probability → failure; -0.00105 vs -0.01683 |
| `gen_token_len` | 0.620 | 0.620 | Longer generation weakly associated with failure; 39 vs 47 |
| `prompt_token_len` | 0.582 | 0.582 | Longer prompts weakly associated with failure; 456 vs 596 |
| `arg_grounding_frac` | 0.387 | 0.387 | Lower grounding → failure; medians both 1.0 |
| `name_mean_log_prob` | 0.430 | 0.430 | Weak inverse association; medians near zero |
| `query_tool_cosine` | 0.433 | 0.433 | Weak inverse association; 0.4763 vs 0.4307 |
| `required_coverage` | 0.487 | 0.487 | Medians both 1.0; failures concentrate in incomplete calls |
| `name_in_schema_frac` | 0.488 | 0.488 | Medians both 1.0; any 0 value fails |
| `num_pred_calls` | 0.507 | 0.507 | Near chance; median 1 for both |
| `argument_count_ratio` | 0.506 | 0.506 | Near chance; median 1 for both |
| `num_available_tools` | 0.525 | 0.525 | Near chance; median 2 for both |
| `unknown_param_frac` | 0.533 | 0.533 | Medians both 0.0; any >0 fails |
| `schema_complexity` | 0.538 | 0.538 | Weak positive association; 2.3026 vs 2.3979 |

The PDF’s headline interpretation — **model uncertainty is the strongest warning signal** — is strongly supported: entropy and token-probability features separate failures far better than simple metadata counts. The existing figure `reports/figures/feature_target_correlation_ast.png` shows related structure.

The PDF also notes that confidence/uncertainty columns are strongly correlated and carry overlapping information. Phase 2 retained many of these features in Configuration C (18 features); coefficient/feature importance should not be interpreted as independent causal effects.

## 5. Structural mistakes and failure patterns

Recomputed from the frozen cohort, matching the PDF’s counts:

| Pattern in frozen features | Rows | Failure rate with pattern | Failure rate without pattern |
|---|---:|---:|---:|
| Function name not in tool list (`name_in_schema_frac < 1`) | 14 | 100.0% | 24.0% |
| Required input missing (`required_coverage < 1`) | 16 | 100.0% | 23.9% |
| Unknown input added (`unknown_param_frac > 0`) | 39 | 100.0% | 23.2% |
| Some inputs not found in question (`arg_grounding_frac < 1`) | 511 | 43.6% | 19.3% |
| Most inputs not found in question (`arg_grounding_frac < 0.5`) | 75 | 65.3% | 23.1% |
| More than one call (`num_pred_calls > 1`) | 426 | 25.6% | 24.1% |

There are **41 rows** with at least one strict structural error (wrong name, missing required input, or unknown parameter); **all 41 failed**. As the PDF emphasizes, however, these obvious structural mistakes are only a small share of the 593 total failures; most failures come from subtler semantic/argument issues and uncertainty signals.

## 6. Does model confidence know when it is wrong?

The supplied PDF says that in the least-sure bin the failure rate is about 71%, and even in the most-sure bin it is still about 9%. The frozen cohort’s entropy quintiles give a similar but not identical pattern (differences reflect binning/feature choice):

| `mean_entropy` quintile | Rows | Failure rate |
|---|---:|---:|
| Q1 (lowest entropy / most confident) | 487 | 7.80% |
| Q2 | 486 | 4.73% |
| Q3 | 486 | 14.20% |
| Q4 | 486 | 30.66% |
| Q5 (highest entropy / least confident) | 486 | 64.61% |

Conclusion: uncertainty is highly informative, **but confidence alone does not catch every mistake**. A low-entropy prediction can still fail, motivating calibrated probabilities and a risk-controlled abstention policy rather than a naive confidence cutoff.

## 7. Near-duplicate groups and leakage risk

The PDF reports **127 groups of very similar examples containing 262 rows**, warning that splitting copies across train/test can inflate performance. The frozen cohort confirms exactly:

- 127 near-duplicate groups have size > 1: 119 groups of size 2 and 8 groups of size 3 (262 rows total);
- 2,169 groups are singletons;
- the frozen split has **zero groups crossing partitions** (`group_id_near_0.9`), so no near-duplicate group leaks across train/calibration/test.

Existing figures: `reports/figures/duplicate_group_sizes_ast_candidate.png` and `reports/figures/leakage_ast_gate_rules.png`.

## 8. Preliminary models in the PDF vs final frozen model

The PDF lists an early exploratory comparison of untuned models on numeric features (e.g., “all number columns” around ROC-AUC 0.86, adding category around 0.88). Those numbers come from an exploratory EDA notebook/run and are **not** the final frozen protocol: the final project uses group-disjoint splits, a locked 18-feature Configuration C, nested grouped CV model selection, and a frozen test set evaluated only after lock.

Authoritative final training grouped-CV results (from `results/comparison/model_comparison.csv`) are:

- Logistic Regression C: mean AP 0.670017, mean ROC-AUC 0.829081;
- Random Forest C: mean AP 0.682078, mean ROC-AUC 0.834609;
- LightGBM C: mean AP 0.685749, mean ROC-AUC 0.831904 — selected with only a marginal AP advantage; no claim of clear superiority.

Locked-test descriptive results and calibration/CRC details are in `reports/FINAL_PROJECT_REPORT.md` and `reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`.

## 9. EDA takeaways carried into ToolGuard

1. **Stratify/group splits by `group_id_near_0.9`** — already enforced and frozen.
2. **Treat uncertainty features as primary risk signals**, but calibrate and threshold them; do not interpret them as perfect.
3. **Check category-specific behavior** — Java/JavaScript are harder; sparse categories are suppressed in diagnostics.
4. **Validate exact structural error features** — missing/invalid names or arguments are strong failure indicators, but cover only a minority of failures.
5. **Report class imbalance honestly** (24.4% failures) and use precision-recall/AP alongside ROC-AUC.
6. **Do not redistribute raw benchmark content** without licensing review.

## 10. Source references

- Preserved PDF: `docs/references/EDA_Original_Report.pdf` (SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`)
- Extracted PDF text: `docs/references/EDA_Extracted_Text.txt`
- Frozen cohort: `data/processed/phase2_official_ast_v1.csv`
- Existing EDA figures: `reports/figures/`
- Data card: `DATA_CARD.md`
- Frozen final report: `reports/FINAL_PROJECT_REPORT.md`
