# Dataset Audit Report — BFCL V5.2 Qwen2.5-3B-Instruct

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in SLM Agents  
**Phase:** 1 — dataset audit, validation and readiness assessment (no model training)  
**Audit completed (UTC):** 2026-12-29T07:39:31Z  
**Final readiness status:** `B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED`

> **Scope guardrails honored:** No model was trained; no Logistic Regression/Random Forest/LightGBM was fit; no Platt/isotonic calibration or CRC was implemented; Qwen was not run or changed; originals under `data/raw/` were not overwritten or deleted; no labels were fabricated; missing labels were not treated as correct; ground truth/IDs/raw response text were not used as ML features. All corrections are new versioned audit artifacts and flags.

## 1. Executive summary

- The supplied master has **3,975 rows × 54 columns**, **3,975 unique IDs**, and **0 duplicate/missing IDs**. All **47** inspected files were read without modification; all 26 ZIP members match loose copies by SHA-256; **5/5 exports** (JSON, JSONL, Parquet, XLSX, XLSX patches) are semantically consistent with the master CSV (raw differences are null spellings and ~10-decimal float rounding).
- Labels are defined for **3,592** rows and missing for **383**: **2,500 AST** rows (2,450 official checker labels + 50 integrity-guard labels), **1,092 relevance** labels + 43 missing incomplete outputs, **240 EXECUTION** pending, and **100 SQL** pending. No pending label fields are populated.
- Official AST checker re-validation ran on all **2,500 AST rows with 0 exceptions**; it finds **1 label discrepancy** (`simple_363`: existing loss=1, checker valid=1). **15 of 50** integrity-guard rows have partial parsed calls passing the checker. Relevance labels follow a research presence rule (100% rule match), not an official semantic relevance checker.
- Parser audit: dataset **4,431** decoded calls vs independent **4,430**; **1** row differs in parsed calls (`live_irrelevance_67-2-55`, fenced JSON without any `<tool_call>` tag) and **1** row differs in malformed/parse-complete flags (`live_irrelevance_31-2-19`). `parse_complete==0` is exactly equivalent to `malformed_tool_blocks>0` (**150 rows**, including all 50 AST guard rows).
- Features: **23** supplied numeric features pass semantic bounds; structural missingness affects **841** rows (exactly 800 zero-call rows + 41 calls with no schema match). On the AST candidate, only **6** rows are missing schema/cosine features and all 6 have loss=1. **24** deterministic gate rules across AST scopes have 100% loss=1 precision; **14** feature pairs have |r| ≥ 0.7 (**4** ≥ 0.9).
- Leakage: **31** non-feature columns (IDs, raw text, schemas, ground truth, labels, metadata) are forbidden from X and overlap with the 23 features in **0** columns. However, several supplied features are parser/rubric proxies or structural-missingness leaks; relevance labels are a deterministic function of `num_pred_calls` (AUC **0.9875**). Full-feature performance must not be presented as deployable performance.
- Duplicate prompts: the AST candidate has **118** exact normalized-question duplicate groups (**240 rows**) and **2,329** near-duplicate groups at TF-IDF cosine ≥ 0.90 (**128 groups >1**, **264 rows**, max size 3); all **118** exact groups differ in offered tool lists. A grouped split by `group_id_near_0.9` is required; **no split was executed in Phase 1**.
- Primary AST candidate built: **2,465 rows** (`AST & syntax_valid==1`) with **627 positives / 1838 negatives** (prevalence **0.2544**), containing 23 features + `y_loss` + 6 grouping/stratification metadata columns, no IDs/raw text/ground-truth/label columns, and 0 separation violations. Crosswalk is separate.
- Manual audit sample generated deterministically (`random_state=42`): **100** rows = **85 AST + 15 relevance**, with 5 forced priority cases; all human-review columns are blank and no manual results were fabricated.
- Issues register: **38** issue records (**severity:** {'medium': 14, 'high': 10, 'low': 8, 'critical': 3, 'info': 3}); **17** require human verification, **12** have automated-safe documentation/flag corrections. **Automated tests: PASS** — Command `C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe -m pytest -q` exited with code **0** in 6.81s; summary: `10 passed in 3.30s` (passed=10, failed=0, errors=0, skipped=0). Full output: `results/pytest_results.txt`.

**Readiness decision:** `B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED`. The dataset is structurally consistent and largely labeled, but it is not yet ready for ML training or conformal risk-control claims because human label adjudication (especially `simple_363`, guard policy, untagged false call, incomplete relevance rows), feature-leakage ablations, and grouped split creation remain unresolved.

## 2. Dataset statistics (actual numbers)

### 2.1 Evaluation-type and label-status counts

| evaluation_type | rows |
|---|---|
| AST | 2500 |
| RELEVANCE | 1135 |
| EXECUTION | 240 |
| SQL | 100 |

| label_status | rows | label_method |
|---|---|---|
| official_ast_label | 2450 | official_bfcl_v3_ast_checker |
| bfcl_relevance_rule_label | 1092 | bfcl_v3_compatible_relevance_presence_rule |
| needs_execution_evaluator | 240 | pending_bfcl_execution_evaluator |
| needs_sql_evaluator | 100 | pending_sql_equivalence_evaluator |
| ast_output_integrity_failure | 50 | official_bfcl_v3_ast_plus_output_integrity_guard |
| relevance_output_incomplete | 43 | bfcl_v3_compatible_relevance_presence_rule |

Defined loss rows: **3,592**; missing loss rows: **383**. AST candidate (`evaluation_type==AST & syntax_valid==1`) = **2,465** rows: **627** loss=1, **1838** loss=0.

### 2.2 AST category composition and outcomes

| category_short | loss_1_incorrect | loss_0_correct | rows |
|---|---|---|---|
| live_multiple | 311 | 741 | 1052 |
| simple | 21 | 379 | 400 |
| live_simple | 82 | 176 | 258 |
| parallel_multiple | 53 | 147 | 200 |
| parallel | 51 | 149 | 200 |
| multiple | 18 | 182 | 200 |
| java | 71 | 29 | 100 |
| javascript | 36 | 14 | 50 |
| live_parallel_multiple | 12 | 12 | 24 |
| live_parallel | 7 | 9 | 16 |

AST total: 2,500 rows = 2,450 `official_ast_label` + 50 `ast_output_integrity_failure`. The official checker found 1,838 correct and 612 incorrect; all 50 guard rows are loss=1. The AST candidate contains 2,432 official-label rows + 33 guard rows (the other 17 guard rows have `syntax_valid==0` and are excluded by the candidate filter).

### 2.3 Relevance breakdown

| Task type | Rows | Defined labels | Correct (loss=0) | Incorrect (loss=1) | Missing label |
|---|---:|---:|---:|---:|---:|
| abstain (`irrelevance`, `live_irrelevance`) | 1118 | 1075 | 705 | 370 | 43 |
| call_any (`live_relevance`) | 17 | 17 | 15 | 2 | 0 |
| **Total RELEVANCE** | **1135** | **1092** | **720** | **372** | **43** |

## 3. Answers to the 15 required audit questions

### Q1. What files were supplied, and are they internally consistent?

**Answer:** **47** files were inspected under `data/raw/BFCL_ML_Project_V5_2/`: 27 non-checker files plus 20 official checker source snapshot files. The supplied ZIP contains 26 members that match loose copies by SHA-256. The master CSV is **3,975 × 54** with **3,975 unique IDs**; all 8 Excel patches reassemble to 3,975 rows matching the master exactly. JSON/JSONL/Parquet/XLSX differ only in representation (null spellings, ~10-decimal JSON rounding; max float diff **5.00e-11**), with **0 semantic mismatches**. Derived subsets and prepared source/cosine files are subsets/values consistent with the master.

| Export | Rows | Missing IDs | Extra IDs | Dup IDs | Raw mismatch cells | Semantic mismatch cells | Max float diff | Semantically consistent |
|---|---|---|---|---|---|---|---|---|
| json | 3975 | 0 | 0 | 0 | 33294 | 0 | 5.00e-11 | True |
| jsonl | 3975 | 0 | 0 | 0 | 33849 | 0 | 5.00e-11 | True |
| parquet | 3975 | 0 | 0 | 0 | 15780 | 0 | 8.88e-16 | True |
| xlsx | 3975 | 0 | 0 | 0 | 16060 | 0 | 1.78e-15 | True |
| xlsx_patches_combined | 3975 | 0 | 0 | 0 | 16060 | 0 | 1.78e-15 | True |

Additional integrity findings: `inference_progress.jsonl` has 3,975 rows and 53 columns; it lacks `query_tool_cosine`, has 26,214 raw representation differences, and has **0 semantic mismatches on common columns** (flagged `INT-PROGRESS`). Upstream source audit documents 1 duplicate-ID collision (`live_relevance_3-3-0`, one copy kept in master) and 5 excluded source rows (absent from master). Upstream BFCL source JSON files were not supplied, so external source reproduction is unverified and recorded as `SRC-003`; the supplied `quality_report_v5_2.json` matches recomputed totals (13/13 checks).

### Q2. What are the actual dataset counts, categories, and missing labels?

**Answer:** 3,975 rows across 4 evaluation types and 18 benchmark categories: **2,500 AST**, **1,135 relevance**, **240 EXECUTION**, **100 SQL**. Label status: 2,450 official AST labels (1,838 correct, 612 incorrect), 50 AST integrity-guard labels (all loss=1), 1,092 relevance rule labels (720 correct, 372 incorrect), 43 relevance output-incomplete rows with no label, 240 execution-pending rows and 100 SQL-pending rows. **3,592** rows have defined loss; **383** have missing loss. Every row has `status='ok'` and `error` is null; the supplied inference-errors file is header-only (0 rows). Pending EXECUTION (240), SQL (100), and incomplete relevance (43) rows contain **0** non-null supervised label fields (`label_correct`, `loss`, etc.).

### Q3. Are the AST labels valid under the supplied official BFCL V3 AST checker?

**Answer:** The supplied official checker (checker commit `cd9429c`; dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`) was re-run on all **2,500 AST rows** with **0 exceptions**. For the **2,450 official-label rows**, **2,449 agree** with existing `label_correct`; **1 discrepancy** exists: `simple_363` (existing `label_correct=0` / `loss=1`; checker returns `valid=1`). Root cause: the schema function is `restaurant_search.find_closest`, while the ground-truth key is `find_closest`; the existing wrapper added `function_name_or_call_count_mismatch` without `ast_error_type`/`ast_errors_json`. This row requires human adjudication and was not silently changed. Separately, **50 AST rows** are labelled loss=1 by a research-defined output-integrity guard, not by the official checker; **15 of those 50** have partial parsed calls that pass the official checker in isolation.

Internal consistency: **1** row-level rule violation in 3,975 rows (`simple_363`); all 3,592 defined rows satisfy `label_correct = 1 - loss`; all 1,092 defined relevance labels satisfy the documented presence rule (0 mismatches).

### Q4. How are relevance/irrelevance labels defined, and are they internally consistent?

**Answer:** Relevance labels use the supplied **BFCL-v3-compatible presence rule** (`bfcl_v3_compatible_relevance_presence_rule`), not an official semantic relevance checker: for `task_type=='abstain'` (`irrelevance`, `live_irrelevance`), `label_correct=1` iff `num_pred_calls==0`; for `task_type=='call_any'` (`live_relevance`), `label_correct=1` iff `num_pred_calls>0`. The rule matches **1,092/1,092** defined labels: 705 abstain correct + 370 abstain incorrect, and 15 call_any correct + 2 call_any incorrect. **43** relevance rows (`label_status=relevance_output_incomplete`) have no label and are not treated as correct. Because labels are a deterministic function of parser call presence, these features (e.g., `num_pred_calls`) cannot be used to predict relevance; pooled `num_pred_calls` AUC is **0.9875**. The fenced-JSON row `live_irrelevance_67-2-55` is labelled loss=1 under the rule but requires manual review because raw output has no `<tool_call>` tag.

### Q5. How many labels are pending or missing, and were any labels fabricated?

**Answer:** **383** rows have missing loss: **240 EXECUTION** (`needs_execution_evaluator`), **100 SQL** (`needs_sql_evaluator`), and **43 relevance** (`relevance_output_incomplete`). **No labels were fabricated:** pending/incomplete rows have 0 non-null values in `label_name_ok`, `label_args_ok`, `label_correct`, `loss`, `loss_name_only`; no manual review outcomes were invented, and the manual sample's 15 human-review columns are blank. EXECUTION and SQL require real evaluators (execution harness / SQL equivalence) before they can enter supervised training or evaluation.

### Q6. How robust is the parser, and which parser edge cases were found?

**Answer:** Independent `<tool_call>` parsing found **4,430** decoded calls vs dataset **4,431**; **3,974/3,975** rows have identical parsed calls. The single parsed-call mismatch is `live_irrelevance_67-2-55` (fenced JSON example with no `<tool_call>` tag parsed as a call, `dataset num_pred_calls=1` vs independent `0`). One additional flag-only mismatch is `live_irrelevance_31-2-19` (dataset `parse_complete=0`/malformed while independent finds no tool block). Thus **2 rows** have any parser flag mismatch.

Other parser findings: **55 blocks in 55 rows** have unclosed `<tool_call>`; **1 row** has a stray closing tag; **102 rows / 136 blocks** have malformed JSON; **6 rows / 15 blocks** contain non-call JSON envelopes; **10 rows** contain code fences without any `<tool_call>` tag (1 parsed as a call); **46 rows** contain a hallucinated role continuation (67 contain any `<|im_start|>`); **14 rows** hit max tokens (AST 5, RELEVANCE 8, EXECUTION 1); **31 rows / 33 calls** have literal empty `{}` arguments; **1 row** (`live_multiple_1014-243-0`) uses the undocumented `parameters` alias. `parse_complete==0` is exactly equivalent to `malformed_tool_blocks>0` on **150 rows** (AST 50, RELEVANCE 41, EXECUTION 32, SQL 27); independent malformed rows = 149. Because this duplicate flag exactly matches all 50 AST guard positives, it is a deterministic label proxy (`PAR-REDUNDANT-001`).

### Q7. Which label/parser/integrity cases require human review?

| Priority case / group | Role in audit | Required human action |
|---|---|---|
| `simple_363` | AST official label=0, checker valid=1; schema `restaurant_search.find_closest` vs ground-truth key `find_closest`; wrapper added mismatch without error metadata. | Adjudicate authoritative label; record evidence; do not silently change raw data. |
| 50 AST guard rows (`ast_output_integrity_failure`) | Research-defined loss=1 due to output-integrity guard; 15/50 partial parsed calls pass official AST checker; 33 guard rows are in the 2,465 candidate. | Decide primary target policy: keep guard rows vs official-only subset; review sampled guard rows. |
| `live_irrelevance_67-2-55` | Fenced illustrative JSON with no `<tool_call>` tag parsed as one call -> relevance loss=1 under presence rule. | Decide parser false positive / label correction and update parser contract or label policy. |
| `live_irrelevance_368-81-29`, `live_irrelevance_386-81-47` | Relevance `output_incomplete` (missing label) despite dataset `parse_complete=1`; first has `hit_max_tokens=1`, second has hallucinated `<\|im_start\|>user` continuation. | Review completeness; keep label missing unless documented policy justifies a defined label. |
| `live_multiple_1014-243-0`, `live_irrelevance_257-56-0` | Undocumented `parameters` alias accepted by parser; stale/stray `</tool_call>` tag; both in manual sample / parser audit. | Confirm whether parser leniency is intentional and whether labels remain valid. |
| Source provenance (`live_relevance_3-3-0`, 5 excluded rows, upstream JSON missing) | Upstream duplicate ID collision (one row kept); 5 source rows excluded before master; upstream BFCL source JSON not supplied. | Confirm exclusion/collision decisions against upstream BFCL if external claims require it; keep audit trail. |

Full issue register: `results/issue_register.csv` (also mirrored at `data/processed/issue_register.csv`). The 100-row manual sample includes all 5 forced priority IDs and representative guard/relevance rows; see `reports/MANUAL_AUDIT_GUIDE.md`.

### Q8. Are the 23 candidate features valid, and what missingness/outliers exist?

**Answer:** Yes at the basic validity level: **23/23** features are numeric/binary and pass semantic bounds (no infinities; fractions in [0,1]; log-probabilities ≤ 0; counts ≥ 0). **14/23** are complete overall; **9** have missingness (table below). On the AST candidate (n=2,465), **20/23** are complete; only `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine` are missing, for the same **6 rows**, all with `name_in_schema_frac==0` and **all loss=1**.

| feature | family | n_missing | missing_pct | ast_candidate_missing | ast_pearson_with_loss | semantic_bounds_ok | leakage_risk | in_reduced_feature_set |
|---|---|---|---|---|---|---|---|---|
| name_mean_log_prob | uncertainty | 795 | 20.00% | 0 | -0.096 | True | medium | True |
| args_mean_log_prob | uncertainty | 795 | 20.00% | 0 | -0.404 | True | medium | True |
| name_in_schema_frac | schema_alignment | 800 | 20.13% | 0 | -0.117 | True | high | True |
| required_coverage | schema_alignment | 800 | 20.13% | 0 | -0.122 | True | high | True |
| unknown_param_frac | schema_alignment | 800 | 20.13% | 0 | 0.183 | True | high | True |
| arg_grounding_frac | schema_alignment | 800 | 20.13% | 0 | -0.234 | True | medium | True |
| schema_complexity | task_context | 841 | 21.16% | 6 | 0.058 | True | medium | True |
| argument_count_ratio | parser_output | 841 | 21.16% | 6 | 0.035 | True | high | True |
| query_tool_cosine | similarity | 841 | 21.16% | 6 | -0.100 | True | medium | True |

Structural missingness: **841** rows are missing `query_tool_cosine`, `schema_complexity`, and `argument_count_ratio` = exactly **800** rows with `num_pred_calls==0` plus **41** rows with calls that match no tool schema (`missing iff num_pred_calls==0 OR name_in_schema_frac==0` is **True**). Among all 2,500 AST rows, loss rate is **1.000** when `query_tool_cosine` is missing vs **0.2525** when present. `name_mean_log_prob`/`args_mean_log_prob` are missing for 795 zero-call rows; 5 zero-call rows carry near-zero (±<1e-4) artifact values (`FEAT-EMPTY-001`). No values were imputed, clipped, or dropped. Outliers are retained: top IQR outlier counts are `num_pred_calls` 1,381 (34.7%), `syntax_valid` 800 (20.1%), `mean_entropy` 761 (19.1%), `mean_log_prob` 756 (19.0%), `mean_margin` 751 (18.9%). **14** feature pairs have |Pearson r| ≥ 0.7; **4** ≥ 0.9 (max |r| = 0.991 for `name_in_schema_frac` vs `required_coverage`).

![AST feature missingness](figures/feature_missingness_ast.png)

![AST feature-target correlation](figures/feature_target_correlation_ast.png)

### Q9. Is there feature/label leakage, and which feature sets are safe?

**Answer:** Direct column leakage is blocked: all 54 master columns are classified; the **23** candidate features are disjoint from the **31** forbidden columns (IDs, metadata, raw text, tool schemas, ground truth, raw/parsed responses, 10 label/provenance columns; overlap = **0**). The candidate file was schema-validated for target separation (**0 violations**). However, **leakage risk remains inside the 23 supplied features**: (a) **24** deterministic gate rules across AST scopes (100% loss=1 precision, zero loss=0 rows); e.g., `parse_complete==0` and `malformed_tool_blocks>0` are the 50 guard rows, `name_in_schema_frac==0` is 6/6 loss=1, `query_tool_cosine` missing is 41/41 loss=1; (b) schema alignment features `required_coverage != 1`, `unknown_param_frac > 0`, `argument_count_ratio > 1` mirror the AST rubric; (c) structural missingness is determined by model output/schema matching; (d) relevance label is a deterministic function of parser call presence.

Recommended feature sets: **full 23** = audit/diagnostic only; **reduced 18** = excludes the 5 parser-integrity indicators (`syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`) but still contains rubric/availability proxies; **pre-generation (supplied data: 2)** = `prompt_token_len`, `num_available_tools` (category metadata only for grouping/stratification; `schema_complexity` must be recomputed from tools before output if used pre-generation); **post-generation label-free** = pre-generation + uncertainty/length features (`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `gen_token_len`) with explicit handling of call-span features. No model should be presented as deployment-ready using the full 23 or rubric proxies.

![AST deterministic leakage gate rules](figures/leakage_ast_gate_rules.png)

### Q10. Are there duplicate or near-duplicate prompts, and how must splits be constructed?

**Answer:** Yes. Master normalized user-question text has **3,727** unique prompts for 3,975 rows (**248** duplicate extra rows; 230 exact-JSON duplicate extras). AST candidate has **2,343** unique normalized prompts for 2,465 rows (**122** duplicate extra rows; **118** groups >1, **240** rows, max group size 3). All **118** duplicate groups differ in `tools_json`; **57** differ in `ground_truth_json`; **99** span multiple categories; **11** have mixed loss labels; **0** exact groups are split across near-duplicate components. Across the full master, **21** normalized groups (**51** rows) span `AST|RELEVANCE`. Near-duplicate TF-IDF analysis (word 1-2 grams, normalized question) gives:

| Cosine threshold | Pairs >= threshold | Groups | Groups >1 | Rows in groups >1 | Max group size |
|---|---|---|---|---|---|
| 0.99 | 132.0 | 2338.0 | 122.0 | 249.0 | 3.0 |
| 0.95 | 133.0 | 2337.0 | 123.0 | 251.0 | 3.0 |
| 0.9 | 143.0 | 2329.0 | 128.0 | 264.0 | 3.0 |
| 0.85 | 147.0 | 2327.0 | 129.0 | 267.0 | 3.0 |

**Split requirement:** use `group_id_near_0.9` (conservative; includes exact duplicates) for a deterministic grouped split (`random_state=42`, proposed 50/25/25 by rows, whole groups, approximate stratification by `category_short` and `y_loss`). **No split was executed in Phase 1.** A random row split would leak near-identical prompts across train/validation/test and invalidate conformal coverage estimates. Full row-level group assignments: `data/processed/question_duplicate_groups.csv`; candidate assignments in `data/processed/primary_ast_dataset_candidate_crosswalk.csv`.

![AST candidate duplicate group sizes](figures/duplicate_group_sizes_ast_candidate.png)

### Q11. What is the proposed primary AST dataset candidate, and what was excluded?

**Answer:** The candidate file `data/processed/primary_ast_dataset_candidate.csv` contains **2,465 rows** from the filter `evaluation_type == 'AST' AND syntax_valid == 1`: **1838** loss=0 and **627** loss=1 (prevalence **0.254361**). It includes **2,432** official-label rows and **33** integrity-guard rows; **35** AST rows with `syntax_valid==0` are excluded (all 35 have loss=1). The strict official-only candidate before resolving the disputed row has **2,432** rows; after removing `simple_363` it has **2,431** clean official rows. The guard-inclusion decision belongs to human review, so the primary candidate retains all 2,465 syntax-valid AST rows with explicit provenance in the separate crosswalk.

Columns are **23 numeric features + `y_loss` + 6 metadata columns** (`category_short`, `group_id`, `group_id_exact`, `group_id_near_0.9`, `group_size_exact`, `group_size_near_0.9`) = **30 columns**. There are **no** IDs, raw prompts/responses, tool schemas, ground truth, label text, or label components in the candidate; the separate crosswalk `primary_ast_dataset_candidate_crosswalk.csv` maps row index to source ID, label status/outcome, group IDs, and flag columns for traceability. Feature-target separation violations: **0**; candidate SHA-256: `adee0eb906bad90b4f621141be523ef2ab13a4852de5671d6b519fb9e9049545`.

Important caveat: the primary candidate keeps all 23 supplied features for audit convenience. `syntax_valid` is constant 1 in this file; parser-integrity indicators and rubric proxies remain present and must be excluded in reduced/pre-generation/deployable ablations per the leakage report. The file is a candidate, not a declaration that all features are deployment-safe.

### Q12. What manual audit sample was generated, and is it deterministic?

**Answer:** `data/processed/manual_label_audit_100.csv` contains **100 rows** sampled deterministically with seed `random_state=42` (`numpy.random.default_rng(42)`): **85 AST** + **15 relevance**. Stratification: 35 AST official correct, 38 AST official incorrect, 12 AST integrity-guard (4 with partial calls passing the official checker + 8 other), 4 relevance abstain correct, 4 abstain incorrect, 2 call_any correct, 2 call_any incorrect, 3 relevance output-incomplete. Five known critical cases are forced: `simple_363`, `live_multiple_1014-243-0`, `live_irrelevance_67-2-55`, `live_irrelevance_368-81-29`, `live_irrelevance_386-81-47`. All **15 human-review columns** are blank (`reviewer_id`, `review_date`, `review_status`, `question_understandable_complete`, `tools_sufficient_valid_schema`, `response_truncated_or_malformed`, `parsed_calls_correct`, `current_label_verified`, `recommended_label_correct`, `recommended_loss`, `error_category`, `confidence_1_to_5`, `requires_senior_adjudication`, `reviewer_notes`, `evidence_for_correction`). Sample SHA-256: `be0d628eff31f2fd7e8fc2aac94f9be36de4e4f3238cbaf60eb05b389b21afbe`. Completion instructions and protocol: `reports/MANUAL_AUDIT_GUIDE.md`.

| Sampling stratum | Sampled | Human fields |
|---|---:|---|
| AST_guard_checker_valid_parsed | 4 | blank |
| AST_guard_other | 8 | blank |
| AST_official_correct | 35 | blank |
| AST_official_incorrect | 38 | blank |
| RELEVANCE_abstain_correct | 4 | blank |
| RELEVANCE_abstain_incorrect | 4 | blank |
| RELEVANCE_call_any_correct | 2 | blank |
| RELEVANCE_call_any_incorrect | 2 | blank |
| RELEVANCE_output_incomplete | 3 | blank |

No manual review results exist yet; this audit does not claim all labels are correct. The sample is focused (n=100) and cannot by itself establish label accuracy for all 3,975 rows.

### Q13. What issues were found, and which require human review vs automated-safe correction?

**Answer:** **38** issue records were logged across 5 stages (integrity 5, label 7, parser 9, feature 8, leakage 9); severity counts: **{'medium': 14, 'high': 10, 'low': 8, 'critical': 3, 'info': 3}**. **17** issues require manual verification and **12** have automated-safe corrections (documentation, flags, schema artifacts, versioned outputs — never edits to originals or invented labels). Issue records include sample ID, category, problem, why it matters, recommended correction, automated-safe flag, manual-review flag, severity, evidence, and source; every required field is populated. See `results/issue_register.csv`.

| stage | severity | issues |
|---|---|---|
| integrity | medium | 3 |
| integrity | low | 2 |
| label | high | 2 |
| label | medium | 5 |
| parser | high | 2 |
| parser | medium | 3 |
| parser | low | 4 |
| feature | critical | 1 |
| feature | high | 1 |
| feature | medium | 2 |
| feature | low | 2 |
| feature | info | 2 |
| leakage | critical | 2 |
| leakage | high | 5 |
| leakage | medium | 1 |
| leakage | info | 1 |

Issues requiring human review (IDs and categories; full details in the issue register):

| issue_id | sample_id | category | severity | recommended_correction |
|---|---|---|---|---|
| FEAT-TARGET-PROXY-001 | ALL | feature/label_proxy | critical | Keep all columns in the master audit file, but define a pre-generation-safe feature set and a post-generation-but-label-independent feature set. Run full vs reduced model |
| FEAT-MISS-001 | ALL | feature/structural_missingness | high | Preserve NaN; explicitly model/document missingness. Run reduced-feature and ablation experiments; never impute with zero as the only analysis. Report metrics on rows wit |
| LBL-AST-DISC-simple_363 | simple_363 | label/ast_checker_discrepancy | high | Manually verify simple_363. The ground-truth key is 'find_closest' while the tool schema name is 'restaurant_search.find_closest'; the official checker (which checks the |
| LBL-REL-UNTAG-live_irrelevance_67-2-55 | live_irrelevance_67-2-55 | label/relevance_parser_false_call | high | Manually review raw_response. A strict parser should not extract fenced JSON outside explicit tool-call tags; if confirmed, record a versioned label correction (label_cor |
| LEAK-PARSER-001 | ALL AST rows | leakage/one_sided_deterministic_label_gates | high | Report observations with and without these gates; exclude the 5 parser-integrity indicators in the reduced set; do not interpret gate-driven accuracy as generalizable unc |
| LEAK-RUBRIC-001 | ALL AST rows | leakage/rubric_proxy_features | high | Keep as diagnostic audit features; define separate feature sets and perform ablation. Never present models using rubric proxies as deployable pre-execution risk predictor |
| PAR-UNTAG-live_irrelevance_67-2-55 | live_irrelevance_67-2-55 | parser/fenced_json_false_call | high | Manually review raw_response. If confirmed as illustrative JSON, apply a versioned label correction (label_correct=1, loss=0) or define strict <tool_call>-only parsing; d |
| INT-PROGRESS | ALL | integrity/inference-log | medium | Investigate differing rows before using progress log as evidence. |
| LBL-AST-GUARD-001 | 50 rows (e.g. java_36, java_50, java_82, java_83, javascript_19, javas | label/ast_integrity_guard | medium | Keep them flagged as ast_output_integrity_failure; run the primary AST experiment both with and without these 50 rows, and report both. Note 15 of them have partial parse |
| PAR-CONT-001 | exec_multiple_7, exec_parallel_22, exec_parallel_37, exec_parallel_mul | parser/hallucinated_conversation_continuation | medium | Manually review truncated/continuation rows; define a generation-integrity flag independent of tool-call JSON validity and report affected counts. |
| PAR-STRAY-CLOSE-001 | live_irrelevance_257-56-0 | parser/stray_closing_tag | medium | Review these rows under the malformed-output policy; document whether stray closing tags should count as parse failures. |
| SRC-001 | live_relevance_3-3-0 | source/duplicate-id-collision | medium | Keep the audit CSV with the repository; cite it in the paper. Consider evaluating the skipped question as an extra test item only after deciding the official BFCL convent |
| SRC-002 | live_irrelevance_120-9-0,live_irrelevance_121-9-1,live_irrelevance_122 | source/excluded-rows | medium | Retain source_excluded_rows_audit.csv; cite exclusion counts and reasons in the data statement; do not re-add excluded rows without upstream verification. |
| FEAT-EMPTY-001 | irrelevance_43, live_irrelevance_152-16-1, live_irrelevance_310-76-8, | feature/empty_call_logprob_artifact | low | Flag these 5 rows and verify feature extraction for zero-call responses; consider setting call-level aggregate features to NaN when num_pred_calls==0 in a versioned featu |
| PAR-ALIAS-001 | live_multiple_1014-243-0 | parser/undocumented_alias | low | Document the alias explicitly in the parse specification, or re-score under strict parsing as a sensitivity check. |
| PAR-NONCALL-001 | exec_multiple_7, exec_parallel_40, exec_parallel_multiple_14, parallel | parser/non_call_payload | low | Retain flagged rows; inspect whether the non-call block follows an otherwise valid call. Report sensitivity excluding them. |
| SRC-003 | ALL | source/upstream-reproducibility | low | Record the pinned BFCL revision f087fb14f26dd1829604c83abc0ceaec62269fd8 and verify prepared_source against a fresh checkout before publication (network/GPU not needed, j |

Key automated-safe corrections implemented in this audit: (1) all original files left untouched; (2) row-level integrity, label, parser, feature, duplicate and leakage audit artifacts written as new files; (3) candidate table built with explicit separation of `y_loss` and grouping metadata, plus crosswalk; (4) canonical `group_id_near_0.9`/`group_id_exact` columns and grouped-split proposal documented; (5) missingness and guard/relevance issues explicitly flagged rather than silently imputed/dropped; (6) manual sample generated with blank human columns; (7) Excel summary, manifests, reports, and reproducible pytest suite. No automated label flips were applied; `simple_363` remains loss=1 in master/candidate with a discrepancy flag in audit artifacts.

### Q14. What automated tests were run, and did they pass?

**Answer:** Command `C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe -m pytest -q` exited with code **0** in 6.81s; summary: `10 passed in 3.30s` (passed=10, failed=0, errors=0, skipped=0). Full output: `results/pytest_results.txt`.

**Test status: PASS.** The suite in `tests/test_dataset_audit.py` covers 10 required areas: required files/schemas, ID uniqueness/master integrity, export consistency, AST checker re-validation and label consistency/pending labels, parser robustness, feature bounds/missingness, no feature-target/forbidden-column leakage, manual sample determinism/stratification/blank human fields, candidate target separation/grouping, and original-file immutability/no fabricated labels. Test output is saved to `results/pytest_results.txt` and summarized in `results/dataset_quality_summary.xlsx` (`Test_Results` sheet) and `results/dataset_audit_manifest.json`.

### Q15. Is the dataset ready for ML training, and what are the exact Phase 2 next actions?

**Answer:** **`B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED`**. It is not yet in `A READY FOR ML TRAINING`: the label and split decisions below are blocking, even though structural integrity is strong. Exact Phase 2 actions (also in `reports/NEXT_STEPS.md`):

1. **Human adjudication (blocking):** complete the 100-row manual sample; resolve `simple_363`; decide guard-row policy for the 50 guard labels (33 in candidate); resolve `live_irrelevance_67-2-55` and the 2 incomplete relevance rows; review alias/stray-tag edge cases; write a versioned correction register without editing `data/raw/`.
2. **Freeze label definitions:** choose primary AST target (official-only clean 2,431 after `simple_363` resolution vs official-only 2,432 vs guard-included 2,465) and document sensitivity runs; keep relevance separate and rule-based; keep EXECUTION 240 and SQL 100 pending until real evaluators exist.
3. **Freeze feature sets and ablations:** full 23 diagnostic; reduced 18; pre-generation 2 supplied features (plus recomputed schema features if desired); post-generation label-free; preserve NaN and fit any imputation inside folds only.
4. **Generate grouped split manifest:** assign whole `group_id_near_0.9` groups with `random_state=42` 50/25/25, zero group overlap across splits, report row/positive/category balance; keep validation/calibration/test separate and untouched.
5. **Only then run Phase 2 modeling and risk-control experiments:** baselines and ablation table on frozen sets; calibration diagnostics; conformal risk-control procedure pre-specified and evaluated on held-out groups; never present full-feature/rubric-proxy performance as deployment performance.
6. **Reproducibility and provenance:** validate SHA-256 manifest and pytest after each artifact change; document that upstream BFCL source JSON was not supplied; keep original files unchanged.

## 4. Most important discovered problems (priority order)

1. **Label conflict requiring adjudication:** `simple_363` official checker valid=1 vs existing loss=1; root cause ground-truth key mismatch; must not be silently changed.
2. **Research-defined AST guard labels:** 50 rows forced loss=1 by output-integrity guard, not official checker; 15/50 partial parsed calls pass official checker; 33 are inside the primary candidate; `parse_complete`/`malformed_tool_blocks` exactly encode this guard and are deterministic target proxies.
3. **Parser false call:** `live_irrelevance_67-2-55` parsed fenced illustrative JSON without any `<tool_call>` tag, flipping relevance label to loss=1; `live_irrelevance_31-2-19` is another parser-flag mismatch.
4. **Missing labels are real:** 240 EXECUTION + 100 SQL pending, plus 43 relevance incomplete; no evaluator exists for EXECUTION/SQL; none were treated as correct or fabricated.
5. **Feature/label leakage inside supplied features:** 24 deterministic gate rules (100% loss=1 precision) and rubric proxies; structural missingness of schema/cosine features is label-informative (missing cosine AST loss rate 1.000 vs 0.2525); relevance label is deterministic in `num_pred_calls` (AUC 0.9875).
6. **Prompt duplication:** 118 exact normalized-question duplicate groups (240 rows) in AST candidate, all with different tool lists, plus 128 near-duplicate groups (264 rows); random row splits would leak; no split was executed.
7. **Source/provenance limitations:** upstream BFCL source JSON not supplied (unverified), 1 duplicate-ID collision kept one copy, 5 upstream rows excluded; JSON/JSONL/Parquet raw representation differences are non-semantic but documented; progress log lacks `query_tool_cosine`.
8. **Feature quality notes:** 5 zero-call rows have near-zero artifact call-logprob values; 14 highly correlated feature pairs; 841 rows have structural schema/cosine missingness; no feature values were altered.

## 5. Artifact index and reproducibility

- **Scripts:** `src/dataset_inventory.py`, `src/dataset_integrity.py`, `src/label_validation.py`, `src/parser_audit.py`, `src/feature_audit.py`, `src/leakage_audit.py`, `src/manual_sampling.py`, `src/dataset_audit.py`, `src/audit_common.py`; tests: `tests/test_dataset_audit.py`.
- **Reports:** `reports/DATASET_AUDIT_REPORT.md` (this file), `reports/LABEL_QUALITY_REPORT.md`, `reports/FEATURE_QUALITY_REPORT.md`, `reports/DATA_LEAKAGE_REPORT.md`, `reports/MANUAL_AUDIT_GUIDE.md`, `reports/NEXT_STEPS.md`, plus stage summaries and figures under `reports/figures/`.
- **Data outputs:** `data/processed/primary_ast_dataset_candidate.csv`, `primary_ast_dataset_candidate_crosswalk.csv`, `primary_ast_dataset_candidate_manifest.json`, `manual_label_audit_100.csv`, `dataset_integrity_audit.csv`, `label_audit.csv`, `parser_audit.csv`, `question_duplicate_groups.csv`, `issue_register.csv`; interim audit artifacts under `data/interim/`.
- **Results:** `results/dataset_quality_summary.xlsx` (23 sheets), `results/dataset_audit_manifest.json` (inputs/scripts/outputs SHA-256, counts, tests, readiness decision), `results/dataset_inventory.json`, `results/feature_quality_report.csv`, `results/feature_summary.xlsx`, plus report mirrors.
- **Reproduce:** `$env:PYTHONIOENCODING="utf-8"; & "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" src\dataset_audit.py` (runs all stages, pytest, manifest); or orchestration with `--skip-tests` followed by `py -3.13 -m pytest -q`.

## 6. Final readiness decision

The evidence supports **not ready for unconditional training**: structural consistency and broad label coverage are good, but the specific corrections and human adjudication above are required first. The final decision is:

**B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED**
