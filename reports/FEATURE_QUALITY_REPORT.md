# Feature Quality Audit Report

Scope: 23 supplied numeric candidate features in `BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` (3,975 rows; AST candidate = 2,465 rows with `syntax_valid == 1`). No feature values were modified or imputed.

## 1. Headline findings

- Features audited: **23**; all are numeric/binary and pass semantic domain bounds (**23/23**).
- Complete features (0 missing overall): **14 of 23**.
- On the AST candidate (n=2,465), **20 of 23 features are complete**; only `schema_complexity`, `argument_count_ratio` and `query_tool_cosine` are missing, and only for **6 rows** — all 6 have `name_in_schema_frac == 0` and all 6 have `loss == 1`.
- Structural missingness: `query_tool_cosine`, `schema_complexity`, `argument_count_ratio` are missing for **841 rows** overall = **exactly** 800 rows with `num_pred_calls == 0` plus 41 rows with calls that match no tool schema (`name_in_schema_frac == 0`).
- AST loss rates around missingness: **1.000** when cosine is missing vs **0.253** when present (n=2,500 AST rows). Missingness is informative and tied to model output.
- Highly correlated pairs on AST candidate: **14** with |r| >= 0.7, **4** with |r| >= 0.9 — some are near-duplicate parser/target proxies.
- Critical leakage warning: `parse_complete` / `malformed_tool_blocks` are exactly the 50 AST integrity-guard failures, and `name_in_schema_frac` / `required_coverage` / `unknown_param_frac` / `argument_count_ratio` mirror AST rubric components. Full-feature model performance is **not** deployment performance. Use the 18-feature reduced set (excluding 5 parser-integrity flags) and pre-generation-only ablations.

## 2. Per-feature quality table

| Feature | Family | Type | Missing (all) | Missing % | AST cand missing | Mean | Median | P01 | P99 | Min | Max | Outliers IQR | Bounds OK | AST r(loss) | Leakage risk |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| prompt_token_len | length | int_count | 0 | 0.00 | 0 | 630.969 | 456.000 | 214.000 | 2377.300 | 173.000 | 6120.000 | 161 (4.0%) | True | 0.110 | low |
| gen_token_len | length | int_count | 0 | 0.00 | 0 | 68.476 | 44.000 | 18.740 | 435.040 | 7.000 | 1024.000 | 386 (9.7%) | True | 0.215 | medium |
| num_available_tools | task_context | int_count | 0 | 0.00 | 0 | 2.325 | 1.000 | 1.000 | 8.000 | 1.000 | 37.000 | 112 (2.8%) | True | 0.032 | low |
| num_pred_calls | parser_output | int_count | 0 | 0.00 | 0 | 1.115 | 1.000 | 0.000 | 4.260 | 0.000 | 19.000 | 1381 (34.7%) | True | 0.116 | medium |
| syntax_valid | parser_integrity | binary | 0 | 0.00 | 0 | 0.799 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 800 (20.1%) | True |  | high |
| tool_call_attempted | parser_integrity | binary | 0 | 0.00 | 0 | 0.817 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 727 (18.3%) | True |  | high |
| malformed_tool_blocks | parser_integrity | int_count | 0 | 0.00 | 0 | 0.052 | 0.000 | 0.000 | 1.000 | 0.000 | 9.000 | 150 (3.8%) | True | 0.152 | high |
| parse_complete | parser_integrity | binary | 0 | 0.00 | 0 | 0.962 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 150 (3.8%) | True | -0.199 | critical |
| hit_max_tokens | parser_integrity | binary | 0 | 0.00 | 0 | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 14 (0.4%) | True | 0.060 | medium |
| mean_log_prob | uncertainty | continuous | 0 | 0.00 | 0 | -0.069 | -0.007 | -0.469 | -0.000 | -0.625 | -0.000 | 756 (19.0%) | True | -0.379 | low |
| min_token_prob | uncertainty | continuous | 0 | 0.00 | 0 | 0.696 | 0.793 | 0.118 | 0.999 | 0.037 | 0.999 | 0 (0.0%) | True | -0.528 | low |
| mean_entropy | uncertainty | continuous | 0 | 0.00 | 0 | 0.150 | 0.017 | 0.001 | 1.043 | 0.000 | 1.561 | 761 (19.1%) | True | 0.382 | low |
| max_entropy | uncertainty | continuous | 0 | 0.00 | 0 | 0.933 | 0.549 | 0.015 | 4.600 | 0.011 | 7.231 | 80 (2.0%) | True | 0.494 | low |
| mean_margin | uncertainty | continuous | 0 | 0.00 | 0 | 0.922 | 0.989 | 0.534 | 1.000 | 0.442 | 1.000 | 751 (18.9%) | True | -0.414 | low |
| name_mean_log_prob | uncertainty | continuous | 795 | 20.00 | 0 | -0.006 | -0.000 | -0.186 | -0.000 | -0.913 | 0.000 | 582 (18.3%) | True | -0.096 | medium |
| args_mean_log_prob | uncertainty | continuous | 795 | 20.00 | 0 | -0.016 | -0.003 | -0.142 | -0.000 | -0.295 | -0.000 | 324 (10.2%) | True | -0.404 | medium |
| name_in_schema_frac | schema_alignment | continuous_fraction | 800 | 20.13 | 0 | 0.985 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 59 (1.9%) | True | -0.117 | high |
| required_coverage | schema_alignment | continuous_fraction | 800 | 20.13 | 0 | 0.982 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 75 (2.4%) | True | -0.122 | high |
| unknown_param_frac | schema_alignment | continuous_fraction | 800 | 20.13 | 0 | 0.018 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 89 (2.8%) | True | 0.183 | high |
| arg_grounding_frac | schema_alignment | continuous_fraction | 800 | 20.13 | 0 | 0.883 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 634 (20.0%) | True | -0.234 | medium |
| schema_complexity | task_context | continuous | 841 | 21.16 | 6 | 2.371 | 2.303 | 1.386 | 3.638 | 0.000 | 4.654 | 43 (1.4%) | True | 0.058 | medium |
| argument_count_ratio | parser_output | continuous | 841 | 21.16 | 6 | 0.865 | 1.000 | 0.050 | 1.000 | 0.000 | 2.000 | 198 (6.3%) | True | 0.035 | high |
| query_tool_cosine | similarity | continuous | 841 | 21.16 | 6 | 0.450 | 0.448 | 0.021 | 0.801 | -0.084 | 0.884 | 10 (0.3%) | True | -0.100 | medium |

Figures: `reports/figures/feature_missingness_ast.png`, `reports/figures/feature_target_correlation_ast.png`.

## 3. Missingness by evaluation type

| Feature | ALL (n=3975) | AST (n=2500) | AST cand (n=2465) | RELEVANCE (n=1135) | EXECUTION (n=240) | SQL (n=100) |
|---|---:|---:|---:|---:|---:|---:|
| name_mean_log_prob | 795 (20.00%) | 33 | 0 | 727 (64.05%) | 8 | 27 |
| args_mean_log_prob | 795 (20.00%) | 33 | 0 | 727 (64.05%) | 8 | 27 |
| name_in_schema_frac | 800 (20.13%) | 35 | 0 | 730 (64.32%) | 8 | 27 |
| required_coverage | 800 (20.13%) | 35 | 0 | 730 (64.32%) | 8 | 27 |
| unknown_param_frac | 800 (20.13%) | 35 | 0 | 730 (64.32%) | 8 | 27 |
| arg_grounding_frac | 800 (20.13%) | 35 | 0 | 730 (64.32%) | 8 | 27 |
| schema_complexity | 841 (21.16%) | 41 | 6 | 765 (67.40%) | 8 | 27 |
| argument_count_ratio | 841 (21.16%) | 41 | 6 | 765 (67.40%) | 8 | 27 |
| query_tool_cosine | 841 (21.16%) | 41 | 6 | 765 (67.40%) | 8 | 27 |

Complete features (no missingness in any evaluation type): `prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`

### Structural missingness evidence

- `query_tool_cosine` missing iff (`num_pred_calls == 0` OR `name_in_schema_frac == 0`): **True**; 
  missing with calls=41, of which calls AND name match=0.
- AST candidate missing schema/cosine rows: **6**, all with `name_in_schema_frac == 0`: **True**, all with `loss == 1`: **True**.
- Rows missing at least one of schema_complexity/argument_count_ratio/query_tool_cosine: **841** (full list in `feature_summary.xlsx` sheet `Structural_Missing_Rows`).
- `name_mean_log_prob` and `args_mean_log_prob`: missing for **795 rows**; every row with `num_pred_calls > 0` has values, and 5 zero-call rows carry near-zero values (|value| < 1e-4) that look like an empty-mask numerical artifact (flagged as FEAT-EMPTY-001); the remaining 795 zero-call rows are NaN. Missing values are retained.

## 4. Target association (descriptive)

Pearson and Spearman correlations with `loss` on the AST candidate (n=2,465; 2,459 complete for schema/cosine features):

| Feature | Pearson r | Spearman rho | Missingness-indicator r (AST n=2,500) | Reduced set? |
|---|---:|---:|---:|---|
| min_token_prob | -0.5284 | -0.4711 | nan | True |
| max_entropy | 0.4945 | 0.4883 | nan | True |
| mean_margin | -0.4144 | -0.4765 | nan | True |
| args_mean_log_prob | -0.4041 | -0.4152 | 0.1927 | True |
| mean_entropy | 0.3824 | 0.4937 | nan | True |
| mean_log_prob | -0.3791 | -0.4804 | nan | True |
| arg_grounding_frac | -0.2335 | -0.2361 | 0.1985 | True |
| gen_token_len | 0.2148 | 0.2102 | nan | True |
| parse_complete | -0.1994 | -0.1994 | nan | False |
| unknown_param_frac | 0.1832 | 0.2227 | 0.1985 | True |
| malformed_tool_blocks | 0.1524 | 0.1994 | nan | False |
| required_coverage | -0.1221 | -0.1468 | 0.1985 | True |
| name_in_schema_frac | -0.1166 | -0.1384 | 0.1985 | True |
| num_pred_calls | 0.1157 | 0.0666 | nan | True |
| prompt_token_len | 0.11 | 0.1154 | nan | True |
| query_tool_cosine | -0.0999 | -0.0996 | 0.2152 | True |
| name_mean_log_prob | -0.0964 | -0.1174 | 0.1927 | True |
| hit_max_tokens | 0.0598 | 0.0598 | nan | False |
| schema_complexity | 0.058 | 0.0462 | 0.2152 | True |
| argument_count_ratio | 0.0352 | 0.0193 | 0.2152 | True |
| num_available_tools | 0.0317 | 0.0342 | nan | True |
| syntax_valid | nan | nan | nan | False |
| tool_call_attempted | nan | nan | nan | False |

These correlations are diagnostic only. Several top associations are direct label components (see leakage report); they must not be read as legitimate predictive signal.

## 5. Feature redundancy (|Pearson r| >= 0.7 on AST candidate)

| Feature 1 | Feature 2 | Pearson | Spearman | Severity |
|---|---|---:|---:|---|
| name_in_schema_frac | required_coverage | 0.991 | 0.9428 | high (>=0.9) |
| mean_log_prob | mean_entropy | -0.99 | -0.9901 | high (>=0.9) |
| mean_log_prob | mean_margin | 0.9844 | 0.9986 | high (>=0.9) |
| mean_entropy | mean_margin | -0.9688 | -0.9876 | high (>=0.9) |
| min_token_prob | max_entropy | -0.8792 | -0.9892 | moderate (0.7-0.9) |
| prompt_token_len | num_available_tools | 0.8741 | 0.9043 | moderate (0.7-0.9) |
| gen_token_len | num_pred_calls | 0.8584 | 0.6375 | moderate (0.7-0.9) |
| name_in_schema_frac | unknown_param_frac | -0.8402 | -0.6239 | moderate (0.7-0.9) |
| required_coverage | unknown_param_frac | -0.8324 | -0.5874 | moderate (0.7-0.9) |
| malformed_tool_blocks | parse_complete | -0.764 | -1.0 | moderate (0.7-0.9) |
| mean_entropy | max_entropy | 0.738 | 0.9501 | moderate (0.7-0.9) |
| min_token_prob | mean_margin | 0.7327 | 0.9676 | moderate (0.7-0.9) |
| mean_log_prob | max_entropy | -0.7322 | -0.9652 | moderate (0.7-0.9) |
| max_entropy | mean_margin | -0.7289 | -0.9556 | moderate (0.7-0.9) |

## 6. Outliers and distribution shape

Outliers were quantified with Tukey fences (Q1-1.5*IQR, Q3+1.5*IQR); they are retained unchanged.

| Feature | Skew | Kurtosis | IQR outliers | % | Zero values | Negative values |
|---|---:|---:|---:|---:|---:|---:|
| num_pred_calls | 5.22 | 55.86 | 1381 | 34.74% | 800 | 0 |
| syntax_valid | -1.49 | 0.22 | 800 | 20.13% | 800 | 0 |
| mean_entropy | 1.96 | 2.87 | 761 | 19.14% | 0 | 0 |
| mean_log_prob | -1.94 | 2.68 | 756 | 19.02% | 0 | 3975 |
| mean_margin | -1.73 | 1.59 | 751 | 18.89% | 0 | 0 |
| tool_call_attempted | -1.64 | 0.69 | 727 | 18.29% | 727 | 0 |
| arg_grounding_frac | -2.11 | 3.91 | 634 | 19.97% | 74 | 0 |
| name_mean_log_prob | -11.64 | 170.50 | 582 | 18.30% | 27 | 3153 |
| gen_token_len | 6.65 | 57.17 | 386 | 9.71% | 0 | 0 |
| args_mean_log_prob | -3.41 | 15.63 | 324 | 10.19% | 0 | 3180 |
| argument_count_ratio | -1.55 | 2.20 | 198 | 6.32% | 30 | 0 |
| prompt_token_len | 2.30 | 11.02 | 161 | 4.05% | 0 | 0 |
| malformed_tool_blocks | 13.37 | 256.46 | 150 | 3.77% | 3825 | 0 |
| parse_complete | -4.85 | 21.57 | 150 | 3.77% | 150 | 0 |
| num_available_tools | 4.35 | 55.91 | 112 | 2.82% | 0 | 0 |
| unknown_param_frac | 7.38 | 55.13 | 89 | 2.80% | 3086 | 0 |
| max_entropy | 1.46 | 1.98 | 80 | 2.01% | 0 | 0 |
| required_coverage | -7.34 | 53.66 | 75 | 2.36% | 44 | 0 |
| name_in_schema_frac | -8.10 | 64.95 | 59 | 1.86% | 41 | 0 |
| schema_complexity | -0.33 | 2.64 | 43 | 1.37% | 28 | 0 |
| hit_max_tokens | 16.77 | 279.28 | 14 | 0.35% | 3961 | 0 |
| query_tool_cosine | -0.23 | -0.24 | 10 | 0.32% | 0 | 23 |
| min_token_prob | -0.52 | -1.22 | 0 | 0.00% | 0 | 0 |

## 7. Feature families and intended use

| Family | Features | Intended role | Use caution |
|---|---|---|---|
| Length | prompt_token_len, gen_token_len | Pre-generation cost / post-generation verbosity | gen_token_len depends on output; monitor |
| Task context | num_available_tools, schema_complexity | Prompt difficulty | schema_complexity missing when no schema name match |
| Parser output / integrity | num_pred_calls, syntax_valid, tool_call_attempted, malformed_tool_blocks, parse_complete, argument_count_ratio, hit_max_tokens | Output structure | `parse_complete`/`malformed_tool_blocks` = AST guard label; `num_pred_calls` ≈ relevance label |
| Uncertainty | mean_log_prob, min_token_prob, mean_entropy, max_entropy, mean_margin, name_mean_log_prob, args_mean_log_prob | Core modelling signal | name/args logprob undefined when no call |
| Schema alignment | name_in_schema_frac, required_coverage, unknown_param_frac, arg_grounding_frac | AST rubric alignment | Directly overlap AST correctness criteria |
| Similarity | query_tool_cosine | Semantic query–tool match | Structural missingness = zero calls or no schema name match |

## 8. Issues recorded

| Issue | Sample ID | Category | Problem | Automated safe | Manual review | Severity |
|---|---|---|---|---|---|---|
| FEAT-MISS-001 | ALL | feature/structural_missingness | query_tool_cosine / schema_complexity / argument_count_ratio are missing for 841 rows: exactly all 800 zero-call rows plus 41 rows whose predicted calls match no offered tool schema. | False | True | high |
| FEAT-TARGET-PROXY-001 | ALL | feature/label_proxy | Several supplied features are deterministic or near-deterministic functions of the AST label components: parse_complete/malformed_tool_blocks (exactly the 50 AST integrity-guard failures), name_in_schema_frac==0 (name mi | False | True | critical |
| FEAT-STRUCT-001 | ALL | feature/parser_derived_missingness | name_mean_log_prob and args_mean_log_prob are missing for 795 of the 800 rows with num_pred_calls==0 (5 zero-call rows carry near-zero artifact values); the four call-alignment fractions are missing for exactly all 800 r | False | False | medium |
| FEAT-EMPTY-001 | irrelevance_43, live_irrelevance_152-16-1, live_irrelevance_ | feature/empty_call_logprob_artifact | 5 rows have num_pred_calls==0 yet non-missing name/args mean log-probabilities (all near zero, |value|<1e-4 for 5). | False | True | low |
| FEAT-CORR-001 | ALL | feature/redundancy | 14 feature pairs have |Pearson r| >= 0.7 on the AST candidate (max |r|=0.991). | True | False | medium |
| FEAT-OUTLIER-001 | ALL | feature/outliers | IQR-based outlier counts are high for several continuous features (see feature_quality_report.csv iqr_outlier_count); max_entropy and query_tool_cosine have long tails. | True | False | low |
| FEAT-DOMAIN-001 | ALL | feature/semantic_bounds | All 23 features satisfy their expected semantic bounds (no infinities; probabilities/fractions within [0,1]; log-probabilities <= 0; counts >= 0). | True | False | info |
| FEAT-CANDIDATE-001 | ALL | feature/candidate_vs_supplied | 23 supplied numeric columns were audited as candidate features. No label, ID, ground-truth, raw-text or category column is included in FEATURE_COLUMNS. | True | False | info |

## 9. Recommended handling (no feature was dropped or altered here)

1. Keep all 23 columns intact in the master audit file; never overwrite original data.
2. Define experiment feature sets explicitly: (a) pre-generation-only context/length features; (b) full 23-feature set; (c) reduced 18-feature set excluding the 5 parser-integrity flags; (d) label-free post-generation set.
3. Preserve missingness as missing; report row counts per feature. If imputation is used for any model, fit it inside CV folds and compare against complete-case/indicator-augmented sensitivity analyses.
4. Do not use `parse_complete`, `malformed_tool_blocks`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `argument_count_ratio` as evidence of deployable predictive power without ablations.
5. Recompute feature definitions from raw model outputs in Phase 2 to confirm no test-set label leakage; the audit found no ground truth/label/raw text in `FEATURE_COLUMNS`, but several features are post-hoc rubric proxies.
