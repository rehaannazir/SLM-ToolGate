# Phase 2 Dataset Freeze Report - AST Tool-Call Failure-Risk Cohorts (v1)

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Freeze date:** 2026-12-29  
**Dataset version:** `phase2_v1`  
**Status:** `FROZEN v1 - VALIDATION PASS 13/13; FINAL SPLIT not executed; NO MODEL TRAINING`  
**Scope guardrail:** This task froze versioned cohorts and feature-configuration definitions only. No model was trained, no probability calibration or conformal risk control was performed, and no final split assignment was generated, executed, or persisted. The master dataset, Phase 1 candidate/crosswalk, source labels, and feature values were not modified or overwritten.

## 1. Immutable inputs

Source hashes were re-verified by `src/validate_phase2_cohorts.py` (check V02), and all three inputs remain unchanged.

| Source | Path | Rows | SHA-256 |
|---|---|---:|---|
| Master | `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` | 3,975 | `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483` |
| Phase 1 candidate | `data/processed/primary_ast_dataset_candidate.csv` | 2,465 | `adee0eb906bad90b4f621141be523ef2ab13a4852de5671d6b519fb9e9049545` |
| Candidate crosswalk | `data/processed/primary_ast_dataset_candidate_crosswalk.csv` | 2,465 | `16cd3791157ae870d53e2a04f2b3075a79f21ab65dd2dfcc2ed19e7008d4d3c7` |

The candidate/crosswalk are aligned 1:1 by `candidate_row_index`; the candidate has no `id` column, so `id`, `label_status`, `is_integrity_guard`, and grouping metadata were joined from the crosswalk without reordering rows. Every frozen feature cell and target label was verified equal to the corresponding source candidate cell (check V09).

## 2. Frozen outputs

| Artifact | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `data/processed/phase2_official_ast_v1.csv` | 2,431 | 32 | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| `data/processed/phase2_ast_guard_sensitivity_v1.csv` | 2,464 | 32 | `020e9777400549f64144dc351a504fa035af4494ab578787d89e5001379fc6dc` |
| `data/processed/phase2_integrity_guard_v1.csv` | 33 | 32 | `bce22b5a7bfbc781d169347de4f6316fefece2527345e2e789071b22eb99e67c` |
| `data/processed/phase2_dataset_manifest.json` | - | - | `ac7060cfede1b9f636d2bb8ed5c5a28e14b76aeabafe05eb533c2aeff660bf25` |
| `results/phase2_feature_configurations.json` | - | - | `733ba6818c43b4c438788b95ecda3fa047178da49f73640930d9a63d4f27f5fc` |
| `results/phase2_cohort_validation.json` | - | 13 checks | written by `src/validate_phase2_cohorts.py` |

Build script: `src/build_phase2_cohorts.py` (refuses to overwrite existing artifacts).  
Shared definitions/assertion: `src/phase2_common.py`.  
Read-only validator: `src/validate_phase2_cohorts.py`.  
Test suite: `tests/test_phase2_cohorts.py`.

## 3. Cohort definitions and exact counts

| Cohort | Definition | Rows | `y_loss=0` | `y_loss=1` | Guard rows | Unique `group_id_near_0.9` groups |
|---|---|---:|---:|---:|---:|---:|
| Primary official AST | Official AST labels only; excludes all integrity-guard rows and unresolved `simple_363` | 2,431 | 1,838 | 593 | 0 | 2,296 |
| Guard sensitivity | Official AST plus the 33 integrity-guard candidate rows; excludes `simple_363` | 2,464 | 1,838 | 626 | 33 | 2,329 |
| Guard-only export | The 33 integrity-guard rows only | 33 | 0 | 33 | 33 | 33 |

Positive (`y_loss=1`) rates are 24.39% in the primary cohort and 25.41% in the guard-sensitivity cohort; the 33 guard-only records all carry `y_loss=1`.

The guard-sensitivity file preserves an explicit per-row guard-vs-official indicator (`is_integrity_guard` plus `label_status`) and must not be used as the primary training cohort. The guard rows are **whole-response / trajectory output-integrity failures**; they are **not** official BFCL AST checker failures and must never be described as official AST checker failures.

## 4. Exclusions and rationale

| Exclusion | Count | Applies to | Rationale |
|---|---:|---|---|
| Integrity-guard rows | 33 | Primary cohort | Separate target semantics (whole-response integrity guard), not official AST labels. Retained only in the sensitivity cohort and guard-only export with explicit indicator. |
| `simple_363` | 1 | Both new cohorts and guard export | Unresolved function-name normalization/wrapper discrepancy (`restaurant_search.find_closest` vs `find_closest`); current candidate `y_loss=1` is preserved but disputed. Excluded without relabelling; queued for human adjudication (see `HUMAN_ADJUDICATION_QUEUE.csv`). |
| `RELEVANCE` rows | 0 in candidate | Both cohorts | The Phase 1 candidate already excludes all non-AST rows, including RELEVANCE; RELEVANCE remains excluded from primary training pending semantic label policy. |
| Parser/syntax-invalid rows | 0 additional here | Both cohorts | Inherited exclusion in the Phase 1 candidate (all candidate rows have `evaluation_type=AST` and valid parse); no arbitrary deletion was performed in this task. |

Accounting: candidate 2,465 = official 2,432 + guard 33. Removing `simple_363` from the official portion yields 2,431. Sensitivity = 2,431 official + 33 guard = 2,464. No label or feature was fabricated or altered; the only metadata recomputation was cohort-relative group size for `multiple_185`, whose near-0.9 and exact groups shrink from size 2 to 1 after `simple_363` is excluded (`source_group_size_*` columns preserve the original values for auditability).

## 5. Schema and leakage separation

Each cohort has exactly 32 columns:

- **Metadata prefix (5):** `id`, `candidate_row_index`, `evaluation_type`, `label_status`, `is_integrity_guard`.
- **Approved feature columns (18):** exact Experiment C / reduced 18-feature set listed in `FEATURE_CONFIGURATIONS.md`.
- **Metadata/target suffix (9):** `y_loss`, `category_short`, `group_id`, `group_id_exact`, `group_id_near_0.9`, `group_size_exact`, `group_size_near_0.9`, `source_group_size_exact`, `source_group_size_near_0.9`.

All metadata columns are non-predictive. `assert_no_forbidden_predictors()` rejects 42 forbidden predictor names spanning target leakage, ground-truth leakage, raw-response leakage, sample-ID leakage, grouping metadata, post-execution outcome leakage, and prompt/benchmark metadata. The five parser-integrity indicators excluded from the 23-feature set are not present in the frozen cohort files. The full 23-feature set is documented as diagnostic-only and is never a deployable model.

## 6. Missing values and grouping integrity

- Structural missingness is preserved exactly: in both official and sensitivity cohorts, 6 rows are missing each of `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine` (same 6 rows; 18 missing cells total). Guard-only export has no missing values. No imputation was performed.
- All 18 feature columns are numeric after parsing, finite where non-missing, and within semantic bounds (validation check V11).
- Near-0.9 duplicate-group sizes: official 2,169 singletons / 119 size-2 / 8 size-3 (2,296 groups); sensitivity 2,202 singletons / 119 size-2 / 8 size-3 (2,329 groups); guard export 33 singleton groups. Exact-group metadata is consistent similarly.
- No duplicate IDs; no ID/index misalignment; no group mixes official and guard rows; zero `simple_363` rows in any frozen cohort.

## 7. Split preparation (not executed)

`src/prepare_phase2_grouped_split.py` prepares a reproducible grouped-split protocol using grouping key `group_id_near_0.9`, proposed 50/25/25 train/validation/test row targets, and `random_state=42`. The default `--mode check` validates the cohort/grouping contract only and writes no split artifact; `--mode preview` computes an in-memory summary without persisting; `--mode execute --output ...` is reserved for the later authorized step. The check mode was run against the primary cohort (2,431 rows / 2,296 groups); **the final split was not executed and no split assignment file exists**. In `phase2_dataset_manifest.json`, `split_status` is `not_executed`.

## 8. Remaining blockers and open policy items

1. **Final split execution** remains intentionally pending until human adjudication and label-policy freeze are authorized.
2. **Human adjudication** of the 13 records in `data/audit/manual_label_audit_100/outputs/HUMAN_ADJUDICATION_QUEUE.csv` remains open, including `simple_363` and parser/relevance boundary cases; human decision columns are blank. The AI-assisted review is not a human annotation study.
3. **Label-policy decisions** D1-D4 in `reports/audits/LABEL_POLICY_DECISIONS.md` are not all finalized; official AST labels and whole-response integrity-guard labels must stay separate.
4. **Feature caveats for Experiment C** remain: structural missingness requires fold-internal handling, features may be rubric proxies/benchmark artifacts, and correlated-feature/subgroup diagnostics must accompany results. Experiment C is approved for comparison with caveats, not automatically deployable.
5. **Model training, calibration, and conformal risk control** were not started and remain out of scope for this freeze.
