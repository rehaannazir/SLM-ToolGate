# Phase 2 Dataset Validation Report (v1)

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Scope:** Read-only validation of frozen Phase 2 cohorts, feature configurations, leakage guards, and split-preparation contract  
**Result:** **PASS 13/13 automated checks**  
**Machine-readable evidence:** `results/phase2_cohort_validation.json`  
**Validator:** `src/validate_phase2_cohorts.py`  
**Split status:** Final split **not executed**; no split assignment persisted.

## 1. Frozen cohort validation summary

| Cohort | Rows | `y_loss=0` | `y_loss=1` | Guard rows | Near-0.9 groups | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| Primary official AST (`phase2_official_ast_v1.csv`) | 2,431 | 1,838 | 593 | 0 | 2,296 | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Guard sensitivity (`phase2_ast_guard_sensitivity_v1.csv`) | 2,464 | 1,838 | 626 | 33 | 2,329 | `020e9777400549f64144dc351a504fa035af4494ab578787d89e5001379fc6dc` |
| Guard-only export (`phase2_integrity_guard_v1.csv`) | 33 | 0 | 33 | 33 | 33 | `bce22b5a7bfbc781d169347de4f6316fefece2527345e2e789071b22eb99e67c` |

Auxiliary artifact hashes:

- `results/phase2_feature_configurations.json`: `733ba6818c43b4c438788b95ecda3fa047178da49f73640930d9a63d4f27f5fc`
- `data/processed/phase2_dataset_manifest.json`: `ac7060cfede1b9f636d2bb8ed5c5a28e14b76aeabafe05eb533c2aeff660bf25`

## 2. Validation checks (13/13 PASS)

| ID | Check | Result | Key evidence |
|---|---|---|---|
| V01 | All frozen cohort, guard-subset, feature-config, and manifest artifacts exist | PASS | 5/5 required artifacts present |
| V02 | Master, candidate, and crosswalk source hashes are unchanged | PASS | Master `46d46029...9483`; candidate `adee0eb9...9545`; crosswalk `16cd3791...d3c7` |
| V03 | Cohort row counts match the frozen v1 contract | PASS | 2,431 / 2,464 / 33 exactly |
| V04 | Label distributions match expected `y_loss` counts | PASS | Official 1,838 + 593; sensitivity 1,838 + 626; guard-only 0 + 33; no other label values |
| V05 | Unique IDs, crosswalk row-index alignment, and required disjointness | PASS | All IDs unique; every `candidate_row_index` maps to the same `id`; official and guard-only IDs disjoint |
| V06 | Exclusions and guard/official identification | PASS | `simple_363` absent from all three files; 0 guards in primary; 33 guards labeled `ast_output_integrity_failure` in sensitivity/guard; all rows `evaluation_type=AST`, no RELEVANCE; guard/official flag matches `label_status`; guard IDs equal source guard set |
| V07 | Exact schema and feature-column contract | PASS | Exactly 32 columns in every cohort; 18 approved feature columns in exact order; no extra/unexpected columns |
| V08 | Feature configurations A/B/C exact, nested, and forbidden-predictor rejection | PASS | A=7, B=12, C=18; A⊂B⊂C; 6/6 forbidden probe columns rejected; no parser-integrity overlap; full 23 marked diagnostic-only |
| V09 | Feature values and target labels unchanged from source candidate | PASS | All 18 features × all rows and `y_loss` match the source candidate cell-for-cell; zero mismatches |
| V10 | Missing values preserved and expected structural missingness only | PASS | Official/sensitivity: 6 rows each of `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` (same 6 rows, 18 cells); guard-only: 0 missing |
| V11 | Approved numeric features finite and within semantic bounds | PASS | All 18 features checked in all 3 cohorts; no non-numeric, infinite, or out-of-bounds non-missing values |
| V12 | Duplicate-group metadata consistent and guard/official not mixed | PASS | Group IDs non-empty; cohort group sizes match counts; only `multiple_185` recomputed from size 2 to 1; source sizes preserved; all guards are singleton groups; no mixed groups |
| V13 | Manifest hashes/counts match files and final split not executed | PASS | Manifest cohort/config SHA-256 values match; `split_status=not_executed`; no split artifact exists |

## 3. Feature/value checks in detail

- **Leakage safeguard:** `assert_no_forbidden_predictors()` rejects 42 forbidden predictors across target, ground-truth, raw-response, sample-ID, grouping-metadata, post-execution-outcome, and prompt/benchmark categories. Validation probes confirm rejection of `loss`, `ground_truth_json`, `raw_response`, `id`, `group_id_near_0.9`, and `status`.
- **No silent alteration:** Frozen feature values and `y_loss` were compared against the source candidate using `candidate_row_index`; all cells match (0 mismatches). Only cohort-relative group size metadata was recomputed (`multiple_185`: near-0.9 and exact group size 2→1 after excluding `simple_363`), with original sizes preserved in `source_group_size_*`.
- **Feature-range checks:** Minimum/maximum and missing counts were verified for all 18 features. Examples in the official cohort: `prompt_token_len` 173-5,552; `gen_token_len` 16-957; `mean_log_prob` -0.37849 to -0.0000314; `min_token_prob` 0.0948-0.9991; `mean_margin` 0.6201-0.99996; `mean_entropy` 0.000426-0.8444; probability/ratio features within `[0,1]`; `query_tool_cosine` -0.0720 to 0.8842. `schema_complexity` (6 missing), `argument_count_ratio` (6 missing), and `query_tool_cosine` (6 missing) retain empty cells for the same six rows.
- **Guard semantics:** The 33 guard rows are whole-response/trajectory output-integrity failures, not official BFCL AST checker failures. They are excluded from the primary cohort and retained only in the guard-sensitivity cohort with the explicit `is_integrity_guard` / `label_status` indicators and in the separate guard-only export.
- **Split preparation contract:** `src/prepare_phase2_grouped_split.py` was checked in default `check` mode against the primary cohort: grouping column `group_id_near_0.9`, 2,431 rows / 2,296 groups, proposed 50/25/25 ratios, `random_state=42`, `split_executed=false`, and no split artifacts written. The final split was not executed. Group-safe assignment logic was verified only on synthetic grouping fixtures in tests, confirming no group crosses splits and determinism under `random_state`.

## 4. Automated test and reproduction results

Reproduction commands:

```powershell
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" src\build_phase2_cohorts.py
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" src\validate_phase2_cohorts.py
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" src\prepare_phase2_grouped_split.py --mode check
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" -m pytest -q
```

The build script refuses to overwrite existing artifacts; validator and split check mode are read-only (validator writes only the validation JSON report). The test suite includes `tests/test_phase2_cohorts.py` covering exact feature configurations, forbidden-predictor rejection, cohort counts/labels/exclusions, guard flag semantics, feature/label preservation, missingness, bounds, group integrity, deterministic rebuild to a temporary directory, validation engine pass, grouped-split safety on synthetic fixtures, check-mode non-persistence, and report presence. Test outcome: **28 passed in 5.02s** (full project suite: 16 pre-existing audit tests + 12 new Phase 2 cohort/config/split tests); raw output saved to `results/phase2_pytest_results.txt`.

## 5. Remaining blockers (validation scope)

- Human adjudication queue (13 records, including `simple_363`) remains blank/pending; AI-assisted review is not a human annotation study.
- Final split execution remains intentionally pending; `split_status=not_executed`.
- Model training, probability calibration, and conformal risk control were not performed.
- Configuration C rubric-proxy/structural-missingness caveats require fold-safe handling and diagnostics in future modeling.
