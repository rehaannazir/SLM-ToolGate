# Phase 4 Final Locked-Test Pre-Flight Verification

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Evaluation date:** 2026-12-30  
**Status:** PASSED  
**Scope:** Read-only integrity verification performed before accessing any locked-test `y_loss` label. No model/calibrator fitting, threshold tuning, or Phase 2/3 artifact modification occurs here.

## Frozen inputs

| Input | SHA-256 |
|---|---|
| `dataset_sha256` | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| `split_sha256` | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| `split_metadata_sha256` | `eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2` |
| `fold_assignments_sha256` | `9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27` |
| `model_sha256` | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| `calibrator_sha256` | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| `calibrator_metadata_sha256` | `8ad684c2b8b687123e207081bf7cdf1ec274ca30abbb72284b9fa7455e593042` |

All frozen hashes match the values documented in Phase 2/3; the LightGBM C model and selected Platt calibrator are unchanged.

## Pre-flight checks

| Check | Passed |
|---|---|
| `cohort_sha256_matches_frozen` | True |
| `split_sha256_matches_frozen` | True |
| `split_metadata_sha256_matches_frozen` | True |
| `fold_assignments_sha256_matches_frozen` | True |
| `lightgbm_c_model_sha256_matches_frozen` | True |
| `selected_platt_calibrator_sha256_matches_frozen` | True |
| `selected_method_is_platt` | True |
| `phase3_manifest_sha256_and_artifacts_match` | True |
| `phase2_artifacts_unchanged_vs_phase3_snapshot` | True |
| `phase2_phase3_snapshot_unchanged_during_preflight` | True |
| `test_prediction_rows_equal_608` | True |
| `raw_test_prediction_ids_align_exactly` | True |
| `calibrated_test_prediction_ids_align_exactly` | True |
| `raw_test_prediction_columns_label_free` | True |
| `calibrated_test_prediction_columns_label_free` | True |
| `raw_test_probabilities_finite_unit_interval` | True |
| `calibrated_test_probabilities_finite_unit_interval` | True |
| `raw_and_calibrated_raw_columns_agree` | True |
| `locked_test_prediction_hashes_match_calibrator_metadata` | True |
| `frozen_alpha_and_lambda_verification_passed` | True |
| `calibrator_reproduces_saved_calibrated_test_probabilities` | True |

## Phase 3 manifest and Phase 2 preservation

- Phase 3 manifest SHA-256: `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb` (expected `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`).
- Phase 3 manifest artifacts verified: **28** all matching their recorded SHA-256 and byte sizes.
- Phase 2 snapshot reference: `results/phase3/phase2_artifact_snapshot.json`; **71** files checked, unchanged = **True**.
- Phase 2/3 snapshot unchanged during pre-flight: **True** (100 files).

## Locked-test prediction and threshold verification

- Raw locked-test prediction rows: **608**; calibrated rows: **608**; locked test partition rows: **608**.
- ID alignment (raw/calibrated): **True** / **True**.
- Test prediction files contain no label columns (checked by exact schema and forbidden-label-column validation).
- Probability range validation: raw finite in [0,1] = **True**; calibrated finite in [0,1] = **True**.
- Frozen calibrator reload/application reproduces saved calibrated test probabilities (max abs diff `0`).
- Frozen alpha values verified: `[0.01, 0.025, 0.05, 0.1]`; primary alpha = `0.05`.

### Frozen lambdas verified against Phase 3 CSV

| Loss unit | Alpha | Frozen lambda (exact) |
|---|---:|---:|
| `near_duplicate_groups` | 0.01 | `0.0601242551539541` |
| `near_duplicate_groups` | 0.025 | `0.08173550105716777` |
| `near_duplicate_groups` | 0.05 | `0.17501723653727247` |
| `near_duplicate_groups` | 0.1 | `0.3527215431272501` |
| `individual_rows` | 0.01 | `0.0601242551539541` |
| `individual_rows` | 0.025 | `0.09311609928322627` |
| `individual_rows` | 0.05 | `0.17855899685240623` |
| `individual_rows` | 0.1 | `0.3678612114982178` |

## Label-access statement

- Test labels loaded during pre-flight: **False**.
- Test labels accessed during pre-flight: **False**.
- The locked test remains untouched until the final evaluation code passes the pre-flight gate and joins labels strictly by `id`.
