# Phase 4 Final Locked-Test Evaluation Report

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Evaluation date:** 2026-12-30  
**Selected frozen system:** LightGBM Configuration C + Platt Scaling (frozen in Phase 2/3)  
**Primary policy:** Group-level CRC, alpha = 0.05, frozen lambda = `0.17501723653727247`; execute iff calibrated `p_fail <= lambda`.  
**Scope:** One-time authorized final locked-test evaluation. No retraining, calibrator refitting, feature/hyperparameter change, threshold tuning, or Phase 2/3 artifact modification was performed.

## 1. Frozen system, inputs, and methodology

The evaluation system was fixed before test labels were authorized:

- Model: `models/lightgbm/C_lightgbm.joblib`, parameter configuration C (18 features), SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`.
- Calibrator: `models/phase3/selected_calibrator.joblib` (Platt Scaling), SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`; loaded and applied without refitting.
- Frozen cohort: `data/processed/phase2_official_ast_v1.csv`, SHA-256 `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`, rows = 2,431.
- Frozen locked split: `data/processed/phase2_official_ast_split_v1.csv`, SHA-256 `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`; test partition = 608 rows / 578 `group_id_near_0.9` groups.
- Phase 3 manifest SHA-256: `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`; all 28 listed Phase 3 artifacts verified unchanged.

**Execution rule and exact frozen thresholds.** For each frozen policy, a call is executed when calibrated `p_fail <= lambda` and abstained when `p_fail > lambda`; ties at `lambda` are executed. Lambdas were read with round-trip float parsing from `results/phase3/crc_threshold_results.csv` and verified against the exact frozen Phase 3 values; no threshold was estimated, searched, or rounded on test data.

**Metrics.** Average Precision (AP), ROC-AUC, Brier Score, Log Loss (probabilities clipped only at `1e-15` for log evaluation), and ECE using the same 10 equal-width `[0,1]` bins as Phase 3 (final bin closed at 1.0). The diagnostic classification threshold is fixed at `0.50` (`p_fail >= 0.50` predicts failure); it is not tuned. Selective metrics use total test observations, executed calls, abstentions, coverage `executed / total`, executed failures, correctly executed calls (executed and `y_loss=0`), empirical joint risk `executed failures / total test observations`, conditional failure rate `executed failures / executed` (NA if no executions), and group-level mean bounded loss `mean_g [sum_{i in g} 1(p_i <= lambda) * y_loss_i / |g|]`.

## 2. Pre-flight verification (completed before test label access)

Read-only pre-flight verification passed: **True**. Reports: `results/phase4/test_preflight_verification.json` and `reports/phase4/PHASE4_FINAL_TEST_PREFLIGHT.md`. Test labels were not loaded during pre-flight.

| Pre-flight check | Passed |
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

The locked-test predictions contain no label columns, align exactly to the 608 frozen test IDs, have finite probabilities in `[0,1]`, and the frozen calibrator reproduces the saved calibrated probabilities (max abs diff `0`). Phase 2/3 preservation snapshot: 100 files checked, unchanged = **True**.

## 3. Locked-test set and authorized label join

- Test observations: **608**; failures (`y_loss=1`): **148** (0.2434); non-failures: **460**.
- Unique test groups: **578**; group-size distribution: size 1: 549, size 2: 28, size 3: 1.
- Labels were loaded only after the pre-flight report passed and joined one-to-one on `id`; the join verified 608 rows, no duplicate IDs, no missing labels, and exact test-partition correspondence. Binary labels were validated as `{0,1}`.

## 4. Raw vs Platt-calibrated probability metrics

| Probability | AP | ROC-AUC | Brier | Log Loss | ECE (10-bin) | Precision@0.50 | Recall@0.50 | F1@0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw LightGBM C | 0.7723 | 0.8790 | 0.1335 | 0.4219 | 0.1504 | 0.5619 | 0.7365 | 0.6374 |
| Platt-calibrated | 0.7723 | 0.8790 | 0.1071 | 0.3544 | 0.0499 | 0.8131 | 0.5878 | 0.6824 |

| Calibration summary | Mean predicted | Observed failure rate | Brier | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|
| Raw | 0.3873 | 0.2434 | 0.1335 | 0.4219 | 0.1504 |
| Platt-calibrated | 0.2480 | 0.2434 | 0.1071 | 0.3544 | 0.0499 |

**Fixed diagnostic threshold 0.50 confusion matrix** (`p_fail >= 0.50` predicts failure; TN/FP/FN/TP):

| Probability | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 375 | 85 | 39 | 109 | 0.5619 | 0.7365 | 0.6374 | 0.7961 |
| calibrated_platt | 440 | 20 | 61 | 87 | 0.8131 | 0.5878 | 0.6824 | 0.8668 |

Figures: raw reliability diagram (`figures/raw_reliability_diagram.png`), calibrated reliability diagram (`figures/calibrated_reliability_diagram.png`), precision-recall curve (`figures/precision_recall_curve.png`), ROC curve (`figures/roc_curve.png`), and probability distribution comparison (`figures/probability_distribution_comparison.png`).

## 5. Primary selective policy: group-level CRC at alpha = 0.05

Frozen lambda = `0.17501723653727247` (unrounded). Loss unit: `near_duplicate_groups`; estimand: group-uniform expected within-group executed-failure fraction E_g[(1/|g|) sum_{i in g} 1(p_i <= lambda) * y_loss_i].

| Metric | Value |
|---|---:|
| Total test observations | 608 |
| Executed calls | 350 |
| Abstained calls | 258 |
| Execution coverage | 0.5757 |
| Executed failures | 24 |
| Correctly executed calls | 326 |
| Empirical joint risk (executed failures / 608) | 0.0395 |
| Conditional failure rate (executed failures / executed) | 0.0686 |
| Group-level mean bounded loss | 0.0415 |
| Number of test groups | 578 |
| Groups with >=1 executed call | 334 |
| Groups with executed failures | 24 |
| Total failures in test set | 148 |
| Overall failure rate | 0.2434 |

The corrected calibration-stage CRC bound for this frozen policy was `0.049652` on the calibration partition. That calibration bound is **not** the observed test risk and is **not** proved by this test sample. The reported empirical joint risk above is a descriptive test-set ratio.

## 6. Frozen CRC sensitivity: group-level and row-level policies

The two loss units define distinct estimands and are reported separately. No alpha or policy was selected using test results.

### 6a. Group-level frozen CRC (all four frozen alphas)

| Alpha | Lambda | Executed | Abstained | Coverage | Exec failures | Joint risk | Conditional failure rate | Group mean bounded loss | Groups with executed | Groups with failures |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 0.060124 | 102 | 506 | 0.1678 | 1 | 0.0016 | 0.0098 | 0.0017 | 97 | 1 |
| 0.025 | 0.081736 | 203 | 405 | 0.3339 | 6 | 0.0099 | 0.0296 | 0.0104 | 195 | 6 |
| 0.050 | 0.175017 | 350 | 258 | 0.5757 | 24 | 0.0395 | 0.0686 | 0.0415 | 334 | 24 |
| 0.100 | 0.352722 | 447 | 161 | 0.7352 | 43 | 0.0707 | 0.0962 | 0.0718 | 422 | 42 |

### 6b. Row-level frozen CRC (all four frozen alphas)

| Alpha | Lambda | Executed | Abstained | Coverage | Exec failures | Joint risk | Conditional failure rate | Group mean bounded loss | Groups with executed | Groups with failures |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 0.060124 | 102 | 506 | 0.1678 | 1 | 0.0016 | 0.0098 | 0.0017 | 97 | 1 |
| 0.025 | 0.093116 | 239 | 369 | 0.3931 | 9 | 0.0148 | 0.0377 | 0.0156 | 228 | 9 |
| 0.050 | 0.178559 | 352 | 256 | 0.5789 | 24 | 0.0395 | 0.0682 | 0.0415 | 336 | 24 |
| 0.100 | 0.367861 | 450 | 158 | 0.7401 | 43 | 0.0707 | 0.0956 | 0.0718 | 425 | 42 |

## 7. All-execute baseline and coverage-risk tradeoff

| Policy | Alpha | Lambda | Coverage | Exec failures | Overall failure rate | Joint risk | Conditional failure rate | Group mean bounded loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All-execute baseline | NA | 1.000000 | 1.0000 | 148 | 0.2434 | 0.2434 | 0.2434 | 0.2526 |
| Primary group CRC (alpha=0.05) | 0.050 | 0.175017 | 0.5757 | 24 | 0.2434 | 0.0395 | 0.0686 | 0.0415 |

The all-execute baseline has 100% coverage, 148 total failures, and an overall failure rate of 0.2434. The primary group policy executes 350/608 calls (0.5757 coverage), abstaining on 258 calls, and reduces executed failures by 124 (0.8378 of all-execute failures) while sacrificing 0.4243 coverage. This is descriptive evidence of the coverage-risk tradeoff on this test set; the frozen policy was not modified after observing it.

## 8. Category-wise diagnostics and composition comparison

All 10 benchmark categories are reported. Category information was not used to tune any policy. Diagnostic discrimination/calibration metrics require `n >= 20` and at least 5 observations in each class; otherwise they are suppressed and flagged. Conditional failure rates are suppressed when fewer than 10 calls are executed in a category. Counts, coverage, and joint risk remain descriptive and carry the same small-sample flags.

### 8a. Category probability metrics and split-audit composition

| Category | n (fail rate) | Raw/Cal AP | Raw/Cal AUC | Raw/Cal Brier | Raw/Cal ECE | Cal share vs test share (pp diff, SMD) | Status/flags |
|---|---:|---:|---:|---:|---:|---:|---|
| `java` | 28 (0.6429) | 0.9470/ 0.9470 | 0.9056/ 0.9056 | 0.1859/ 0.2711 | 0.2028/ 0.3228 | 2.96% vs 4.61% (-1.64 pp, SMD -0.086) | special-attention |
| `javascript` | 12 (0.5000) | suppressed | suppressed | suppressed | suppressed | 1.81% vs 1.97% (-0.16 pp, SMD -0.012) | special-attention; n<20; sample_size_below_20_suppressed |
| `live_multiple` | 272 (0.3162) | 0.8562/ 0.8562 | 0.9121/ 0.9121 | 0.1201/ 0.1074 | 0.1322/ 0.0667 | 44.08% vs 44.74% (-0.66 pp, SMD -0.013) | eligible |
| `live_parallel` | 6 (0.1667) | suppressed | suppressed | suppressed | suppressed | 0.82% vs 0.99% (-0.16 pp, SMD -0.017) | special-attention; sparse; n<20; minority<class<5; sparse_category_small_sample_suppressed |
| `live_parallel_multiple` | 7 (0.5714) | suppressed | suppressed | suppressed | suppressed | 1.48% vs 1.15% (0.33 pp, SMD 0.029) | special-attention; sparse; n<20; minority<class<5; sparse_category_small_sample_suppressed |
| `live_simple` | 40 (0.3000) | 0.7642/ 0.7642 | 0.8036/ 0.8036 | 0.2255/ 0.1614 | 0.2608/ 0.1885 | 13.16% vs 6.58% (6.58 pp, SMD 0.222) | special-attention; composition|SMD|>=0.10 |
| `multiple` | 53 (0.0943) | 0.2632/ 0.2632 | 0.7750/ 0.7750 | 0.1264/ 0.0862 | 0.1888/ 0.0722 | 6.91% vs 8.72% (-1.81 pp, SMD -0.067) | eligible |
| `parallel` | 53 (0.1887) | 0.7821/ 0.7821 | 0.9349/ 0.9349 | 0.1092/ 0.0826 | 0.1978/ 0.0876 | 7.07% vs 8.72% (-1.64 pp, SMD -0.061) | eligible |
| `parallel_multiple` | 43 (0.0930) | suppressed | suppressed | suppressed | suppressed | 6.41% vs 7.07% (-0.66 pp, SMD -0.026) | minority<class<5; minority_class_count_below_5_suppressed |
| `simple` | 94 (0.0213) | suppressed | suppressed | suppressed | suppressed | 15.30% vs 15.46% (-0.16 pp, SMD -0.005) | minority<class<5; minority_class_count_below_5_suppressed |

### 8b. Category-level primary group-policy selective diagnostics

| Category | n | Executed/Abstained | Coverage | Exec failures | Conditional failure rate | Joint risk | Flags/notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `java` | 28 | 16/12 | 0.5714 | 7 | 0.4375 | 0.2500 | special-attention |
| `javascript` | 12 | 3/9 | 0.2500 | 0 | NA (suppressed) | 0.0000 | few executed (<10): conditional rate suppressed; special-attention |
| `live_multiple` | 272 | 143/129 | 0.5257 | 9 | 0.0629 | 0.0331 | eligible |
| `live_parallel` | 6 | 6/0 | 1.0000 | 1 | NA (suppressed) | 0.1667 | few executed (<10): conditional rate suppressed; special-attention |
| `live_parallel_multiple` | 7 | 2/5 | 0.2857 | 0 | NA (suppressed) | 0.0000 | few executed (<10): conditional rate suppressed; special-attention |
| `live_simple` | 40 | 15/25 | 0.3750 | 3 | 0.2000 | 0.0750 | special-attention; composition shift flagged |
| `multiple` | 53 | 35/18 | 0.6604 | 1 | 0.0286 | 0.0189 | eligible |
| `parallel` | 53 | 35/18 | 0.6604 | 1 | 0.0286 | 0.0189 | eligible |
| `parallel_multiple` | 43 | 27/16 | 0.6279 | 2 | 0.0741 | 0.0465 | minority_class_count_below_5_suppressed |
| `simple` | 94 | 68/26 | 0.7234 | 0 | 0.0000 | 0.0000 | minority_class_count_below_5_suppressed |

**Special-attention categories.** `live_simple` has n = 40 and its calibration-vs-test share shift is 6.58 pp (SMD 0.222), the largest localized composition imbalance in the Phase 2 split audit; estimates should be read with that shift in mind. `live_parallel` (n = 6) and `live_parallel_multiple` (n = 7) are sparse and have suppressed metrics. `javascript` (n = 12) is below the n>=20 diagnostic threshold. `java` (n = 28) crosses the n>=20 threshold on test, but it had only n=18 in calibration and is retained as special-attention because its failure rate is high (0.6429) and its test category metrics remain sensitive to small counts. `parallel_multiple` and `simple` have minority-class counts below 5 on test and therefore suppressed diagnostic metrics; sparse/small cells must not be used to support category-specific guarantees.

## 9. Group-level test diagnostics

The 608 test rows form **578** `group_id_near_0.9` groups (Phase 2 split audit originally reported 578 groups and zero group overlap with train/calibration). Group sizes: size 1: 549, size 2: 28, size 3: 1. Multi-member groups: 29; mixed-label groups: 2. Under the primary policy, 334 groups have at least one executed call and 24 groups contain an executed failure; mean within-group bounded loss across all 578 groups is 0.0415. Per-group details are in `results/phase4/test_group_diagnostics.csv`.

## 10. Visualizations

### Raw reliability diagram (test set)
![Raw reliability diagram](figures/raw_reliability_diagram.png)

### Platt-calibrated reliability diagram (test set)
![Calibrated reliability diagram](figures/calibrated_reliability_diagram.png)

### Precision-recall curves
![Precision-recall curve](figures/precision_recall_curve.png)

### ROC curves
![ROC curve](figures/roc_curve.png)

### Probability distribution comparison
![Probability distribution comparison](figures/probability_distribution_comparison.png)

## 11. Statistical interpretation and required discussion (A-J)

### A. Did Platt improve probability performance on the test set?
On the locked test set, Platt calibration changed Brier Score from 0.1335 to 0.1071 (delta -0.0263, improved), Log Loss from 0.4219 to 0.3544 (delta -0.0675, improved), and ECE (10 equal-width bins) from 0.1504 to 0.0499 (delta -0.1006, improved). The calibrator was frozen from Phase 3 training-OOF CV and was neither refit nor selected on test labels. The fixed 0.50 precision/recall/F1 changed from 0.5619/0.7365/0.6374 (raw) to 0.8131/0.5878/0.6824 (calibrated). These are diagnostic threshold summaries, not a threshold-optimization result.

### B. Ranking performance
Average Precision was 0.7723 (raw) and 0.7723 (calibrated; delta 0.000000). ROC-AUC was 0.8790 (raw) and 0.8790 (calibrated; delta 0.000000). Platt Scaling is a monotone logistic recalibration of the raw score, so it is expected to preserve ranking; any reported difference here is numerical and does not represent new discriminative learning on test data.

### C. Coverage of the primary policy
At frozen group-level alpha = 0.05, lambda = `0.17501723653727247`, the policy executed 350 of 608 test calls (0.5757 coverage) and abstained on 258 (0.4243 abstention rate). It executed 326 non-failing calls correctly.

### D. Empirical joint risk
The primary policy produced 24 executed failures among 608 test observations, for empirical joint risk 0.0395 (below alpha = 0.05 on this sample). The group-level mean bounded loss was 0.0415. These are observed test-sample estimates, not proofs that the finite-sample CRC expectation bound holds in deployment. The calibration-stage corrected bound (0.049652) is not the observed test risk and is not established by this test sample.

### E. Conditional failure rate
Among executed calls, the conditional failure rate was 0.0686 (24/350), above alpha = 0.05. CRC controls the bounded joint execution-failure loss in its stated estimand; it does **not** guarantee or directly control the conditional failure rate among executed calls. A conditional rate below or above alpha on this test sample must not be interpreted as CRC control of that ratio.

### F. Reduction compared with the all-execute baseline
All-execute baseline: 100% coverage, 148 failures, overall failure rate 0.2434. The primary policy executed failures = 24, a reduction of 124 failures (0.8378 of baseline failures) at the cost of 0.4243 coverage. The all-execute baseline itself reflects the overall test failure prevalence and provides the reference for this coverage-risk tradeoff; no policy was changed to improve this descriptive tradeoff.

### G. Category consistency and small-sample limitations
Diagnostic probability metrics were computed for `java`, `live_multiple`, `live_simple`, `multiple`, `parallel`; suppressed categories were `javascript`, `live_parallel`, `live_parallel_multiple`, `parallel_multiple`, `simple`. Conditional failure rates were also suppressed where executed calls were < 10. Within the eligible categories, primary-policy coverage ranged from 0.3750 to 0.6604, showing category-level heterogeneity. On `java`, Platt-calibrated Brier (0.2711) and ECE (0.3228) were worse than raw (0.1859 and 0.2028), so category-level calibration gains were not uniform and the pooled improvement should not be assumed to hold in every small/high-failure category. On `live_simple`, the primary policy covered only 0.3750 of its calls with 3 executed failures (joint risk 0.0750, conditional rate 0.2000); these estimates are accompanied by the largest calibration-vs-test composition shift. `live_simple` is central to composition sensitivity because its test share is lower than its calibration share and the prior split audit recorded the largest calibration-vs-test category SMD; `live_parallel`, `live_parallel_multiple`, and `javascript` are small cells, and `java` is small/high-failure and was also suppressed in Phase 3 calibration diagnostics. Category results are descriptive and do not support category-specific guarantees; all categories are reported rather than cherry-picked, including those with high or low apparent risk.

### H. Row-level versus group-level differences
At alpha = 0.05, the frozen group policy used lambda = `0.17501723653727247` and executed 350 calls with 24 executed failures, joint risk 0.0395, group mean bounded loss 0.0415, and conditional failure rate 0.0686. The frozen row policy used lambda = `0.17855899685240623` and executed 352 calls with 24 executed failures, joint risk 0.0395, group mean bounded loss 0.0415, and conditional failure rate 0.0682. The two policies target distinct estimands: the row policy targets a row-weighted expected joint loss and requires row exchangeability (not established because near-duplicate groups remain in the data), whereas the group policy targets a group-uniform within-group expected bounded loss and requires whole-group exchangeability. They must not be averaged, merged, or selected between using test results.

### I. Dataset, clustering, and finite-sample uncertainty
This is one locked test split of 608 observations from 578 near-duplicate groups, with multi-member and mixed-label groups, small category cells, and a documented localized category-composition imbalance (`live_simple`). Rows within groups are clustered and not independent for row-level uncertainty; split-level category comparisons and finite test counts add uncertainty. No test-based confidence interval, resampling audit, threshold retuning, or policy selection was performed, and no empirical result from this single test sample proves a distribution-free finite-sample guarantee. The CRC statements remain conditional on the stated exchangeability and frozen-system assumptions, which cannot be proven by one test set.

### J. Consistency with Phase 3
Phase 3 grouped-CV calibration metrics (training OOF only) were: raw Brier 0.1493, Log Loss 0.4630, ECE 0.1369; Platt Brier 0.1243, Log Loss 0.4006, ECE 0.0187. On the locked test set the Platt direction was consistent: Brier improved (raw 0.1335 to Platt 0.1071), Log Loss improved (raw 0.4219 to Platt 0.3544), and ECE improved (raw 0.1504 to Platt 0.0499). Phase 3 calibration-only primary group CRC at alpha=0.05 had coverage 0.5773, 28 executed failures, and conditional failure rate 0.0798; the corresponding test values are coverage 0.5757, 24 executed failures, and conditional failure rate 0.0686. Differences between calibration and test are expected from finite sampling, category composition differences, and the fact that test labels were never used in calibration or threshold selection; equally, agreement or disagreement is descriptive rather than a proof of exchangeability.

## 12. Limitations and explicit non-claims

1. No retraining of LightGBM C, no calibrator refitting, and no feature or hyperparameter changes were performed; the frozen model and calibrator hashes are unchanged.
2. No alpha, lambda, policy, or fixed diagnostic threshold was tuned on test labels. All thresholds were applied verbatim from Phase 3.
3. CRC's finite-sample statement concerns expected bounded joint execution-failure loss under exchangeability assumptions. It is not a conditional failure-rate guarantee, and the calibration-stage corrected bound is not the observed test risk nor proven by this test sample.
4. Row-level exchangeability is not established in the presence of near-duplicate groups; group-level and row-level estimands are reported separately and are not interchangeable.
5. Test coverage across categories is unbalanced in size, with sparse/small cells and a localized `live_simple` composition shift; category-specific estimates are uncertain and not used for policy selection.
6. This is a single frozen locked-test evaluation on one dataset; no claim of universal deployment safety, causal validity, or distribution-free guarantee proven by the test sample is made.
7. No result was hidden or selectively omitted; all ten categories, all four alphas for both loss units, the fixed 0.50 confusion matrix, and the all-execute baseline are reported in the artifacts.

## 13. Artifacts, reproducibility, and software

Required Phase 4 artifacts under `results/phase4/`:

- `test_preflight_verification.json` (read-only pre-flight report written before test labels were accessed)
- `test_model_metrics.csv`
- `test_calibration_metrics.csv`
- `test_selective_execution_metrics.csv`
- `test_crc_sensitivity.csv`
- `test_category_diagnostics.csv`
- `test_group_diagnostics.csv`
- `test_evaluation_predictions.csv`
- `test_confusion_matrix.csv`
- `test_manifest.json` and `test_hashes.json`

Additional supporting outputs: `results/phase4/test_reliability_bins.csv`; figures under `reports/phase4/figures/`; pre-flight report `reports/phase4/PHASE4_FINAL_TEST_PREFLIGHT.md`; and this report.

- Evaluation date: **2026-12-30**.
- Frozen input and artifact SHA-256 values, including the LightGBM C model, Platt calibrator, cohort, split, and Phase 3 manifest/artifacts, are recorded in `test_hashes.json` and `test_manifest.json`.
- Phase 2/3 preservation snapshot: **100** files checked, unchanged = **True**; no Phase 2/3 artifact was modified.
- Software versions: python 3.13.5, numpy 2.3.4, pandas 2.3.3, scikit-learn 1.8.0, scipy 1.16.3, matplotlib 3.10.8, lightgbm 4.7.0, joblib 1.5.3.
- Unit/artifact tests: `tests/test_phase4_final_test_evaluation.py`; the final test-suite result is reported with the evaluation delivery.

**Final scope statement:** This report is the one-time authorized locked-test evaluation of the frozen LightGBM C + Platt + CRC system. Its results are descriptive for this frozen evaluation and must not be used to retrain, refit, re-tune, or select a different system.
