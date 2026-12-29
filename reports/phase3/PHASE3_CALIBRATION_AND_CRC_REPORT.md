# Phase 3 Probability Calibration and Conformal Risk Control Report

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Selected model:** LightGBM Configuration C (`models/lightgbm/C_lightgbm.joblib`), unchanged/frozen from Phase 2  
**Scope:** Training-OOF probability calibration, frozen-calibrator application, and calibration-partition Conformal Risk Control. **No final locked-test evaluation was performed: test labels were never loaded, and no locked-test performance, confusion matrix, AP, ROC-AUC, precision, recall, or F1 was computed.**

## 1. Methodology readiness, frozen inputs, and unresolved-label audit

Read-only pre-flight verification passed: selected model loads; OOF training predictions contain actual `y_loss`; calibration and locked-test prediction files contain no labels; prediction IDs align exactly with the frozen partitions; all probabilities are finite in [0,1]; frozen hashes are unchanged; and feature configuration C matches the Phase 2 manifest (18 features) and fitted LightGBM C pipeline.

- Frozen cohort SHA-256: `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
- Locked split SHA-256: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
- Shared fold assignment SHA-256: `9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27`
- LightGBM C model SHA-256: `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` (unchanged; not retrained)
- LightGBM C training OOF SHA-256: `861d5caeaccfb0ac12088aa7073fe647f3ef4fa0da32858f02da0bf521006fa1`
- Phase 2 preservation re-check: **71** pre-existing Phase 2 artifacts unchanged = **True**.

**Unresolved manual adjudication audit:** `HUMAN_ADJUDICATION_QUEUE.csv` has 13 unresolved records (blank human decision fields). **0 of 13 IDs intersect the frozen primary cohort or locked split**; `simple_363` is absent from the primary cohort. No labels were modified. CRC results are therefore not marked provisional due to unresolved-label intersection; if a future versioned adjudication changes cohort labels, results would require regeneration. See `reports/phase3/PHASE3_METHODOLOGY_READINESS.md`.

## 2. Probability calibration comparison (training OOF only)

Calibrators were compared using **group-disjoint 5-fold CV on the 1,215 LightGBM C training OOF predictions**, reusing the exact shared Phase 2 training folds (`group_id_near_0.9`; no group overlap; both classes per fold). Calibration labels and test labels were never used for calibrator fitting or selection. Metrics: lower Brier Score and Log Loss are better; ECE uses fixed 10 equal-width bins on [0,1] with the final bin closed at 1.0. Log Loss clips exact 0/1 probabilities at `1e-15` only internally for numerical stability.

| Method | CV Brier (pooled) | CV Log Loss (pooled) | CV ECE (pooled) | Fold Brier mean ± std | Fold Log Loss mean ± std | Fold ECE mean ± std | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw predicted probabilities (no calibration) | 0.149307 | 0.462969 | 0.136935 | 0.149295 ± 0.012745 | 0.462930 ± 0.033915 | 0.141629 ± 0.014315 | no |
| Platt Scaling | 0.124344 | 0.400554 | 0.018652 | 0.124329 ± 0.009873 | 0.400515 ± 0.026970 | 0.058964 ± 0.010871 | yes |
| Isotonic Regression | 0.127363 | 0.487571 | 0.021617 | 0.127343 ± 0.011297 | 0.487510 ± 0.108857 | 0.057199 ± 0.015426 | no |

**Selected calibrator: Platt Scaling** (method key `platt`). Selection rule: Lowest grouped-CV pooled Brier score; tie-break lower pooled log loss, then lower pooled ECE, then fixed method order raw < platt < isotonic. Platt Scaling improved CV Brier from 0.149307 (raw) to 0.124344 and Log Loss from 0.462969 to 0.400554; isotonic improved Brier to 0.127363 and ECE to 0.021617 but had worse Log Loss (0.487571) and fold-level log-loss variance than Platt. Raw probabilities were miscalibrated (ECE 0.136935).

The frozen Platt calibrator was fitted only on all 1,215 training OOF predictions/actual training labels (`coef=0.958077`, `intercept=-0.969058`, logit-clipped input with `eps=1e-6`, L2 logistic `C=1.0`). It is saved at `models/phase3/selected_calibrator.joblib` (SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`) and was applied without refitting to the 608 calibration raw predictions and 608 locked-test raw predictions. Calibration and test prediction files contain no `y_loss`; the locked test remains label-free.

Reliability curves/bins: `results/phase3/calibration_reliability_curves.csv`; diagram: `reports/phase3/calibration_reliability_diagram.png`.

### Raw vs calibrated score distributions on the calibration partition

| Score | Mean | Std | Min | P05 | P25 | Median | P75 | P95 | Max | Unique values |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.3906 | 0.2757 | 0.0377 | 0.0872 | 0.1546 | 0.2795 | 0.6135 | 0.9102 | 0.9804 | 608 |
| Calibrated | 0.2492 | 0.2387 | 0.0167 | 0.0385 | 0.0694 | 0.1328 | 0.3714 | 0.7774 | 0.9415 | 608 |

Full quantile summary: `results/phase3/score_distribution_summary.csv`; equal-width histogram: `results/phase3/score_distribution_histogram.csv`. Calibration is a monotone rescaling and reduced the mean score from 0.3906 to 0.2492 (observed calibration failure rate 25.99%), but calibrated probabilities alone do not establish CRC risk control.

## 3. Conformal Risk Control results (calibration partition only)

Execution rule: execute when calibrated `p_fail <= lambda`. Candidate thresholds are all unique unrounded calibrated calibration scores plus `1.0` for full coverage; ties are all selected together at their score; no score rounding is performed. The loss is bounded and non-decreasing in `lambda`.

- **Prespecified row-level loss (primary specification):** `L_i(lambda) = 1[p_i <= lambda] * y_loss_i`, `n = 608`, corrected bound `(1 + sum_i L_i(lambda)) / (n + 1) <= alpha`.
- **Defensible group-level alternative:** `L_g(lambda) = mean_{i in g} (1[p_i <= lambda] * y_loss_i)`, one unit per `group_id_near_0.9` group, `n = 573` groups. This targets a group-uniform within-group expected loss and is reported separately; it does not silently change the row-level estimand.
- The corrected bound targets expected bounded **joint** execution-failure loss. Conditional failure rate among executed calls is a different ratio and is **not** guaranteed to be <= alpha.

### Prespecified row-level CRC across alpha

| Alpha | Selected lambda | Executed | Coverage | Executed failures | Empirical joint risk (executed failures / 608) | CRC corrected bound | Conditional failure rate (executed failures / executed) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 0.060124 | 104 | 0.1711 | 5 | 0.008224 | 0.009852 | 0.0481 |
| 0.025 | 0.093116 | 223 | 0.3668 | 14 | 0.023026 | 0.024631 | 0.0628 |
| 0.050 | 0.178559 | 352 | 0.5789 | 29 | 0.047697 | 0.049261 | 0.0824 |
| 0.100 | 0.367861 | 455 | 0.7484 | 59 | 0.097039 | 0.098522 | 0.1297 |

At primary `alpha = 0.05`, the selected row-level threshold is **lambda = 0.178559**, executing **352/608** calls (**57.8947% coverage**), with **29 executed failures**, empirical joint risk **0.047697**, corrected bound **0.049261 <= 0.05**, and **conditional failure rate 0.0824** (which exceeds 0.05 and is not guaranteed by the joint bound).

### Group-level CRC alternative across alpha

| Alpha | Selected lambda | Executed | Coverage | Executed failures | Group-mean unit loss | Row-weighted joint risk | CRC corrected bound (n=573 groups) | Conditional failure rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 0.060124 | 104 | 0.1711 | 5 | 0.007853 | 0.008224 | 0.009582 | 0.0481 |
| 0.025 | 0.081736 | 196 | 0.3224 | 13 | 0.021815 | 0.021382 | 0.023519 | 0.0663 |
| 0.050 | 0.175017 | 351 | 0.5773 | 28 | 0.047993 | 0.046053 | 0.049652 | 0.0798 |
| 0.100 | 0.352722 | 449 | 0.7385 | 56 | 0.096859 | 0.092105 | 0.098432 | 0.1247 |

At primary `alpha = 0.05`, the group-level policy selects **lambda = 0.175017** (351/608 executed, 57.7303% coverage, 28 failures, group-mean unit loss 0.047993, corrected bound 0.049652, conditional failure rate 0.0798). The selected thresholds are close for row/group units; the group-unit guarantee is the more defensible finite-sample statement because groups are the group-disjoint split units. Full result tables: `results/phase3/crc_threshold_results.csv` and `results/phase3/crc_execution_risk_metrics.json`.

### Required assumptions and scope of the guarantee

1. LightGBM C and the selected Platt calibrator are frozen before calibration threshold selection; the calibrator was fitted only on training OOF data.
2. Calibration units are exchangeable/independent with future deployment units under no shift. For row-level CRC this requires an explicit row exchangeability assumption that is not established because near-duplicate groups remain within calibration; for group-level CRC it applies to whole near-duplicate groups. Category composition drift (e.g., `live_simple`) could violate exchangeability.
3. Ties are handled deterministically by threshold inclusion (`score <= lambda`), with no score rounding.
4. The guarantee is on expected bounded joint execution-failure loss, not on the conditional failure rate among executed calls and not on tool-execution accuracy conditional on execution.

## 4. Category-wise descriptive diagnostics (calibration partition only, post hoc)

Category labels are used descriptively on the calibration partition only; category information was **not** used to tune or constrain the CRC threshold. Metrics are computed only when `n >= 20` and both classes have at least 5 calibration rows; otherwise they are explicitly suppressed. `live_parallel` and `live_parallel_multiple` are sparse categories and flagged.

| Category | n | Failures (rate) | Raw mean | Cal mean | Raw Brier | Cal Brier | Raw LogLoss | Cal LogLoss | Raw ECE | Cal ECE | Primary executed (coverage) | Primary cond. failure rate | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `java` | 18 | 14 (0.778) | 0.538 | 0.396 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: sample_size_below_20_suppressed |
| `javascript` | 11 | 8 (0.727) | 0.626 | 0.480 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: sample_size_below_20_suppressed |
| `live_multiple` | 268 | 82 (0.306) | 0.394 | 0.256 | 0.1343 | 0.1305 | 0.4216 | 0.4071 | 0.1023 | 0.0796 | 150 (0.560) | 0.0867 | computed |
| `live_parallel` | 5 | 3 (0.600) | 0.510 | 0.360 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: sparse_category_small_sample_suppressed |
| `live_parallel_multiple` | 9 | 5 (0.556) | 0.555 | 0.418 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: sparse_category_small_sample_suppressed |
| `live_simple` | 80 | 23 (0.287) | 0.427 | 0.271 | 0.1629 | 0.1433 | 0.4954 | 0.4382 | 0.1579 | 0.0741 | 41 (0.512) | 0.0732 | computed |
| `multiple` | 42 | 4 (0.095) | 0.302 | 0.169 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: minority_class_count_below_5_suppressed |
| `parallel` | 43 | 7 (0.163) | 0.361 | 0.220 | 0.1263 | 0.0842 | 0.4121 | 0.2948 | 0.2061 | 0.0925 | 28 (0.651) | 0.0357 | computed |
| `parallel_multiple` | 39 | 8 (0.205) | 0.405 | 0.257 | 0.1895 | 0.1341 | 0.5507 | 0.4290 | 0.2582 | 0.1700 | 22 (0.564) | 0.1364 | computed |
| `simple` | 93 | 4 (0.043) | 0.319 | 0.179 | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | suppressed: minority_class_count_below_5_suppressed |

Sparse categories (`live_parallel`, `live_parallel_multiple`) have very small calibration cells (n=5 and n=9 respectively) and must not be used to support category-specific guarantees; `java` (n=18), `javascript` (n=11), and low-positive-count categories are also suppressed from metric claims. Full table: `results/phase3/category_wise_descriptive_diagnostics.csv`.

## 5. Group-level exchangeability assessment

- Calibration rows: **608**; unique `group_id_near_0.9` groups: **573**; multi-observation groups: **32** (67 rows); maximum group size: **3**.
- Group-size distribution: size 1: 541, size 2: 29, size 3: 3.
- Groups with mixed `y_loss` labels: **5** (`near09_00160`, `near09_00285`, `near09_01279`, `near09_01500`, `near09_01534`).
- Within-group raw score range among multi-member groups: median 0.0867, max 0.4899; within-group calibrated score range: median 0.0442, max 0.4358. All 32 multi-member groups show non-zero raw and calibrated score variation; both scores and loss labels vary within near-duplicate groups.
- **Assessment:** the split is group-disjoint across partitions, but rows within the 32 multi-row calibration groups are not independent; therefore the row-level CRC formula is reported as specified with an explicit row-exchangeability caveat and is not claimed as an unqualified row-level finite-sample guarantee. The group-unit formulation uses the 573 groups as exchangeable calibration units and provides a technically defensible group-level guarantee under whole-group exchangeability. It does not automatically imply a row-weighted or conditional failure-rate guarantee. Full audit: `results/phase3/group_exchangeability_audit.json`, `results/phase3/calibration_group_summary.csv`, and `results/phase3/calibration_multi_member_groups.csv`.

## 6. Artifacts and methodological limitations

Key Phase 3 artifacts: calibrator metadata/model under `models/phase3/`; calibration CV/comparison/reliability outputs, raw and calibrated calibration/test prediction files (no labels), CRC threshold results, execution-risk metrics, score distributions, category diagnostics, methodology readiness report, group audit, pre-flight audit, and SHA-256 manifest under `results/phase3/` and `reports/phase3/`. The existing Phase 2 artifacts and frozen inputs were hash-verified unchanged.

Limitations: (1) calibration partition n=608 with only 32 multi-row groups and five mixed-label groups; (2) unresolved human adjudications remain open (13 records) though none intersect this frozen primary cohort; (3) row-level exchangeability is not established under near-duplicate clustering and category composition differences such as `live_simple`; (4) sparse categories (`live_parallel`, `live_parallel_multiple`) and small cells limit category inference; (5) the CRC guarantee is on the joint execution-failure loss under frozen-model/frozen-calibrator exchangeability assumptions, not on conditional failure rate among executed calls; (6) no probability calibration can substitute for exchangeability or distribution-shift assumptions; (7) final locked-test evaluation, and any policy selection based on test data, remain prohibited and unperformed in this phase.

## 7. Reproducibility and no locked-test evaluation

No test labels were loaded during calibration, CRC, or diagnostics; no test performance, confusion matrix, AP, ROC-AUC, precision, recall, or F1 was computed. Locked-test predictions remain label-free. Final locked-test evaluation remains pending. All artifacts are listed with SHA-256 hashes in `results/phase3/manifest.json`.
