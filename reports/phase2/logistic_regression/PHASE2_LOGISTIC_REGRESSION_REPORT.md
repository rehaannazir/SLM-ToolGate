# Phase 2 Logistic Regression Report

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Experiment:** Phase 2 first supervised ML experiment - Logistic Regression (A/B/C)  
**Status:** COMPLETE - grouped CV on training partition; calibration preserved; locked test predictions generated; **no test performance computed or inspected**.

## 1. Dataset details

Primary frozen cohort only: `data/processed/phase2_official_ast_v1.csv`. No guard-sensitivity rows, guard-only rows, RELEVANCE rows, or master-dataset substitutions were used.

| Property | Value |
|---|---|
| Path | `data/processed/phase2_official_ast_v1.csv` |
| SHA-256 | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Rows | 2,431 |
| `y_loss=0` | 1,838 |
| `y_loss=1` | 593 |
| Positive rate | 0.2439 |
| Structural missingness | `schema_complexity`: 6, `argument_count_ratio`: 6, `query_tool_cosine`: 6 |
| Dataset manifest | `ac7060cfede1b9f636d2bb8ed5c5a28e14b76aeabafe05eb533c2aeff660bf25` (`split_status` in frozen manifest remains `not_executed`; split executed separately under this modeling phase) |

The frozen cohort and manifest were not modified. The locked split assignment was executed with the existing `src/prepare_phase2_grouped_split.py --mode execute` tool.

## 2. Split sizes and distributions

The executed split script labels the middle partition `validation`; for this and all future Phase 2 experiments that partition is the **calibration** partition. The mapping is recorded in `results/phase2/split_metadata.json`.

| Role | Source label | Rows | Fraction | `y_loss=0` | `y_loss=1` | Positive rate | Groups |
|---|---|---:|---:|---:|---:|---:|---:|
| train | `train` | 1,215 | 0.4998 | 928 | 287 | 0.2362 | 1,145 |
| calibration | `validation` | 608 | 0.2501 | 450 | 158 | 0.2599 | 573 |
| test | `test` | 608 | 0.2501 | 460 | 148 | 0.2434 | 578 |

- Split file: `data/processed/phase2_official_ast_split_v1.csv`  
- Split SHA-256: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`  
- Group key: `group_id_near_0.9`; random state: `42`; requested ratios: 50/25/25; zero group overlap: 0 groups crossing splits; pairwise overlaps: {'train_calibration': 0, 'train_test': 0, 'calibration_test': 0}.
- This split is locked and must be reused unchanged by Random Forest, LightGBM, and Phase 3 CRC.

### Category distributions by split

| Category | Train | Calibration | Test |
|---|---:|---:|---:|
| `java` | 49 | 18 | 28 |
| `javascript` | 20 | 11 | 12 |
| `live_multiple` | 502 | 268 | 272 |
| `live_parallel` | 4 | 5 | 6 |
| `live_parallel_multiple` | 8 | 9 | 7 |
| `live_simple` | 124 | 80 | 40 |
| `multiple` | 105 | 42 | 53 |
| `parallel` | 92 | 43 | 53 |
| `parallel_multiple` | 99 | 39 | 43 |
| `simple` | 212 | 93 | 94 |

## 3. Feature experiments

Feature definitions come from `src/phase2_common.py` and `reports/audits/FEATURE_CONFIGURATIONS.md`. The forbidden-predictor assertion `assert_no_forbidden_predictors()` ran before every feature matrix was created. No target, ground-truth, ID, raw-response, parser-gate, post-execution, grouping, or benchmark metadata was used as a predictor.

### Configuration A - Uncertainty only (7 features)

`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`

### Configuration B - Uncertainty + schema/argument consistency (12 features)

`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `argument_count_ratio`

### Configuration C - Reduced 18 features (caveated existing set)

`prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`

## 4. Hyperparameter search results

Grid: `C` in `[0.01, 0.1, 1, 10, 100]`; `class_weight` in `[None, balanced]`; `max_iter=5000`; `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the **training partition only** (1,215 rows, 1,145 groups), with identical fold assignments for A, B, and C. Preprocessing (`SimpleImputer(strategy='median')` -> `StandardScaler`) was fit inside each training fold and again on the full training partition only. Primary selection metric: Average Precision (AP).

### Selected hyperparameters

| Config | Features | C | class_weight | Selection metric |
|---|---:|---:|---|---|
| A | 7 | 100 | `balanced` | Average Precision |
| B | 12 | 100 | `None` | Average Precision |
| C | 18 | 10 | `balanced` | Average Precision |

Total grouped-CV fits: 3 configs x 5 C values x 2 class-weight options x 5 folds = 150 fold evaluations. All hyperparameter combinations evaluated: 30; full results are in `results/phase2/logistic_regression/cv_hyperparameter_results.csv` and `cv_search_results.json`.

## 5. CV metrics (selected hyperparameters)

### Mean and standard deviation across 5 grouped folds

| Config | average_precision | roc_auc | precision | recall | f1 | balanced_accuracy | log_loss | brier_score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.6238 ± 0.1002 | 0.8017 ± 0.0380 | 0.4719 ± 0.0616 | 0.7247 ± 0.0618 | 0.5712 ± 0.0634 | 0.7358 ± 0.0503 | 0.5820 ± 0.1383 | 0.1688 ± 0.0143 |
| B | 0.6658 ± 0.0865 | 0.8156 ± 0.0270 | 0.7752 ± 0.1586 | 0.4217 ± 0.0178 | 0.5433 ± 0.0543 | 0.6893 ± 0.0261 | 0.4519 ± 0.1149 | 0.1255 ± 0.0171 |
| C | 0.6700 ± 0.0794 | 0.8291 ± 0.0120 | 0.5172 ± 0.0467 | 0.7144 ± 0.0350 | 0.5986 ± 0.0308 | 0.7527 ± 0.0206 | 0.5497 ± 0.1313 | 0.1574 ± 0.0086 |

### Each fold's performance (selected hyperparameters)

#### Configuration A (C=100, class_weight=`balanced`)

| Fold | Valid rows | Valid positives | average_precision | roc_auc | precision | recall | f1 | balanced_accuracy | log_loss | brier_score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 243 | 57 | 0.7173 | 0.8463 | 0.4835 | 0.7719 | 0.5946 | 0.7596 | 0.4863 | 0.1582 |
| 1 | 244 | 58 | 0.4804 | 0.7708 | 0.4130 | 0.6552 | 0.5067 | 0.6824 | 0.6096 | 0.1856 |
| 2 | 242 | 57 | 0.6389 | 0.7590 | 0.4086 | 0.6667 | 0.5067 | 0.6847 | 0.5333 | 0.1804 |
| 3 | 243 | 58 | 0.5702 | 0.8334 | 0.5542 | 0.7931 | 0.6525 | 0.7966 | 0.8099 | 0.1678 |
| 4 | 243 | 57 | 0.7119 | 0.7991 | 0.5000 | 0.7368 | 0.5957 | 0.7555 | 0.4711 | 0.1518 |

#### Configuration B (C=100, class_weight=`None`)

| Fold | Valid rows | Valid positives | average_precision | roc_auc | precision | recall | f1 | balanced_accuracy | log_loss | brier_score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 243 | 57 | 0.7372 | 0.8494 | 0.8000 | 0.4211 | 0.5517 | 0.6944 | 0.3642 | 0.1115 |
| 1 | 244 | 58 | 0.5589 | 0.7863 | 0.6389 | 0.3966 | 0.4894 | 0.6633 | 0.4941 | 0.1492 |
| 2 | 242 | 57 | 0.7144 | 0.8004 | 0.9259 | 0.4386 | 0.5952 | 0.7139 | 0.3853 | 0.1161 |
| 3 | 243 | 58 | 0.5850 | 0.8388 | 0.5854 | 0.4138 | 0.4848 | 0.6610 | 0.6356 | 0.1380 |
| 4 | 243 | 57 | 0.7333 | 0.8032 | 0.9259 | 0.4386 | 0.5952 | 0.7139 | 0.3801 | 0.1128 |

#### Configuration C (C=10, class_weight=`balanced`)

| Fold | Valid rows | Valid positives | average_precision | roc_auc | precision | recall | f1 | balanced_accuracy | log_loss | brier_score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 243 | 57 | 0.7181 | 0.8446 | 0.4944 | 0.7719 | 0.6027 | 0.7650 | 0.4796 | 0.1562 |
| 1 | 244 | 58 | 0.5854 | 0.8117 | 0.4824 | 0.7069 | 0.5734 | 0.7352 | 0.5807 | 0.1706 |
| 2 | 242 | 57 | 0.7347 | 0.8299 | 0.4756 | 0.6842 | 0.5612 | 0.7259 | 0.4670 | 0.1536 |
| 3 | 243 | 58 | 0.5813 | 0.8339 | 0.5797 | 0.6897 | 0.6299 | 0.7664 | 0.7669 | 0.1593 |
| 4 | 243 | 57 | 0.7305 | 0.8253 | 0.5541 | 0.7193 | 0.6260 | 0.7709 | 0.4544 | 0.1473 |

## 6. Feature-configuration comparison and best configuration

| Config | Features | Selected C | Selected class_weight | Mean CV AP | Std CV AP | Mean ROC-AUC | Mean Log Loss |
|---|---:|---:|---|---:|---:|---:|---:|
| A | 7 | 100 | `balanced` | 0.6238 | 0.1002 | 0.8017 | 0.5820 |
| B | 12 | 100 | `None` | 0.6658 | 0.0865 | 0.8156 | 0.4519 |
| C | 18 | 10 | `balanced` | 0.6700 | 0.0794 | 0.8291 | 0.5497 |

**Best configuration by primary CV metric (Average Precision): `C`.** This ranking is based only on grouped CV on the training partition; calibration labels were not used for tuning and test performance was not computed or inspected. For Configuration C, rubric-proxy/correlation caveats from `FEATURE_CONFIGURATIONS.md` still apply; the comparison is diagnostic and does not by itself establish deployability.

## 7. Model artifacts

All fitted pipelines use scikit-learn `Pipeline`/`ColumnTransformer` with fold-internal median imputation and standard scaling. No preprocessing was fit on calibration or test data.

| Config | Model path | Model SHA-256 | Selected C | class_weight | Features |
|---|---|---|---:|---|---:|
| A | `models/logistic_regression/A_logistic_regression.joblib` | `44ee08cd20a466bd53da6ad95bbefae83514e5d4fc9e86a206f31bc7d5438593` | 100 | `balanced` | 7 |
| B | `models/logistic_regression/B_logistic_regression.joblib` | `71c229ba64f61b101ad8f141f194541bebbb2367a014288df1f2f3d107d17861` | 100 | `None` | 12 |
| C | `models/logistic_regression/C_logistic_regression.joblib` | `d85dbcddaaff8aa289cd5a3b43403867f425355f5f917fbca3e5c29cf1ea7774` | 10 | `balanced` | 18 |

Additional saved artifacts:

- `results/phase2/split_metadata.json` - locked split protocol, counts, category distributions, hashes
- `data/processed/phase2_official_ast_split_v1.csv` - deterministic split assignment (id, candidate_row_index, group_id_near_0.9, split)
- `results/phase2/logistic_regression/cv_fold_assignments.csv` - shared training folds (fold ids per training row)
- `results/phase2/logistic_regression/cv_fold_metrics.csv` - all fold-level CV metrics for all hyperparameter combinations
- `results/phase2/logistic_regression/cv_hyperparameter_results.csv` - mean/std CV metrics per hyperparameter combination
- `results/phase2/logistic_regression/cv_search_results.json` - full search results and selected hyperparameters
- `results/phase2/logistic_regression/selected_hyperparameters.json` - selected C/class_weight per config
- `results/phase2/logistic_regression/feature_lists.json` - exact feature lists A/B/C
- `results/phase2/logistic_regression/model_metadata.json` - model/dataset/split/preprocessing metadata and hashes
- `results/phase2/logistic_regression/experiment_summary.json` - overall summary (no test metrics)
- `results/phase2/logistic_regression/dataset_and_split_hashes.json` and `split_hashes.json` - hash traceability
- `models/logistic_regression/{A,B,C}_logistic_regression.joblib` - three fitted models
- `results/phase2/logistic_regression/{A,B,C}_training_oof_predictions.csv` - OOF risk scores for training rows
- `results/phase2/logistic_regression/{A,B,C}_calibration_predictions.csv` - calibration risk scores + labels preserved for CRC
- `results/phase2/logistic_regression/{A,B,C}_locked_test_predictions.csv` - locked test risk scores (no labels, no metrics)
- `results/phase2/logistic_regression/run_manifest.json` - SHA-256 inventory of generated artifacts

## 8. Automated tests

Automated tests are in `tests/test_phase2_logistic_regression.py` and cover feature selection, forbidden-feature rejection, zero group overlap, fold reproducibility/identical folds across configs, missing-value handling (median, not zero), model fitting, probability validity, model save/load consistency, and absence of calibration/test leakage. Test outcome: see `results/phase2_logistic_regression/pytest_results.txt` — **39 passed** (full project suite).

## 9. Limitations

- Only Logistic Regression was trained in this task; no Random Forest, LightGBM, calibration, or CRC was executed.
- Test labels were not used for tuning, metrics, or inspection; test generalization performance is intentionally unknown and must not be claimed.
- Calibration predictions are preserved for later conformal risk control; no Platt scaling, isotonic calibration, or CRC was implemented.
- The primary cohort contains only official AST labels from the frozen Phase 2 dataset; the 33 integrity-guard rows remain excluded from primary training (they are whole-response integrity failures, not official AST checker failures).
- Six structural-missing rows in the primary cohort involve `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine`; median imputation was fit inside training only and missing values were not replaced with zero. Imputation may lose information and is a documented limitation.
- Configuration C includes schema/argument and length/call-count/query-similarity features that may be rubric proxies or benchmark artifacts; its CV result is caveated and requires ablation/subgroup diagnostics before deployment claims.
- Cross-validation metrics are training-partition grouped CV estimates, not final locked-test estimates; no nested hyperparameter selection was performed.
- Human adjudication of disputed records (including `simple_363`) remains pending; no labels were altered.

## 10. Remaining work

- Train Random Forest and LightGBM on the exact same locked split and feature configurations A/B/C, reusing this split assignment and preprocessing discipline.
- Compare all algorithms on grouped CV AP and secondary metrics, with ablation/diagnostics for Configuration C.
- Perform Phase 3 probability calibration (e.g., Platt/isotonic) and conformal risk control using the preserved calibration partition and explicit safety/selective-execution objectives.
- Keep the locked test set untouched until the pre-specified final evaluation stage; report final test performance only then, with the pre-registered protocol.
- Resolve label-policy and human-adjudication issues before any final deployment claim.
