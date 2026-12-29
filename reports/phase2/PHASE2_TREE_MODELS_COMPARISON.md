# Phase 2 Tree Models Comparison: Logistic Regression, Random Forest, and LightGBM

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Scope:** Complete Phase 2 training, grouped-CV evaluation, and cross-algorithm comparison for Random Forest and LightGBM against existing Logistic Regression.  
**Status:** All six tree-model experiments completed; locked test predictions saved; calibration labels not used for tuning; **no test performance computed or inspected**; no probability calibration, threshold selection, or CRC implemented.

## 1. Protocol and input verification

| Input / invariant | Verified value |
|---|---|
| Primary cohort | `data/processed/phase2_official_ast_v1.csv`; 2,431 rows; 1,838 `y_loss=0`; 593 `y_loss=1`; SHA-256 `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Locked split | `data/processed/phase2_official_ast_split_v1.csv`; train 1,215 / calibration 608 / test 608; SHA-256 `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| Split label role mapping | source `validation` -> canonical `calibration`; `results/phase2/split_metadata.json` SHA-256 `eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2` |
| Shared CV folds | Exact Logistic Regression `cv_fold_assignments.csv` reused; SHA-256 `9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27`; 5 folds; 1,215 training rows; no group overlap inside/across folds |
| Feature configurations | Canonical A (7), B (12), C (18) from `src/phase2_common.py`; forbidden-predictor assertion passed before every feature matrix |
| Preprocessing | `ColumnTransformer` + `SimpleImputer(strategy='median')` only for RF/LGBM; fitted inside each CV training fold and full training partition; no `StandardScaler`, no zero replacement |
| Frozen data and Logistic Regression preservation | Dataset, split, fold, and LR artifact hashes verified unchanged before and after each tree training run; existing LR artifacts were read-only in this task |
| Environment | Python 3.13; scikit-learn 1.8.0; LightGBM 4.7.0; NumPy 2.3.4; pandas 2.3.3; joblib 1.5.3 |

Primary selection metric was mean CV Average Precision (AP) across the exact five shared grouped folds on the training partition only. Precision, recall, and F1 use a fixed threshold of 0.50 with `zero_division=0`; no threshold optimization was performed. Standard deviations are sample standard deviations (`ddof=1`) across the five folds.

## 2. Aggregate comparison

| Algorithm | Features | Mean CV AP | Std CV AP | Mean ROC-AUC | Mean Precision@0.50 | Mean Recall@0.50 | Mean F1@0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | A | 0.6238 | 0.1002 | 0.8017 | 0.4719 | 0.7247 | 0.5712 |
| Logistic Regression | B | 0.6658 | 0.0865 | 0.8156 | 0.7752 | 0.4217 | 0.5433 |
| Logistic Regression | C | 0.6700 | 0.0794 | 0.8291 | 0.5172 | 0.7144 | 0.5986 |
| Random Forest | A | 0.6306 | 0.0721 | 0.8126 | 0.6109 | 0.5854 | 0.5958 |
| Random Forest | B | 0.6558 | 0.0707 | 0.8192 | 0.5920 | 0.5925 | 0.5915 |
| Random Forest | C | 0.6821 | 0.0748 | 0.8346 | 0.7066 | 0.4737 | 0.5623 |
| LightGBM | A | 0.6392 | 0.0821 | 0.8150 | 0.5215 | 0.7214 | 0.6052 |
| LightGBM | B | 0.6778 | 0.0710 | 0.8203 | 0.5337 | 0.7142 | 0.6107 |
| LightGBM | C | 0.6857 | 0.0474 | 0.8319 | 0.5422 | 0.7108 | 0.6150 |

Additional secondary metrics (mean ± sample std across folds):

| Algorithm | Features | ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 | Balanced accuracy | Log loss | Brier score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | A | 0.8017 ± 0.0380 | 0.4719 ± 0.0616 | 0.7247 ± 0.0618 | 0.5712 ± 0.0634 | 0.7358 ± 0.0503 | 0.5820 ± 0.1383 | 0.1688 ± 0.0143 |
| Logistic Regression | B | 0.8156 ± 0.0270 | 0.7752 ± 0.1586 | 0.4217 ± 0.0178 | 0.5433 ± 0.0543 | 0.6893 ± 0.0261 | 0.4519 ± 0.1149 | 0.1255 ± 0.0171 |
| Logistic Regression | C | 0.8291 ± 0.0120 | 0.5172 ± 0.0467 | 0.7144 ± 0.0350 | 0.5986 ± 0.0308 | 0.7527 ± 0.0206 | 0.5497 ± 0.1313 | 0.1574 ± 0.0086 |
| Random Forest | A | 0.8126 ± 0.0408 | 0.6109 ± 0.0729 | 0.5854 ± 0.0417 | 0.5958 ± 0.0425 | 0.7334 ± 0.0266 | 0.4467 ± 0.0443 | 0.1406 ± 0.0179 |
| Random Forest | B | 0.8192 ± 0.0315 | 0.5920 ± 0.0595 | 0.5925 ± 0.0226 | 0.5915 ± 0.0385 | 0.7321 ± 0.0232 | 0.4365 ± 0.0403 | 0.1376 ± 0.0158 |
| Random Forest | C | 0.8346 ± 0.0350 | 0.7066 ± 0.0967 | 0.4737 ± 0.0465 | 0.5623 ± 0.0281 | 0.7040 ± 0.0161 | 0.3984 ± 0.0366 | 0.1243 ± 0.0133 |
| LightGBM | A | 0.8150 ± 0.0445 | 0.5215 ± 0.0516 | 0.7214 ± 0.0499 | 0.6052 ± 0.0522 | 0.7578 ± 0.0393 | 0.4916 ± 0.0533 | 0.1592 ± 0.0212 |
| LightGBM | B | 0.8203 ± 0.0390 | 0.5337 ± 0.0505 | 0.7142 ± 0.0476 | 0.6107 ± 0.0499 | 0.7601 ± 0.0363 | 0.4787 ± 0.0482 | 0.1540 ± 0.0177 |
| LightGBM | C | 0.8319 ± 0.0263 | 0.5422 ± 0.0422 | 0.7108 ± 0.0374 | 0.6150 ± 0.0404 | 0.7622 ± 0.0292 | 0.4629 ± 0.0339 | 0.1493 ± 0.0127 |

Training OOF aggregate diagnostics (saved OOF predictions, not used to alter selected hyperparameters):

| Algorithm | Features | OOF AP | OOF ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | A | 0.5910 | 0.8019 |
| Logistic Regression | B | 0.6488 | 0.8173 |
| Logistic Regression | C | 0.6495 | 0.8283 |
| Random Forest | A | 0.6149 | 0.8108 |
| Random Forest | B | 0.6368 | 0.8177 |
| Random Forest | C | 0.6643 | 0.8331 |
| LightGBM | A | 0.6174 | 0.8126 |
| LightGBM | B | 0.6540 | 0.8190 |
| LightGBM | C | 0.6682 | 0.8301 |

Note: aggregate OOF metrics concatenate held-out fold predictions from five separately fitted fold models and are a different summary from the mean of per-fold metrics; they are reported only as additional training diagnostics. No calibration or test performance was calculated.

## 3. Fold-level results (selected hyperparameters)

| Algorithm | Features | Fold | Valid rows | Valid positives | AP | ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | A | 0 | 243 | 57 | 0.7173 | 0.8463 | 0.4835 | 0.7719 | 0.5946 |
| Logistic Regression | A | 1 | 244 | 58 | 0.4804 | 0.7708 | 0.4130 | 0.6552 | 0.5067 |
| Logistic Regression | A | 2 | 242 | 57 | 0.6389 | 0.7590 | 0.4086 | 0.6667 | 0.5067 |
| Logistic Regression | A | 3 | 243 | 58 | 0.5702 | 0.8334 | 0.5542 | 0.7931 | 0.6525 |
| Logistic Regression | A | 4 | 243 | 57 | 0.7119 | 0.7991 | 0.5000 | 0.7368 | 0.5957 |
| Logistic Regression | B | 0 | 243 | 57 | 0.7372 | 0.8494 | 0.8000 | 0.4211 | 0.5517 |
| Logistic Regression | B | 1 | 244 | 58 | 0.5589 | 0.7863 | 0.6389 | 0.3966 | 0.4894 |
| Logistic Regression | B | 2 | 242 | 57 | 0.7144 | 0.8004 | 0.9259 | 0.4386 | 0.5952 |
| Logistic Regression | B | 3 | 243 | 58 | 0.5850 | 0.8388 | 0.5854 | 0.4138 | 0.4848 |
| Logistic Regression | B | 4 | 243 | 57 | 0.7333 | 0.8032 | 0.9259 | 0.4386 | 0.5952 |
| Logistic Regression | C | 0 | 243 | 57 | 0.7181 | 0.8446 | 0.4944 | 0.7719 | 0.6027 |
| Logistic Regression | C | 1 | 244 | 58 | 0.5854 | 0.8117 | 0.4824 | 0.7069 | 0.5734 |
| Logistic Regression | C | 2 | 242 | 57 | 0.7347 | 0.8299 | 0.4756 | 0.6842 | 0.5612 |
| Logistic Regression | C | 3 | 243 | 58 | 0.5813 | 0.8339 | 0.5797 | 0.6897 | 0.6299 |
| Logistic Regression | C | 4 | 243 | 57 | 0.7305 | 0.8253 | 0.5541 | 0.7193 | 0.6260 |
| Random Forest | A | 0 | 243 | 57 | 0.7127 | 0.8535 | 0.6379 | 0.6491 | 0.6435 |
| Random Forest | A | 1 | 244 | 58 | 0.5190 | 0.7660 | 0.5238 | 0.5690 | 0.5455 |
| Random Forest | A | 2 | 242 | 57 | 0.6412 | 0.7771 | 0.5517 | 0.5614 | 0.5565 |
| Random Forest | A | 3 | 243 | 58 | 0.6147 | 0.8520 | 0.6364 | 0.6034 | 0.6195 |
| Random Forest | A | 4 | 243 | 57 | 0.6655 | 0.8146 | 0.7045 | 0.5439 | 0.6139 |
| Random Forest | B | 0 | 243 | 57 | 0.7234 | 0.8522 | 0.6140 | 0.6140 | 0.6140 |
| Random Forest | B | 1 | 244 | 58 | 0.5568 | 0.7799 | 0.5156 | 0.5690 | 0.5410 |
| Random Forest | B | 2 | 242 | 57 | 0.6710 | 0.7929 | 0.5574 | 0.5965 | 0.5763 |
| Random Forest | B | 3 | 243 | 58 | 0.6126 | 0.8432 | 0.6000 | 0.5690 | 0.5841 |
| Random Forest | B | 4 | 243 | 57 | 0.7151 | 0.8277 | 0.6731 | 0.6140 | 0.6422 |
| Random Forest | C | 0 | 243 | 57 | 0.7610 | 0.8679 | 0.8276 | 0.4211 | 0.5581 |
| Random Forest | C | 1 | 244 | 58 | 0.5770 | 0.7770 | 0.5849 | 0.5345 | 0.5586 |
| Random Forest | C | 2 | 242 | 57 | 0.7101 | 0.8306 | 0.7429 | 0.4561 | 0.5652 |
| Random Forest | C | 3 | 243 | 58 | 0.6346 | 0.8531 | 0.6341 | 0.4483 | 0.5253 |
| Random Forest | C | 4 | 243 | 57 | 0.7277 | 0.8444 | 0.7436 | 0.5088 | 0.6042 |
| LightGBM | A | 0 | 243 | 57 | 0.7112 | 0.8450 | 0.5714 | 0.7719 | 0.6567 |
| LightGBM | A | 1 | 244 | 58 | 0.5128 | 0.7646 | 0.4634 | 0.6552 | 0.5429 |
| LightGBM | A | 2 | 242 | 57 | 0.6152 | 0.7695 | 0.4699 | 0.6842 | 0.5571 |
| LightGBM | A | 3 | 243 | 58 | 0.6453 | 0.8589 | 0.5641 | 0.7586 | 0.6471 |
| LightGBM | A | 4 | 243 | 57 | 0.7114 | 0.8372 | 0.5385 | 0.7368 | 0.6222 |
| LightGBM | B | 0 | 243 | 57 | 0.7418 | 0.8541 | 0.5789 | 0.7719 | 0.6617 |
| LightGBM | B | 1 | 244 | 58 | 0.5683 | 0.7658 | 0.4878 | 0.6897 | 0.5714 |
| LightGBM | B | 2 | 242 | 57 | 0.6749 | 0.7950 | 0.4872 | 0.6667 | 0.5630 |
| LightGBM | B | 3 | 243 | 58 | 0.6640 | 0.8551 | 0.5946 | 0.7586 | 0.6667 |
| LightGBM | B | 4 | 243 | 57 | 0.7399 | 0.8317 | 0.5200 | 0.6842 | 0.5909 |
| LightGBM | C | 0 | 243 | 57 | 0.7181 | 0.8368 | 0.5467 | 0.7193 | 0.6212 |
| LightGBM | C | 1 | 244 | 58 | 0.6106 | 0.7946 | 0.4872 | 0.6552 | 0.5588 |
| LightGBM | C | 2 | 242 | 57 | 0.7102 | 0.8211 | 0.5128 | 0.7018 | 0.5926 |
| LightGBM | C | 3 | 243 | 58 | 0.6674 | 0.8656 | 0.5867 | 0.7586 | 0.6617 |
| LightGBM | C | 4 | 243 | 57 | 0.7225 | 0.8414 | 0.5775 | 0.7193 | 0.6406 |

Fold composition is identical for all nine algorithm/configuration runs: fold 0 = 243 rows (57 positives), fold 1 = 244 (58), fold 2 = 242 (57), fold 3 = 243 (58), fold 4 = 243 (57). Full metrics including balanced accuracy, log loss, and Brier score are in `results/phase2/tree_models_fold_metrics.csv`.

## 4. Selected hyperparameters

**Logistic Regression (existing, unmodified):**

- Config A: `C=100`, `class_weight=balanced`, `max_iter=5000`
- Config B: `C=100`, `class_weight=None`, `max_iter=5000`
- Config C: `C=10`, `class_weight=balanced`, `max_iter=5000`

**Random Forest:** fixed estimator parameters `random_state=42`, `n_jobs=1`; `RandomizedSearchCV(n_iter=25, cv=5 shared folds, random_state=42)` per feature configuration.

- Config A: `{"class_weight": "balanced", "criterion": "entropy", "max_depth": 30, "max_features": "sqrt", "min_samples_leaf": 4, "min_samples_split": 2, "n_estimators": 300}`
- Config B: `{"class_weight": "balanced", "criterion": "entropy", "max_depth": 30, "max_features": "sqrt", "min_samples_leaf": 4, "min_samples_split": 2, "n_estimators": 300}`
- Config C: `{"class_weight": null, "criterion": "entropy", "max_depth": 30, "max_features": "sqrt", "min_samples_leaf": 2, "min_samples_split": 5, "n_estimators": 500}`

**LightGBM (4.7.0):** fixed estimator parameters `objective=binary`, `subsample_freq=1`, `random_state=42`, `verbosity=-1`, `n_jobs=1`, `deterministic=True`; `RandomizedSearchCV(n_iter=30, cv=5 shared folds, random_state=42)` per feature configuration. `class_weight` was not combined with `is_unbalance` or `scale_pos_weight`.

- Config A: `{"class_weight": "balanced", "colsample_bytree": 0.7, "learning_rate": 0.05, "max_depth": 3, "min_child_samples": 10, "n_estimators": 100, "num_leaves": 31, "reg_alpha": 0, "reg_lambda": 0.1, "subsample": 0.7}`
- Config B: `{"class_weight": "balanced", "colsample_bytree": 0.7, "learning_rate": 0.05, "max_depth": 3, "min_child_samples": 10, "n_estimators": 100, "num_leaves": 31, "reg_alpha": 0, "reg_lambda": 0.1, "subsample": 0.7}`
- Config C: `{"class_weight": "balanced", "colsample_bytree": 0.7, "learning_rate": 0.05, "max_depth": 3, "min_child_samples": 10, "n_estimators": 100, "num_leaves": 31, "reg_alpha": 0, "reg_lambda": 0.1, "subsample": 0.7}`

All selected values lie within their specified search spaces. LightGBM `subsample_freq=1` was set so the sampled `subsample` parameter takes effect. Hyperparameter selection used only training-partition grouped-CV AP; calibration and test labels were never used.

## 5. Feature-configuration comparison

- **Logistic Regression:** mean AP A 0.6238 -> B 0.6658 (B-A +0.0420; B>A in 5/5 folds) -> C 0.6700 (C-B +0.0043; C>B in 2/5 folds; C-A +0.0463; C>A in 5/5 folds). Mean ROC-AUC A 0.8017 -> B 0.8156 -> C 0.8291.
- **Random Forest:** mean AP A 0.6306 -> B 0.6558 (B-A +0.0252; B>A in 4/5 folds) -> C 0.6821 (C-B +0.0263; C>B in 5/5 folds; C-A +0.0515; C>A in 5/5 folds). Mean ROC-AUC A 0.8126 -> B 0.8192 -> C 0.8346.
- **LightGBM:** mean AP A 0.6392 -> B 0.6778 (B-A +0.0386; B>A in 5/5 folds) -> C 0.6857 (C-B +0.0080; C>B in 3/5 folds; C-A +0.0466; C>A in 5/5 folds). Mean ROC-AUC A 0.8150 -> B 0.8203 -> C 0.8319.

**Do schema features improve performance?** Moving from A (uncertainty only) to B (adding five schema/argument consistency features) improved mean CV AP for all three algorithms: Logistic Regression +0.0420 (5/5 folds), Random Forest +0.0252 (4/5 folds), LightGBM +0.0386 (5/5 folds). This is a consistent descriptive direction, though it is not a formal significance claim and schema-derived features may act as rubric proxies (see `FEATURE_CONFIGURATIONS.md`).

**Does the reduced 18-feature configuration add meaningful improvement?** Relative to B, C improved mean CV AP for Random Forest by +0.0263 (5/5 folds), for LightGBM by +0.0080 (3/5 folds), and for Logistic Regression by +0.0043 (2/5 folds). The gain is clearest for Random Forest; for LightGBM and Logistic Regression it is small and inconsistent across folds. Configuration C also includes length, call-count, schema complexity, argument-count ratio, and query-tool cosine features that are flagged as potential benchmark artifacts/rubric proxies; C is not automatically deployable. Across algorithms, C is the highest-mean-AP configuration, but the incremental C-over-B gain is best described as modest/mixed rather than uniformly meaningful; configuration B offers an intermediate performance/feature-parsimony tradeoff (also subject to schema-feature caveats), and A is the narrowest uncertainty-only option.

**Are the differences between leading configurations meaningful or marginal?** The leading mean CV AP is LightGBM-C 0.6857; Random Forest-C is close (0.6821) and Logistic Regression-C is 0.6700. Given only five grouped folds and fold-level AP standard deviations of roughly 0.05-0.10, these small gaps should be treated as marginal descriptive differences, not definitive rankings or deployment evidence.

## 6. Algorithm comparison

- **Highest mean CV AP:** LightGBM configuration C (0.6857 ± 0.0474); highest mean CV ROC-AUC is Random Forest configuration C (0.8346).
- **Fold stability:** the lowest AP standard deviation across folds is LightGBM configuration C (0.0474); the lowest ROC-AUC standard deviation is Logistic Regression configuration C (0.0120). Per-algorithm AP standard deviations across A/B/C are: Logistic Regression A/B/C = 0.1002, 0.0865, 0.0794; Random Forest A/B/C = 0.0721, 0.0707, 0.0748; LightGBM A/B/C = 0.0821, 0.0710, 0.0474.
- **Performance vs variance:** LightGBM-C combines the highest mean CV AP with the lowest fold AP standard deviation among the nine runs; Random Forest-C is nearly tied in mean AP but has higher fold variance; Logistic Regression-C trails both with comparable-to-higher variance. No small AP gain comes with a visibly better variance trade-off for Random Forest or Logistic Regression.
- **Complexity justification:** LightGBM-C uses relatively compact shallow trees (`max_depth=3`, `n_estimators=100`) and shows the same selected hyperparameters across A/B/C in this search; Random Forest selected deeper/more trees (300-500 trees, `max_depth=30`) and does not surpass LightGBM-C in mean AP. Relative to Logistic Regression, the leading tree model's CV AP improvement is modest (about 0.016 absolute) and based on five folds; this does not by itself justify preferring a more complex model for final deployment. The best CV model is not necessarily the best final deployment model.

## 7. Category-wise training OOF diagnostics

Counts and failure rates below use the training partition only (1,215 rows). OOF AP is computed from saved training OOF predictions; it is descriptive and does not use calibration/test labels or performance. AP is suppressed when a category has a single class or fewer than 20 training samples or fewer than 5 samples in a class (minimum thresholds recorded in the CSV).

| Category | Train n | Train y=0 | Train y=1 | Train failure rate | OOF AP reporting |
|---|---:|---:|---:|---:|---|
| `java` | 49 | 15 | 34 | 69.39% | reported |
| `javascript` | 20 | 5 | 15 | 75.00% | reported |
| `live_multiple` | 502 | 369 | 133 | 26.49% | reported |
| `live_parallel` | 4 | 2 | 2 | 50.00% | suppressed (insufficient_sample_n=4_min_class=2) |
| `live_parallel_multiple` | 8 | 5 | 3 | 37.50% | suppressed (insufficient_sample_n=8_min_class=3) |
| `live_simple` | 124 | 91 | 33 | 26.61% | reported |
| `multiple` | 105 | 96 | 9 | 8.57% | reported |
| `parallel` | 92 | 70 | 22 | 23.91% | reported |
| `parallel_multiple` | 99 | 77 | 22 | 22.22% | reported |
| `simple` | 212 | 198 | 14 | 6.60% | reported |

Training OOF Average Precision by category (— = suppressed due to insufficient samples):

| Category | LR-A | LR-B | LR-C | RF-A | RF-B | RF-C | LGBM-A | LGBM-B | LGBM-C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `java` | 0.8719 | 0.8833 | 0.8796 | 0.8629 | 0.8668 | 0.8529 | 0.8712 | 0.8727 | 0.8584 |
| `javascript` | 0.6826 | 0.6727 | 0.6977 | 0.6820 | 0.7279 | 0.7651 | 0.7181 | 0.7449 | 0.7232 |
| `live_multiple` | 0.5861 | 0.6946 | 0.6849 | 0.6341 | 0.6785 | 0.7137 | 0.6269 | 0.7034 | 0.7161 |
| `live_parallel` | — | — | — | — | — | — | — | — | — |
| `live_parallel_multiple` | — | — | — | — | — | — | — | — | — |
| `live_simple` | 0.6690 | 0.6683 | 0.6640 | 0.7393 | 0.7016 | 0.6853 | 0.7227 | 0.6822 | 0.6937 |
| `multiple` | 0.4972 | 0.3743 | 0.4087 | 0.3612 | 0.3239 | 0.3116 | 0.4297 | 0.3464 | 0.4711 |
| `parallel` | 0.5983 | 0.6487 | 0.6111 | 0.6077 | 0.6288 | 0.5973 | 0.6055 | 0.6760 | 0.6455 |
| `parallel_multiple` | 0.7427 | 0.7374 | 0.7654 | 0.7578 | 0.7557 | 0.7641 | 0.7654 | 0.7995 | 0.7777 |
| `simple` | 0.4996 | 0.4531 | 0.4864 | 0.4554 | 0.4467 | 0.4677 | 0.4436 | 0.4524 | 0.4793 |

**Category observations:** Training category support is dominated by `live_multiple` (502 rows), `simple` (212), `live_simple` (124), and `multiple` (105), while `live_parallel` (4 rows) and `live_parallel_multiple` (8 rows) are too small for reliable AP and are suppressed. Across models, `multiple` and `simple` have lower OOF AP (roughly 0.31-0.50) despite low failure rates (9/105 = 8.57% and 14/212 = 6.60%), indicating weak ranking of the rare failure cases in those categories; `java` (34/49 = 69.39% failures) and `parallel_multiple` show relatively high OOF AP, while `live_multiple` improves from A to C for all algorithms. Per-category differences are descriptive only and have small per-category sample sizes in several categories.

**Descriptive partition category counts (no calibration/test performance computed):**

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

The earlier split audit found all 10 categories present in every partition, but flagged a composition difference for `live_simple` (train 10.21%, calibration 13.16%, test 6.58%; calibration-vs-test SMD +0.222) and very small `live_parallel` and `live_parallel_multiple` cells (n=4-6 and n=7-9 per partition). These are evaluation limitations; no calibration/test model performance was calculated here.

## 8. Artifacts and integrity

New model artifacts and prediction/result artifacts were created without overwriting Logistic Regression artifacts:

| Algorithm | Config | Model path | Model SHA-256 |
|---|---|---|---|
| Random Forest | A | `models/random_forest/A_random_forest.joblib` | `5a4586cba7b75f935ca5f3bf7590e93be296b2e5b9078cc6cc3a99f3668b6745` |
| Random Forest | B | `models/random_forest/B_random_forest.joblib` | `006fd3016b22d1836359a4a25b1ad70bd090cf46e79dcdb5394669e7c5ecd168` |
| Random Forest | C | `models/random_forest/C_random_forest.joblib` | `0095950b1f27dde25c9d957a1f2569928abdf2c5d0ea3081bd7768d436e3049e` |
| LightGBM | A | `models/lightgbm/A_lightgbm.joblib` | `4df040fb271776f5033592d1f96b580b4d748f62749c490b0e41cec98fd6d83c` |
| LightGBM | B | `models/lightgbm/B_lightgbm.joblib` | `e979a472223ee58ec26dbdf1849e2cf56b1465cd9ffeba6d24bb0e2957e1741a` |
| LightGBM | C | `models/lightgbm/C_lightgbm.joblib` | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |

- Random Forest models: `models/random_forest/{A,B,C}_random_forest.joblib`; results: `results/phase2/random_forest/` (`cv_fold_metrics.csv`, `hyperparameter_search_results.csv`, `selected_hyperparameters.json`, `feature_lists.json`, `fold_assignments.csv`, `oof_training_predictions.csv`, `calibration_predictions.csv`, `locked_test_predictions.csv`, `model_metadata.json`, `manifest.json`, `hashes.json`, plus `category_wise_oof_diagnostics.csv`).
- LightGBM models: `models/lightgbm/{A,B,C}_lightgbm.joblib`; results: `results/phase2/lightgbm/` (same required artifact set plus `category_wise_oof_diagnostics.csv`).
- Cross-algorithm outputs: `results/phase2/tree_models_comparison.csv`, `results/phase2/tree_models_fold_metrics.csv`, `results/phase2/tree_models_category_oof_diagnostics.csv`, `results/phase2/tree_models_category_counts.csv`.
- Prediction file schemas: OOF predictions contain `algorithm`, `config`, `id`, `y_loss`, `fold_id`, `raw_probability`; calibration and locked-test predictions contain only `algorithm`, `config`, `id`, `raw_probability` (no labels). Each of the three configurations covers every row of its respective partition exactly once.
- Existing Logistic Regression artifacts were hashed before and after tree training and verified unchanged. `results/phase2/random_forest/manifest.json` and `results/phase2/lightgbm/manifest.json` record SHA-256 inventories of all new artifacts.

## 9. Research limitations

- **Small dataset:** 2,431 total rows; only 1,215 training rows (287 positive / 928 negative), 608 calibration rows, and 608 locked test rows. Five-fold CV estimates are imprecise and small differences between models/configurations may not replicate.
- **Grouped cross-validation:** folds group by `group_id_near_0.9` to prevent near-duplicate leakage; this is appropriate but yields only five evaluation folds with varying fold difficulty (fold 1 is consistently hardest). No nested hyperparameter search was performed; the same folds were used for search and reported CV, so CV AP is mildly optimistic relative to nested CV.
- **Class imbalance:** only 593/2,431 = 24.39% of the cohort is `y_loss=1` (training 23.62%). `class_weight='balanced'`/`balanced_subsample` was selected in several configurations, which shifts the fixed-0.50 threshold precision/recall balance; raw probabilities are not probability-calibrated.
- **Benchmark category composition differences:** all 10 categories appear in every partition, but `live_simple` is compositionally imbalanced (calibration 80 rows vs test 40 rows; SMD +0.222) and the split was grouped rather than category-stratified. Aggregate CV does not guarantee equal category performance on later evaluation.
- **Small category sample sizes:** `live_parallel` (train n=4) and `live_parallel_multiple` (train n=8) are too small for reliable category-level AP; other categories also have limited positive counts. Category OOF AP is omitted where support is insufficient.
- **Potential benchmark-specific feature artifacts:** Configuration C includes schema/argument, prompt/generation length, call-count, and query-tool cosine features that may act as rubric proxies or benchmark artifacts, and Configuration B's schema-consistency features may also be correlated with label construction. Configuration C is explicitly caveated and not automatically deployable; no causal or deployment claim is made.
- **Raw probabilities are not calibrated:** Random Forest and LightGBM output raw scores; no Platt scaling, isotonic regression, or other probability calibration was performed in this task, so Brier/log-loss and fixed-threshold metrics should not be interpreted as calibrated deployment risk.
- **CV performance is not independent external-test performance:** locked test labels were not inspected and no test performance was computed. The best CV model is not necessarily the best final deployment model; model selection for deployment must wait for the pre-specified final evaluation and Phase 3 calibration/CRC work.
- Calibration labels were preserved for later CRC and were not used for training, tuning, or selection. Human adjudication of disputed records (including `simple_363`) remains pending from the earlier freeze audit.

## 10. Tests

Automated tests were added in `tests/test_phase2_random_forest.py` and `tests/test_phase2_lightgbm.py` (plus the existing project suite) covering frozen hashes, locked split/group separation, feature lists and forbidden predictors, exact Logistic Regression fold reuse, no group overlap within folds, fold-internal median imputation, all prediction row-coverage and no-label rules, finite [0,1] probabilities, model save/load consistency, fixed-random-state reproducibility, and absence of calibration/test label usage. Test outcome is recorded in the final execution summary.
