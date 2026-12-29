# Project Report Draft: Offline RiskGate and Comparative Analysis

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Report status:** Phase 4 completion plus Weeks 7-8 draft (RiskGate, offline replay, consolidated comparative analysis).  
**Frozen policy:** `group_crc_alpha_0.05`, loss unit `near_duplicate_groups`, `alpha = 0.05`, frozen `lambda = 0.17501723653727247`; execute iff calibrated `p_fail <= lambda`, otherwise abstain/escalate.  
**Reproducibility:** All values in this report are generated programmatically from frozen Phase 2-4 artifacts and from the Weeks 7-8 replay/comparison outputs by `python src/run_project_pipeline.py`. No model was retrained, no calibrator was refit, no feature/hyperparameter was changed, no threshold was tuned, and no Phase 2/3/4 artifact was modified.

> **Scope note.** Grouped cross-validation (CV), calibration-partition CRC, and locked-test results are distinct evidence scopes and are labeled separately throughout. The locked-test results are descriptive on one frozen test split; they do not prove a distribution-free coverage or risk-control guarantee. The ordinary CRC bound controls expected bounded joint execution-failure loss (or its group-level estimand) under stated exchangeability assumptions; it does **not** guarantee or directly control the conditional failure rate among executed calls.

## 1. Introduction and Problem Statement

Small language model (SLM) agents can call external tools with malformed names, incorrect arguments, or unsupported parameters. Executing every predicted tool call therefore risks propagating failures, while rejecting every call destroys utility. This project studies **selective tool execution**: a frozen predictive model estimates the probability that a proposed call will fail, a frozen probability calibrator maps that raw score to a calibrated failure probability, and a frozen conformal-risk-control (CRC) threshold decides whether to execute the call or abstain/escalate it.

The modeling target is the binary failure indicator `y_loss`, where `y_loss=1` denotes an incorrect tool call under the chosen evaluation label policy and `y_loss=0` denotes a correct call. For observation `i` with calibrated failure probability `p_i = p_fail(x_i)` and frozen threshold `lambda`, the execution rule is:

$$
\text{execute}_i(\lambda) = \mathbf{1}[p_i \le \lambda], \qquad
L_i(\lambda) = \mathbf{1}[p_i \le \lambda]\, y_{\text{loss},i}.
$$

The row-level CRC bound uses the finite-sample corrected risk estimator over `n` calibration rows:

$$
\hat{R}_n(\lambda) = \frac{1 + \sum_{i=1}^{n} L_i(\lambda)}{n + 1} \le \alpha.
$$

The primary frozen policy instead uses the group-level bounded loss over near-duplicate groups `g` with sizes `|g|`:

$$
L_g(\lambda) = \frac{1}{|g|} \sum_{i \in g} \mathbf{1}[p_i \le \lambda]\, y_{\text{loss},i},
\qquad
\hat{R}_{\text{group}}(\lambda) = \frac{1 + \sum_{g=1}^{G} L_g(\lambda)}{G + 1} \le \alpha.
$$

The primary policy is fixed at `alpha = 0.05`, `lambda = 0.17501723653727247`, and execute iff `p_fail <= lambda`. The decision is made by the offline `RiskGate` wrapper without calling external services or executing any tool call.

**Contributions of Weeks 7-8:**

- A reusable offline `RiskGate` in `src/gate/` around the frozen LightGBM Configuration C model and frozen Platt calibrator.
- Exact schema validation over the 18 Configuration C features, with explicit rejection of missing/unexpected features, non-finite/invalid values, and out-of-bounds values, while allowing only the three approved structurally missing features to pass to the frozen pipeline's fitted median imputer.
- An offline replay of all 608 locked-test records that reproduces the frozen Phase 4 primary-policy decisions with zero mismatches.
- Consolidated comparison tables covering nine algorithm/configuration models, three calibration methods, all-execute/raw-descriptive/group-CRC/row-CRC policies, and all ten benchmark categories.
- Required figures for model comparison, calibration comparison, risk-coverage curves, category failure rates, and category execution coverage.
- This reproducible report draft and a master runner `python src/run_project_pipeline.py`.

## 2. Background and Related Work

**Tool-call evaluation.** The Berkeley Function Calling Leaderboard (BFCL) evaluates function-calling outputs with category-aware checkers, including an Abstract Syntax Tree (AST) checker for function name and argument correctness. The frozen project cohort is derived from a Qwen2.5-3B-Instruct BFCL V5.2 run and uses official AST labels for the primary cohort. Because an AST label is an outcome observed after model generation, the predictive task must never use labels, raw responses, ground truth, IDs, grouping keys, or benchmark metadata as features.

**Selective execution and risk-coverage analysis.** Selective prediction trades coverage for risk: abstaining on uncertain calls can reduce failures but lowers the fraction of calls executed. Risk-coverage curves plot empirical selective risk or joint risk against coverage across thresholds. In this project, model-comparison risk-coverage curves use training out-of-fold (OOF) predictions only; locked-test points are descriptive and are never used to choose a threshold.

**Probability calibration.** A classifier's raw probability may be miscalibrated even when its ranking is strong. Platt scaling fits a logistic transform on the logit of the raw score:

$$
p_{\text{cal}} = \sigma\!\left(a \cdot \operatorname{logit}\!\left(\operatorname{clip}(p_{\text{raw}}, \varepsilon, 1-\varepsilon)\right) + b\right),
$$

with frozen fitted parameters for this project: `a = 0.958077118061037`, `b = -0.9690575522028143`, `eps = 1e-06` (fit only on training OOF predictions). Isotonic regression was evaluated as an alternative non-decreasing piecewise-constant calibrator but was not selected. Calibration is evaluated with Brier score, log loss, and expected calibration error (ECE; 10 equal-width `[0,1]` bins, closed at 1.0).

**Conformal risk control.** Split conformal risk control (Angelopoulos et al., *Conformal Risk Control*) selects the largest admissible threshold from exchangeable calibration data using a corrected empirical risk bound for a bounded, monotone-in-threshold loss. The theoretical guarantee depends on exchangeability of calibration and deployment units and on the frozen model/calibrator; it does not turn a single test evaluation into a proof of deployment safety. Near-duplicate questions motivate group-disjoint splitting and a group-level estimand, because rows within groups are not independent and row-level exchangeability is not established.

## 3. Dataset Preparation and EDA

### 3.1 Source data and frozen cohorts

The raw master contains **3975** rows and **54** columns for model `Qwen/Qwen2.5-3B-Instruct` (BFCL notebook version `5.2`, dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`). Evaluation types in the master are: AST 2500, RELEVANCE 1135, EXECUTION 240, and SQL 100. Of these, 3592 rows have defined labels and 383 rows lack labels (pending EXECUTION/SQL evaluators or incomplete relevance outputs); missing labels were never fabricated.

The primary official-AST cohort was frozen before modeling:

| Cohort / artifact | Rows | `y_loss=0` | `y_loss=1` | Notes |
|---|---:|---:|---:|---|
| Primary official AST (`phase2_official_ast_v1.csv`) | 2431 | 1838 | 593 | Official AST labels only; excludes 33 integrity-guard rows and 1 unresolved `simple_363` row |
| Guard-sensitivity cohort (`phase2_ast_guard_sensitivity_v1.csv`) | 2464 | 1838 | 626 | Primary official AST plus 33 integrity-guard rows; not the primary cohort |
| Guard-only export (`phase2_integrity_guard_v1.csv`) | 33 | 0 | 33 | Whole-response integrity failures; not official AST checker failures |

Exclusions are explicit in the frozen manifest: the Phase 1 AST candidate has 2465 rows; the primary cohort removes 33 integrity-guard rows and 1 unresolved `simple_363` row. No label or feature value was altered.

### 3.2 Feature configurations and feature engineering

All configurations use `y_loss` as the target and `group_id_near_0.9` as the grouping key. The full 23-feature set is diagnostic-only and never deployable; the five parser-integrity indicators (`syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`) are excluded because they can act as target proxies. Configuration C is the exact 18-feature reduced set stored in the frozen cohort files and used by the frozen LightGBM model:

| Config | Name | Features | Exact feature list |
| --- | --- | ---: | --- |
| A | uncertainty_only | 7 | `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob` |
| B | uncertainty_plus_schema | 12 | `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `argument_count_ratio` |
| C | existing_reduced_18 | 18 | `prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` |

| Family | Exact features | Description |
| --- | --- | --- |
| Token/context length and call counts | `prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls` | Prompt/generation length, available-tool count, and number of predicted calls. |
| Generation uncertainty | `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob` | Token-level log-probability, entropy, margin, and call-name/argument log-probability summaries. |
| Schema/argument consistency | `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio` | Schema-name validity, required-argument coverage, unknown-parameter fraction, argument grounding, schema complexity, and argument-count consistency. |
| Query-tool similarity | `query_tool_cosine` | Cosine similarity between the query and available tool descriptions (structural missingness allowed). |

Preprocessing for the tree models is a `ColumnTransformer` containing a numeric `SimpleImputer(strategy="median")` fitted inside each training fold (or on the full training partition for the final frozen model); no `StandardScaler` and no zero-replacement imputation is used for the tree models. Feature construction and validation use the frozen Phase 2 definitions and reject all **42** forbidden predictor names. The Phase 1 audit also identified **24** deterministic gate rules across AST scopes; these motivate the strict leakage separation and the caveated status of Configuration C.

### 3.3 Grouped split, grouping structure, and label distribution

The frozen split is group-disjoint on `group_id_near_0.9` (normalized-question TF-IDF cosine >= 0.90 near-duplicate groups); source `validation` corresponds to canonical `calibration`. The split protocol uses `random_state=42` with target ratios 50/25/25, and the frozen audit reports **0** groups crossing splits.

| Partition | Rows | Groups (`group_id_near_0.9`) | Failures (`y_loss=1`) | Non-failures | Failure rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1215 | 1145 | 287 | 928 | 0.2362 |
| calibration | 608 | 573 | 158 | 450 | 0.2599 |
| test | 608 | 578 | 148 | 460 | 0.2434 |

The overall cohort has **2296** near-duplicate groups with failure rate **0.2439** (593/2431). The frozen training partition has five shared grouped CV folds:

| Fold | Rows | Failures | Unique groups |
| ---: | ---: | ---: | ---: |
| 0 | 243 | 57 | 230 |
| 1 | 244 | 58 | 231 |
| 2 | 242 | 57 | 226 |
| 3 | 243 | 58 | 230 |
| 4 | 243 | 57 | 228 |

The frozen split audit found a statistically detectable but modest overall category-composition difference (chi-square p = 0.0410, Cramer's V = 0.0781); the calibration-vs-test comparison shows max absolute category SMD **0.2219** and total variation distance **0.0691**, with `live_simple` flagged as the localized composition-shift category. These differences are carried into the limitations.

### 3.4 Missingness, category composition, and EDA summary

Only three features have approved structural missingness in the frozen cohort, and they are missing together on the same rows:

| Feature | Train missing | Calibration missing | Test missing | Total missing |
| --- | ---: | ---: | ---: | ---: |
| `schema_complexity` | 3 | 0 | 3 | 6 |
| `argument_count_ratio` | 3 | 0 | 3 | 6 |
| `query_tool_cosine` | 3 | 0 | 3 | 6 |

No imputation was performed when freezing the cohort; missing values remain NaN in the frozen data and are handled only by the fitted pipeline's median imputer at prediction time. In the locked test there are 3 rows with these missing features, all handled by the gate's approved-missingness path and replayed without error.

| Category | Overall n | Train n | Calibration n | Test n | Train failure rate | Calibration failure rate | Test failure rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `java` | 95 | 49 | 18 | 28 | 0.6939 | 0.7778 | 0.6429 |
| `javascript` | 43 | 20 | 11 | 12 | 0.7500 | 0.7273 | 0.5000 |
| `live_multiple` | 1042 | 502 | 268 | 272 | 0.2649 | 0.3060 | 0.3162 |
| `live_parallel` | 15 | 4 | 5 | 6 | 0.5000 | 0.6000 | 0.1667 |
| `live_parallel_multiple` | 24 | 8 | 9 | 7 | 0.3750 | 0.5556 | 0.5714 |
| `live_simple` | 244 | 124 | 80 | 40 | 0.2661 | 0.2875 | 0.3000 |
| `multiple` | 200 | 105 | 42 | 53 | 0.0857 | 0.0952 | 0.0943 |
| `parallel` | 188 | 92 | 43 | 53 | 0.2391 | 0.1628 | 0.1887 |
| `parallel_multiple` | 181 | 99 | 39 | 43 | 0.2222 | 0.2051 | 0.0930 |
| `simple` | 399 | 212 | 93 | 94 | 0.0660 | 0.0430 | 0.0213 |

## 4. Methodology and System Architecture

### 4.1 Frozen modeling protocol and grouped CV

Phase 2 compared three algorithms (Logistic Regression, Random Forest, and LightGBM) across nested feature configurations A (7), B (12), and C (18) using grouped 5-fold CV on the 1,215 training rows only. Model selection used mean CV Average Precision (AP); calibration and test labels were never used for model selection. The selected frozen model is **LightGBM Configuration C**.

| Algorithm | Config | Features | Mean CV AP | Std CV AP | Mean CV ROC-AUC | Mean CV Brier | Frozen selection |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | A | 7 | 0.6238 | 0.1002 | 0.8017 | 0.1688 | no |
| Logistic Regression | B | 12 | 0.6658 | 0.0865 | 0.8156 | 0.1255 | no |
| Logistic Regression | C | 18 | 0.6700 | 0.0794 | 0.8291 | 0.1574 | no |
| Random Forest | A | 7 | 0.6306 | 0.0721 | 0.8126 | 0.1406 | no |
| Random Forest | B | 12 | 0.6558 | 0.0707 | 0.8192 | 0.1376 | no |
| Random Forest | C | 18 | 0.6821 | 0.0748 | 0.8346 | 0.1243 | no |
| LightGBM | A | 7 | 0.6392 | 0.0821 | 0.8150 | 0.1592 | no |
| LightGBM | B | 12 | 0.6778 | 0.0710 | 0.8203 | 0.1540 | no |
| LightGBM | C | 18 | 0.6857 | 0.0474 | 0.8319 | 0.1493 | yes |

Selected hyperparameter configurations from the Phase 2 grouped-CV search:

| Algorithm | Config | Selected hyperparameters (Phase 2 CV) |
| --- | --- | --- |
| Logistic Regression | A | C=100.0, class_weight=balanced, max_iter=5000 |
| Logistic Regression | B | C=100.0, class_weight=None, max_iter=5000 |
| Logistic Regression | C | C=10.0, class_weight=balanced, max_iter=5000 |
| Random Forest | A | class_weight=balanced, criterion=entropy, max_depth=30, max_features=sqrt, min_samples_leaf=4, min_samples_split=2, n_estimators=300 |
| Random Forest | B | class_weight=balanced, criterion=entropy, max_depth=30, max_features=sqrt, min_samples_leaf=4, min_samples_split=2, n_estimators=300 |
| Random Forest | C | class_weight=None, criterion=entropy, max_depth=30, max_features=sqrt, min_samples_leaf=2, min_samples_split=5, n_estimators=500 |
| LightGBM | A | class_weight=balanced, colsample_bytree=0.7, learning_rate=0.05, max_depth=3, min_child_samples=10, n_estimators=100, num_leaves=31, reg_alpha=0, reg_lambda=0.1, subsample=0.7 |
| LightGBM | B | class_weight=balanced, colsample_bytree=0.7, learning_rate=0.05, max_depth=3, min_child_samples=10, n_estimators=100, num_leaves=31, reg_alpha=0, reg_lambda=0.1, subsample=0.7 |
| LightGBM | C | class_weight=balanced, colsample_bytree=0.7, learning_rate=0.05, max_depth=3, min_child_samples=10, n_estimators=100, num_leaves=31, reg_alpha=0, reg_lambda=0.1, subsample=0.7 |

The frozen final LightGBM Configuration C artifact is `models/lightgbm/C_lightgbm.joblib` (SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`). It is a fitted sklearn pipeline with a median-imputing preprocessing step and an `LGBMClassifier`; it is loaded read-only by the gate.

### 4.2 Probability calibration

Phase 3 compared raw probabilities, Platt scaling, and isotonic regression on the 1,215 training-OOF predictions using the same shared grouped folds. The selection rule ranked by lowest grouped-CV pooled Brier score, breaking ties by pooled log loss, pooled ECE, and fixed method order `raw < platt < isotonic`. Platt scaling was selected and frozen as `models/phase3/selected_calibrator.joblib` (SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`); it was applied without refitting to calibration and locked-test raw probabilities.

| Method | Grouped-CV Brier | Grouped-CV Log loss | Grouped-CV ECE | Locked-test Brier | Locked-test Log loss | Locked-test ECE | Locked-test AP | Locked-test ROC-AUC | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Raw predicted probabilities (no calibration) | 0.1493 | 0.4630 | 0.1369 | 0.1335 | 0.4219 | 0.1504 | 0.7723 | 0.8790 | no |
| Platt Scaling | 0.1243 | 0.4006 | 0.0187 | 0.1071 | 0.3544 | 0.0499 | 0.7723 | 0.8790 | yes |
| Isotonic Regression | 0.1274 | 0.4876 | 0.0216 | 0.1060 | 0.3511 | 0.0608 | 0.7418 | 0.8760 | no |

The table's first three metric columns are **training grouped-CV** results. The remaining columns are **locked-test descriptive** results: raw and Platt are from the frozen Phase 4 evaluation; isotonic is a retrospective application of the frozen Phase 3 isotonic candidate to frozen raw test probabilities (no refit, not selected, and not used for threshold selection).

### 4.3 Conformal risk control and frozen thresholds

CRC candidate thresholds are the unique unrounded calibrated scores plus `1.0`. The loss is bounded and non-decreasing in `lambda`; ties at `lambda` are executed together. The row-level estimand is the row-weighted expected joint execution-failure loss; the group-level estimand is the group-uniform expected within-group bounded loss. Both were computed on the **calibration partition only** in Phase 3, under the frozen model and calibrator:

| Loss unit | Alpha | Frozen lambda | Calibration units | Executed (cal) | Executed failures (cal) | Coverage (cal) | Corrected bound | Bound satisfied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Row-level (individual_rows) | 0.010 | 0.060124 | 608 | 104 | 5 | 0.1711 | 0.009852 | yes |
| Row-level (individual_rows) | 0.025 | 0.093116 | 608 | 223 | 14 | 0.3668 | 0.024631 | yes |
| Row-level (individual_rows) | 0.050 | 0.178559 | 608 | 352 | 29 | 0.5789 | 0.049261 | yes |
| Row-level (individual_rows) | 0.100 | 0.367861 | 608 | 455 | 59 | 0.7484 | 0.098522 | yes |
| Group-level (near_duplicate_groups) | 0.010 | 0.060124 | 573 | 104 | 5 | 0.1711 | 0.009582 | yes |
| Group-level (near_duplicate_groups) | 0.025 | 0.081736 | 573 | 196 | 13 | 0.3224 | 0.023519 | yes |
| Group-level (near_duplicate_groups) | 0.050 | 0.175017 | 573 | 351 | 28 | 0.5773 | 0.049652 | yes |
| Group-level (near_duplicate_groups) | 0.100 | 0.352722 | 573 | 449 | 56 | 0.7385 | 0.098432 | yes |

At the primary `alpha = 0.05`, the group-level calibration bound is satisfied with `lambda = 0.17501723653727247` (unrounded) using the frozen 18-feature Configuration C input, fixing the frozen primary policy `group_crc_alpha_0.05`. The calibration-stage corrected bound is not the observed locked-test risk and does not prove that any future test sample will satisfy the bound.

### 4.4 Offline RiskGate architecture

The reusable gate is implemented in `src/gate/`:

- `gate_config.py`: frozen paths, SHA-256 verification, exact 18-feature names, `FEATURE_BOUNDS`, approved missing features, frozen alpha/lambda/policy, and Phase 2/3/4 preservation verification.
- `schemas.py`: immutable `GateConfig` and `GateResult` dataclasses; `GateResult` exposes `decision`, `raw_probability`, `calibrated_probability`, `p_fail`, `alpha`, `lambda_value`, `policy`, `loss_unit`, `rule`, `reason`, and `missing_imputed_features`, plus a JSON-serialisable `as_dict()`.
- `risk_gate.py`: `RiskGate.from_artifacts()` loads and verifies the frozen model and calibrator; `gate.evaluate(feature_vector)` validates the exact 18-feature schema, rejects missing/unexpected features and NaN/infinity/invalid/out-of-bounds values except approved structural missingness, runs the frozen pipeline (including its fitted median imputer), applies the frozen Platt calibrator, and applies the frozen rule `p_fail <= lambda` (ties execute).

The gate is strictly offline: it performs no network/API requests, executes no tool calls, and never retrains or refits. Input validation details:

- Exactly 18 feature keys are required in exact model order: `prompt_token_len, gen_token_len, num_available_tools, num_pred_calls, mean_log_prob, min_token_prob, mean_entropy, max_entropy, mean_margin, name_mean_log_prob, args_mean_log_prob, name_in_schema_frac, required_coverage, unknown_param_frac, arg_grounding_frac, schema_complexity, argument_count_ratio, query_tool_cosine`.
- Boolean, string, non-numeric, non-finite, and out-of-domain values are rejected; count features (`prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`) must be integral.
- NaN is rejected for every feature except the three approved structural-missing features `schema_complexity, argument_count_ratio, query_tool_cosine`, which are passed as NaN only to the frozen pipeline's fitted median imputer; no replacement values are fabricated by the gate.
- `RiskGate.from_artifacts()` verifies the frozen model, calibrator, feature list, calibrator metadata, frozen primary lambda, Phase 2 snapshot, and Phase 3/4 manifests before loading.

### 4.5 Gate examples

The following examples are generated by evaluating frozen locked-test rows through `RiskGate.evaluate()` with the frozen artifacts:

| Case | Sample ID | Category | Decision | Raw probability | Calibrated p_fail | Frozen lambda | Approved imputed features |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXECUTE example | `java_10` | `java` | EXECUTE | 0.150114 | 0.067227 | 0.175017 | none |
| ABSTAIN example | `java_14` | `java` | ABSTAIN | 0.586894 | 0.346912 | 0.175017 | none |
| Approved structural missingness example | `live_multiple_226-100-0` | `live_multiple` | ABSTAIN | 0.558250 | 0.321954 | 0.175017 | schema_complexity;argument_count_ratio;query_tool_cosine |

- **EXECUTE example** (`java_10`, decision `EXECUTE`): `calibrated p_fail=0.067227463882778046 <= frozen lambda=0.17501723653727247 (alpha=0.05, policy=group_crc_alpha_0.05); execute`
- **ABSTAIN example** (`java_14`, decision `ABSTAIN`): `calibrated p_fail=0.34691238768081273 > frozen lambda=0.17501723653727247 (alpha=0.05, policy=group_crc_alpha_0.05); abstain/escalate`
- **Approved structural missingness example** (`live_multiple_226-100-0`, decision `ABSTAIN`): `calibrated p_fail=0.3219537521253929 > frozen lambda=0.17501723653727247 (alpha=0.05, policy=group_crc_alpha_0.05); abstain/escalate`

### 4.6 Offline replay protocol

`src/run_offline_replay.py` evaluates every one of the 608 frozen locked-test records by sample ID through `RiskGate`, verifies exact agreement with the frozen Phase 3 raw/calibrated predictions and Phase 4 primary-policy decisions, joins the authorized actual outcome `y_loss` from the frozen cohort by sample ID, and writes `results/gate/offline_replay_results.csv`, `results/gate/offline_replay_summary.json`, and `results/gate/offline_replay_summary.md`. No Phase 4 output is modified.

| Verification item | Value |
| --- | --- |
| Records replayed | 608 |
| Decisions matching Phase 4 primary policy | yes |
| Decision mismatches | 0 |
| Max |raw probability difference| | 0.000e+00 |
| Max |calibrated probability difference| | 0.000e+00 |
| Rows with approved structural missing values | 3 |
| Frozen Phase 2/3/4 artifacts unchanged | yes |
| Frozen files checked in preservation snapshot | 119 |

## 5. Experimental Results and Comparative Analysis

### 5.1 Evaluation scopes

- **Grouped CV (training only):** model comparison (9 algorithm/configuration rows) and calibration method comparison (raw/Platt/isotonic) use training-partition grouped 5-fold CV predictions. No locked-test labels enter selection.
- **Calibration-partition CRC:** thresholds and corrected bounds in the preceding phase3 CRC table use the 608 calibration rows / 573 near-duplicate groups only.
- **Locked-test evaluation:** all other test metrics are descriptive on the single frozen 608-row / 578-group locked test split. No threshold or policy was tuned on these labels.

### 5.2 Model comparison across algorithms and feature configurations (grouped CV)

| Algorithm | Config | Features | Mean CV AP | Std CV AP | Mean CV ROC-AUC | Mean CV Brier | Frozen selection |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | A | 7 | 0.6238 | 0.1002 | 0.8017 | 0.1688 | no |
| Logistic Regression | B | 12 | 0.6658 | 0.0865 | 0.8156 | 0.1255 | no |
| Logistic Regression | C | 18 | 0.6700 | 0.0794 | 0.8291 | 0.1574 | no |
| Random Forest | A | 7 | 0.6306 | 0.0721 | 0.8126 | 0.1406 | no |
| Random Forest | B | 12 | 0.6558 | 0.0707 | 0.8192 | 0.1376 | no |
| Random Forest | C | 18 | 0.6821 | 0.0748 | 0.8346 | 0.1243 | no |
| LightGBM | A | 7 | 0.6392 | 0.0821 | 0.8150 | 0.1592 | no |
| LightGBM | B | 12 | 0.6778 | 0.0710 | 0.8203 | 0.1540 | no |
| LightGBM | C | 18 | 0.6857 | 0.0474 | 0.8319 | 0.1493 | yes |

![Model comparison across LR/RF/LightGBM and configurations A/B/C](figures/model_comparison.png)

LightGBM Configuration C has the highest mean grouped-CV AP (0.6857) and is the frozen selection; Random Forest C and Logistic Regression C are close comparators. These are training grouped-CV comparisons, not locked-test results.

### 5.3 Calibration method comparison

| Method | Grouped-CV Brier | Grouped-CV Log loss | Grouped-CV ECE | Locked-test Brier | Locked-test Log loss | Locked-test ECE | Locked-test AP | Locked-test ROC-AUC | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Raw predicted probabilities (no calibration) | 0.1493 | 0.4630 | 0.1369 | 0.1335 | 0.4219 | 0.1504 | 0.7723 | 0.8790 | no |
| Platt Scaling | 0.1243 | 0.4006 | 0.0187 | 0.1071 | 0.3544 | 0.0499 | 0.7723 | 0.8790 | yes |
| Isotonic Regression | 0.1274 | 0.4876 | 0.0216 | 0.1060 | 0.3511 | 0.0608 | 0.7418 | 0.8760 | no |

![Calibration method comparison: grouped CV vs locked-test descriptive metrics](figures/calibration_comparison.png)

On training grouped CV, Platt scaling reduced pooled Brier score from 0.1493 (raw) to 0.1243 and pooled ECE from 0.1369 to 0.0187. On the locked test, the frozen Platt calibrator gave Brier 0.1071 vs raw 0.1335, and ECE 0.0499 vs raw 0.1504. Platt is rank-preserving, so AP and ROC-AUC are unchanged between raw and Platt (0.7723 and 0.8790 on the locked test). Isotonic's locked-test values are retrospective descriptive applications of the frozen candidate, not a new selection result.

### 5.4 Selective execution and CRC comparison (locked test, descriptive)

| Policy | Alpha | Lambda | Executed | Abstained | Coverage | Executed failures | Joint risk | Conditional failure rate | Group mean bounded loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All-execute baseline | NA | 1.000000 | 608 | 0 | 1.0000 | 148 | 0.2434 | 0.2434 | 0.2526 |
| Raw-probability descriptive baseline | 0.050 | 0.175017 | 194 | 414 | 0.3191 | 6 | 0.0099 | 0.0309 | 0.0104 |
| Group CRC alpha=0.01 | 0.010 | 0.060124 | 102 | 506 | 0.1678 | 1 | 0.0016 | 0.0098 | 0.0017 |
| Group CRC alpha=0.025 | 0.025 | 0.081736 | 203 | 405 | 0.3339 | 6 | 0.0099 | 0.0296 | 0.0104 |
| Group CRC alpha=0.05 (primary) | 0.050 | 0.175017 | 350 | 258 | 0.5757 | 24 | 0.0395 | 0.0686 | 0.0415 |
| Group CRC alpha=0.10 | 0.100 | 0.352722 | 447 | 161 | 0.7352 | 43 | 0.0707 | 0.0962 | 0.0718 |
| Row CRC alpha=0.01 | 0.010 | 0.060124 | 102 | 506 | 0.1678 | 1 | 0.0016 | 0.0098 | 0.0017 |
| Row CRC alpha=0.025 | 0.025 | 0.093116 | 239 | 369 | 0.3931 | 9 | 0.0148 | 0.0377 | 0.0156 |
| Row CRC alpha=0.05 | 0.050 | 0.178559 | 352 | 256 | 0.5789 | 24 | 0.0395 | 0.0682 | 0.0415 |
| Row CRC alpha=0.10 | 0.100 | 0.367861 | 450 | 158 | 0.7401 | 43 | 0.0707 | 0.0956 | 0.0718 |

![Risk-coverage curves: training-OOF model curves and locked-test descriptive policy points](figures/risk_coverage_curves.png)

The frozen primary group policy (`alpha = 0.05`, `lambda = 0.17501723653727247`) executed **350 / 608** test calls (coverage 0.5757), abstained on **258**, produced **24** executed failures, empirical joint risk **0.0395**, conditional failure rate **0.0686**, and group-level mean bounded loss **0.0415**. The all-execute baseline executed all 608 calls with 148 failures (failure rate 0.2434, joint risk 0.2434). The raw-probability descriptive comparator (frozen lambda applied to uncalibrated raw probabilities; not a calibrated CRC policy and not used for tuning) executed 194 calls with 6 executed failures, coverage 0.3191, and joint risk 0.0099. The primary policy's conditional failure rate (0.0686) is above `alpha` despite joint risk (0.0395) being below `alpha`, illustrating that CRC controls the bounded joint estimand, not the conditional rate among executed calls. Row-level and group-level policies target different estimands and are reported separately; no test-based choice between them is made.

The risk-coverage figure's nine model curves use **training OOF predictions only**; the locked-test primary and all-execute markers are descriptive overlays, and no threshold was selected from the locked test.

### 5.5 Category-wise results (all ten benchmark categories)

| Category | n | Failure rate | Executed | Coverage | Executed failures | Joint risk | Conditional failure rate | Flags / diagnostics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `java` | 28 | 0.6429 | 16 | 0.5714 | 7 | 0.2500 | 0.4375 | special-attention |
| `javascript` | 12 | 0.5000 | 3 | 0.2500 | 0 | 0.0000 | suppressed | special-attention; small-sample; probability metrics suppressed (sample_size_below_20_suppressed); conditional failure rate suppressed (<10 executed) |
| `live_multiple` | 272 | 0.3162 | 143 | 0.5257 | 9 | 0.0331 | 0.0629 | eligible |
| `live_parallel` | 6 | 0.1667 | 6 | 1.0000 | 1 | 0.1667 | suppressed | special-attention; sparse; small-sample; probability metrics suppressed (sparse_category_small_sample_suppressed); conditional failure rate suppressed (<10 executed) |
| `live_parallel_multiple` | 7 | 0.5714 | 2 | 0.2857 | 0 | 0.0000 | suppressed | special-attention; sparse; small-sample; probability metrics suppressed (sparse_category_small_sample_suppressed); conditional failure rate suppressed (<10 executed) |
| `live_simple` | 40 | 0.3000 | 15 | 0.3750 | 3 | 0.0750 | 0.2000 | special-attention; composition shift |SMD|>=0.10 |
| `multiple` | 53 | 0.0943 | 35 | 0.6604 | 1 | 0.0189 | 0.0286 | eligible |
| `parallel` | 53 | 0.1887 | 35 | 0.6604 | 1 | 0.0189 | 0.0286 | eligible |
| `parallel_multiple` | 43 | 0.0930 | 27 | 0.6279 | 2 | 0.0465 | 0.0741 | probability metrics suppressed (minority_class_count_below_5_suppressed) |
| `simple` | 94 | 0.0213 | 68 | 0.7234 | 0 | 0.0000 | 0.0000 | probability metrics suppressed (minority_class_count_below_5_suppressed) |

![Failure rate by benchmark category](figures/category_failure_rates.png)

![Primary group-CRC execution coverage by benchmark category](figures/category_execution_coverage.png)

All ten categories are retained. Diagnostic probability metrics are suppressed where sample size/class counts are too small (`javascript`, `live_parallel`, `live_parallel_multiple`, `parallel_multiple`, `simple` have `diagnostic_metrics_computed=False`), and conditional failure rates are suppressed where fewer than 10 calls were executed (for example `javascript`, `live_parallel`, `live_parallel_multiple`). These thresholds and flags are inherited verbatim from Phase 4 diagnostics; suppressed cells are shown as suppressed rather than estimated. `live_simple` carries the largest calibration-vs-test composition shift (SMD 0.2219); `java` has high observed failure rate and is flagged special-attention. Category-level results are descriptive and do not support category-specific guarantees.

### 5.6 Weeks 7-8 summary verification

- Offline replay: 608 records; 0 decision mismatches; max raw/calibrated probability differences 0.000e+00 / 0.000e+00; all 119 frozen files unchanged.
- Comparative tables: 9 model rows, 3 calibration rows, 10 CRC/baseline rows, and 10 category rows.
- Required outputs exist under `results/gate/`, `results/comparison/`, and `reports/figures/`; this report is generated by `src/build_project_report.py` and orchestrated by `src/run_project_pipeline.py`.

## 6. Limitations and Threats to Validity

1. **Single dataset and single locked test split.** The evidence is one 608-row / 578-group test partition from one Qwen2.5-3B-Instruct BFCL V5.2 run. It is descriptive and does not prove a distribution-free guarantee for deployment.
2. **Exchangeability is assumed, not proved.** CRC requires exchangeability of calibration and deployment units (whole groups for the group-level policy). Near-duplicate groups, category composition differences (notably `live_simple`), and one test set leave this assumption unverified.
3. **Joint risk vs conditional failure rate.** The CRC bound controls expected bounded joint execution-failure loss (or the group-level estimand). It does not control the conditional failure rate `executed failures / executed`; the primary test's conditional rate (0.0686) exceeds `alpha` even though empirical joint risk (0.0395) is below it.
4. **Group-level and row-level estimands differ.** Row-level CRC assumes row exchangeability that is not established when near-duplicate groups remain within a partition. The two policies are reported separately and were not selected between using test labels.
5. **Small categories and suppression.** Several categories have very small test or calibration cells; diagnostic metrics and conditional failure rates are suppressed or unstable. No category-specific guarantee is claimed.
6. **Feature-proxy and benchmark-artifact risk.** Configuration C retains schema/argument-consistency, length, call-count, and query-tool similarity features that may act as rubric proxies or benchmark artifacts; zero overlap with forbidden columns does not establish deployability.
7. **Frozen system scope.** No model retraining, calibrator refitting, feature/hyperparameter change, or threshold tuning was performed. The locked-test isotonic comparison is retrospective and descriptive only. Improvements or changes must be evaluated in a new versioned study, not by editing these frozen artifacts.
8. **Gate scope.** The gate is an offline decision wrapper that validates inputs and returns EXECUTE/ABSTAIN; it does not execute any tool call, connect to external APIs, or implement a production serving system. Approved structural missingness is limited to the three frozen features and the fitted median imputer; any other missingness is rejected rather than imputed.
9. **Phase 5 not started.** No drift, distribution-shift, or online-monitoring experiments were performed; no claims about post-deployment drift are made.

## 7. References

- Berkeley Function Calling Leaderboard (BFCL), Gorilla project, dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`.
- J. Platt, *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods* (1999).
- B. Zadrozny and C. Elkan, *Transforming Classifier Scores into Accurate Multiclass Probability Estimates* (2002).
- A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, *Conformal Risk Control* (ICLR 2024).
- V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World* (2005).
- scikit-learn, LightGBM, pandas, NumPy, and joblib documentation for the implementations used in the frozen pipeline.

## 8. Generated Artifacts and Reproduction

Generated by `python src/run_project_pipeline.py`:

- Gate outputs: `results/gate/offline_replay_results.csv`, `results/gate/offline_replay_summary.json`, `results/gate/offline_replay_summary.md`, `results/gate/project_pipeline_summary.json`.
- Comparison tables: `results/comparison/model_comparison.csv`, `results/comparison/calibration_comparison.csv`, `results/comparison/crc_comparison.csv`, `results/comparison/category_comparison.csv`, `results/comparison/comparative_analysis_summary.json`.
- Figures: `reports/figures/model_comparison.png`, `reports/figures/calibration_comparison.png`, `reports/figures/risk_coverage_curves.png`, `reports/figures/category_failure_rates.png`, `reports/figures/category_execution_coverage.png`.
- Report: `reports/PROJECT_REPORT_DRAFT.md`.

Automated tests are provided in `tests/test_risk_gate.py`, `tests/test_offline_replay.py`, and `tests/test_comparative_analysis.py`; the existing test suite remains intact. The master runner verifies frozen artifact hashes before and after generation and fails if any Phase 2/3/4 artifact changes.
