# 06 · Model Performance and Validation Report

**Project:** SLM-ToolGate / ToolGuard  
**Scope:** Summary of frozen Phase 2–5 model, calibration, CRC, and diagnostic evidence. No model was retrained, no calibrator refit, and no threshold changed. All numbers below are read from frozen result files.

## 1. Model selection — training grouped 5-fold CV

| Algorithm | Config | Features | Mean AP | Std AP | Mean ROC-AUC | Std ROC-AUC | Mean F1 | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | C | 18 | 0.670017 | 0.079376 | 0.829081 | 0.012028 | 0.598639 | No |
| Random Forest | C | 18 | 0.682078 | 0.074815 | 0.834609 | 0.034954 | 0.562267 | No |
| LightGBM | C | 18 | **0.685749** | 0.047402 | 0.831904 | 0.026258 | 0.614981 | **Yes** |

Configuration C outperformed A (7 features) and B (12 features) within each algorithm family for mean AP. LightGBM C's AP advantage over Random Forest C is modest (≈0.0037); no superiority claim is made. Full table: `results/comparison/model_comparison.csv`.

## 2. Calibration selection — training grouped CV

| Method | CV pooled Brier | CV pooled log loss | CV pooled ECE | Selected |
|---|---:|---:|---:|---|
| Raw (no calibration) | 0.149307 | 0.462969 | 0.136935 | No |
| Platt scaling | **0.124344** | **0.400554** | **0.018652** | **Yes** |
| Isotonic regression | 0.127363 | 0.487571 | 0.021617 | No |

Platt scaling was fitted on training OOF predictions only and frozen. It substantially reduces ECE vs raw. Locked-test views are retrospective/descriptive, not selection inputs. Full table: `results/comparison/calibration_comparison.csv`.

## 3. Calibration-stage conformal risk control

- Policy: `group_crc_alpha_0.05`, loss unit `near_duplicate_groups`, alpha `0.05`, lambda `0.17501723653727247`.
- Calibration partition: 608 rows / 573 groups / 158 failures.
- Corrected calibration bound: `0.04965156794425087` (≈0.04965).
- Other Phase 4 thresholds for sensitivity: alpha 0.01 → λ 0.060124; alpha 0.025 → λ 0.081736; alpha 0.10 → λ 0.352722.

Rule: execute iff calibrated `p_fail <= lambda`; otherwise abstain/escalate.

## 4. Locked-test evaluation (descriptive, single frozen split)

### 4.1 Selective execution

| Policy | Executed | Abstained | Coverage | Executed failures | Empirical joint risk | Group bounded loss | Conditional failure rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen group CRC α=0.05 | 350 | 258 | 0.575658 | 24 | 0.039474 | 0.041522 | 0.068571 |
| All-execute baseline | 608 | 0 | 1.000000 | 148 | 0.243421 | 0.252595 | 0.243421 |

- Failure reduction vs all-execute: 124 failures (83.78% of baseline failures).
- Coverage reduction: −0.424342.
- Correctly executed calls: 326.
- Groups with executed calls: 334 of 578; groups with executed failures: 24.
- Conditional failure rate **exceeds alpha** (0.0686 > 0.05), confirming CRC does not control conditional rate.

### 4.2 Probability model metrics

| Source | AP | ROC-AUC | Brier | Log loss | ECE (10 bins) | Precision @0.5 | Recall @0.5 | F1 @0.5 | Accuracy @0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw LightGBM C | 0.772272 | 0.879039 | 0.133464 | 0.421857 | 0.150427 | 0.561856 | 0.736486 | 0.637427 | 0.796053 |
| Platt-calibrated | 0.772272 | 0.879039 | 0.107116 | 0.354387 | 0.049859 | 0.813084 | 0.587838 | 0.682353 | 0.866776 |

AP and ROC-AUC are rank-invariant under monotone Platt calibration. Calibration improves Brier/log loss/ECE and precision at fixed 0.5 threshold while lowering recall at that threshold.

### 4.3 Confusion matrix at fixed 0.5 threshold (secondary view)

- Raw: TN 375, FP 85, FN 39, TP 109.
- Platt-calibrated: TN 440, FP 20, FN 61, TP 87.

The operational policy does **not** use the 0.5 threshold; it uses frozen λ = 0.175017 on calibrated `p_fail`.

## 5. Category diagnostics

Category failure rates vary widely (cohort: `java` 69.5%, `javascript` 67.4%, `simple` 5.0%). On locked test, policy coverage and risk differ by category; sparse categories (`live_parallel`, `live_parallel_multiple`, `javascript`, small `parallel_multiple`/`simple` positive counts) have diagnostics suppressed. `live_simple` has a localized split-composition shift flag (SMD 0.2219). No category-specific guarantee is claimed. Full table: `results/phase4/test_category_diagnostics.csv`.

## 6. Offline replay (Weeks 7–8)

- 608/608 locked-test records replayed through `RiskGate`.
- 0 decision mismatches; 350 EXECUTE / 258 ABSTAIN.
- 3 rows used approved structural missingness with imputation; 0 invalid/unexpected feature errors.
- 119 frozen files verified unchanged.

## 7. Phase 5 exploratory diagnostics (non-guarantee)

### 7.1 Synthetic schema drift (Phase 5A)

- 199/997 parameter identifiers renamed; 198 original-success rows became schema-invalid.
- Baseline frozen gate: coverage 0.575658, executed failures 24, joint risk 0.039474, conditional 0.068571, group loss 0.041522.
- Drifted frozen gate: coverage 0.386513, executed failures 37, joint risk 0.060855, conditional 0.157447, group loss 0.060554, corrected bound 0.062176.
- Feature-level synthetic only; token/log-prob/uncertainty features held unchanged, never fabricated; not actual Qwen re-inference.

### 7.2 Window recalibration (Phase 5B)

250 deterministic windows per k = 50/100/200/400 (1,000 total), group-disjoint calibration/evaluation windows, evaluation labels scoring only. Frozen→window-recalibrated means:

| k | Coverage | Joint risk | Group loss | Group-risk violation rate | Bound violation rate | λ std |
|---:|---|---|---|---:|---:|---:|
| 50 | 0.5730 → 0.4431 | 0.0357 → 0.0253 | 0.0375 → 0.0264 | 0.300 → 0.192 | 0.592 → 0.344 | 0 → 0.0738 |
| 100 | 0.5755 → 0.5494 | 0.0392 → 0.0389 | 0.0412 → 0.0401 | 0.236 → 0.304 | 0.404 → 0.420 | 0 → 0.0764 |
| 200 | 0.5773 → 0.5705 | 0.0396 → 0.0402 | 0.0416 → 0.0417 | 0.156 → 0.232 | 0.272 → 0.328 | 0 → 0.0518 |
| 400 | 0.5751 → 0.5685 | 0.0392 → 0.0385 | 0.0412 → 0.0403 | 0.024 → 0.044 | 0.080 → 0.084 | 0 → 0.0172 |

Small windows show high variability and coverage loss; conditional-rate exceedance remains high and uncontrolled. This experiment does not replace the deferred Phase 3 repeated-split analysis.

### 7.3 Optional Llama cross-model check (Phase 5C)

**Blocked.** CPU-only torch, no Llama weights in local cache, no optimized Llama runtime, local Ollama unreachable. Zero predictions/features generated; no cross-model claim.

## 8. Interpretation and limitations

- Evidence scopes are distinct: CV selection, calibration CRC, locked-test descriptive evaluation, replay, and exploratory Phase 5.
- Single locked test split does not prove a distribution-free deployment guarantee; exchangeability is unproved.
- Conditional failure rate is not controlled by CRC.
- Configuration C may retain benchmark-proxy features; not established deployment-safe.
- Phase 5A drift is synthetic feature-level; Phase 5C blocked; Phase 3 repeated-split diagnostic deferred.
- Provenance/licensing and human label adjudication remain outstanding.

## 9. Source files

- `results/comparison/model_comparison.csv`
- `results/comparison/calibration_comparison.csv`
- `results/phase3/crc_threshold_results.csv`
- `results/phase4/test_selective_execution_metrics.csv`
- `results/phase4/test_calibration_metrics.csv`
- `results/phase4/test_model_metrics.csv`
- `results/phase4/test_confusion_matrix.csv`
- `results/phase4/test_category_diagnostics.csv`
- `results/gate/offline_replay_summary.json`
- `results/phase5/schema_drift/schema_drift_metrics.csv`
- `results/phase5/window_recalibration/window_recalibration_summary.csv`
- `results/phase5/cross_model/cross_model_feasibility.json`
- `reports/FINAL_PROJECT_REPORT.md`
