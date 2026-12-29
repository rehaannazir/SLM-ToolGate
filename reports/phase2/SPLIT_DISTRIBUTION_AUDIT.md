# Phase 2 Split Distribution Audit

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Scope:** Read-only distribution audit of the locked Phase 2 train/calibration/test split.  
**Status:** Audit complete; split not modified or regenerated; test set remains locked; no models trained and no test performance computed.

## Inputs verified

| Artifact | SHA-256 | Rows | Notes |
|---|---|---:|---|
| `data/processed/phase2_official_ast_v1.csv` | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` | 2,431 | Frozen primary cohort; `y_loss=0` 1,838; `y_loss=1` 593 |
| `data/processed/phase2_official_ast_split_v1.csv` | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` | 2,431 | Locked split assignment; source labels `train`, `validation`, `test`; mapping `validation` -> calibration |
| `results/phase2/split_metadata.json` | `eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2` | - | Protocol metadata checked against split file and cohort |

Verification: split rows and IDs align 1:1 with the frozen cohort; 2,296 unique `group_id_near_0.9` groups; zero group overlap across partitions (train-calibration 0, train-test 0, calibration-test 0); group counts: train 1,145, calibration 573, test 578.

Partition row shares: train 1,215 (49.98%), calibration 608 (25.01%), test 608 (25.01%). The split was generated with the grouped split script at `random_state=42` and proposed 50/25/25 ratios.

## 1-2. Benchmark category counts and percentages

Percentages are within-partition shares of rows; `Overall` is across all 2,431 rows. Counts and percentages are also saved in `results/phase2/split_category_distribution.csv`.

| Category | Overall n | Overall % | Train n | Train % | Calibration n | Calibration % | Test n | Test % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `java` | 95 | 3.91% | 49 | 4.03% | 18 | 2.96% | 28 | 4.61% |
| `javascript` | 43 | 1.77% | 20 | 1.65% | 11 | 1.81% | 12 | 1.97% |
| `live_multiple` | 1042 | 42.86% | 502 | 41.32% | 268 | 44.08% | 272 | 44.74% |
| `live_parallel` | 15 | 0.62% | 4 | 0.33% | 5 | 0.82% | 6 | 0.99% |
| `live_parallel_multiple` | 24 | 0.99% | 8 | 0.66% | 9 | 1.48% | 7 | 1.15% |
| `live_simple` | 244 | 10.04% | 124 | 10.21% | 80 | 13.16% | 40 | 6.58% |
| `multiple` | 200 | 8.23% | 105 | 8.64% | 42 | 6.91% | 53 | 8.72% |
| `parallel` | 188 | 7.73% | 92 | 7.57% | 43 | 7.07% | 53 | 8.72% |
| `parallel_multiple` | 181 | 7.45% | 99 | 8.15% | 39 | 6.41% | 43 | 7.07% |
| `simple` | 399 | 16.41% | 212 | 17.45% | 93 | 15.30% | 94 | 15.46% |

## 3. `y_loss=0` and `y_loss=1` counts per category

| Category | Train y=0 | Train y=1 | Calibration y=0 | Calibration y=1 | Test y=0 | Test y=1 |
|---|---:|---:|---:|---:|---:|---:|
| `java` | 15 | 34 | 4 | 14 | 10 | 18 |
| `javascript` | 5 | 15 | 3 | 8 | 6 | 6 |
| `live_multiple` | 369 | 133 | 186 | 82 | 186 | 86 |
| `live_parallel` | 2 | 2 | 2 | 3 | 5 | 1 |
| `live_parallel_multiple` | 5 | 3 | 4 | 5 | 3 | 4 |
| `live_simple` | 91 | 33 | 57 | 23 | 28 | 12 |
| `multiple` | 96 | 9 | 38 | 4 | 48 | 5 |
| `parallel` | 70 | 22 | 36 | 7 | 43 | 10 |
| `parallel_multiple` | 77 | 22 | 31 | 8 | 39 | 4 |
| `simple` | 198 | 14 | 89 | 4 | 92 | 2 |

Totals: train y=0 928, y=1 287; calibration y=0 450, y=1 158; test y=0 460, y=1 148.

## 4. Failure rate per category

Failure rate = `y_loss=1 / category rows in that partition`. Values are percentages; `n` in parentheses. Small cells (especially `live_parallel` and `live_parallel_multiple`) have high sampling uncertainty.

| Category | Train failure rate | Calibration failure rate | Test failure rate | Overall failure rate |
|---|---:|---:|---:|---:|
| `java` | 69.39% (34/49) | 77.78% (14/18) | 64.29% (18/28) | 69.47% (66/95) |
| `javascript` | 75.00% (15/20) | 72.73% (8/11) | 50.00% (6/12) | 67.44% (29/43) |
| `live_multiple` | 26.49% (133/502) | 30.60% (82/268) | 31.62% (86/272) | 28.89% (301/1042) |
| `live_parallel` | 50.00% (2/4) | 60.00% (3/5) | 16.67% (1/6) | 40.00% (6/15) |
| `live_parallel_multiple` | 37.50% (3/8) | 55.56% (5/9) | 57.14% (4/7) | 50.00% (12/24) |
| `live_simple` | 26.61% (33/124) | 28.75% (23/80) | 30.00% (12/40) | 27.87% (68/244) |
| `multiple` | 8.57% (9/105) | 9.52% (4/42) | 9.43% (5/53) | 9.00% (18/200) |
| `parallel` | 23.91% (22/92) | 16.28% (7/43) | 18.87% (10/53) | 20.74% (39/188) |
| `parallel_multiple` | 22.22% (22/99) | 20.51% (8/39) | 9.30% (4/43) | 18.78% (34/181) |
| `simple` | 6.60% (14/212) | 4.30% (4/93) | 2.13% (2/94) | 5.01% (20/399) |

Pairwise category failure-rate gaps (absolute percentage points): train vs calibration max 18.06 pp (median 3.20 pp; largest gap `live_parallel_multiple`); train vs test max 33.33 pp (median 5.11 pp; largest gap `live_parallel`); calibration vs test max 43.33 pp (median 2.38 pp; largest gap `live_parallel`).

Overall label distribution: train 287/1215 = 23.62% positive; calibration 158/608 = 25.99% positive; test 148/608 = 24.34% positive. Pairwise positive-rate gaps (percentage points, and binary standardized mean difference SMD): train vs calibration: -2.37 pp, SMD -0.055; train vs test: -0.72 pp, SMD -0.017; calibration vs test: +1.64 pp, SMD +0.038. Overall y_loss x partition chi-square: chi2=1.231, df=2, p=0.5405.

## 5. Overall category distribution differences

Category x partition chi-square test: chi2=29.649, df=18, p=0.0410; Cramer's V=0.0781. Minimum expected cell count=3.75; 2 cells have expected count <5, so the chi-square p-value is only approximate for sparse categories.

Partition-size goodness-of-fit check against 50/25/25: chi2=0.0004, df=2, p=0.9998 (row proportions 49.98% / 25.01% / 25.01%).

| Pair | Total variation distance | Jensen-Shannon divergence (log2) | Max abs category pp diff | Max abs SMD | Mean abs SMD | Categories with abs(SMD) >= 0.10 | >= 0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train vs calibration | 0.0719 | 0.0063 | 2.95 pp | 0.092 | 0.057 | 0 | 0 |
| train vs test | 0.0669 | 0.0063 | 3.63 pp | 0.131 | 0.053 | 1 | 0 |
| calibration vs test | 0.0691 | 0.0111 | 6.58 pp | 0.222 | 0.054 | 1 | 1 |

TVD is 0.5 * sum(abs(p_i - q_i)); JSD is symmetric Jensen-Shannon divergence in bits; SMD is the binary standardized mean difference `(p_i - p_j) / sqrt((p_i(1-p_i) + p_j(1-p_j))/2)` for category prevalence (or positive label rate), where p_i and p_j are within-partition proportions.

## 6. Missing categories

All 10 benchmark categories are present in every partition; no category is missing from train, calibration, or test. The smallest cells are `live_parallel` (train 4, calibration 5, test 6) and `live_parallel_multiple` (train 8, calibration 9, test 7); their percentages, failure rates, and standardized differences should be interpreted with small-sample caution.

## 7. Standardized distribution differences between partitions

Values below are signed prevalence differences in percentage points (left minus right) and binary SMD for each category; positive SMD means the category is more prevalent in the first partition. Conventional descriptive guides: |SMD| < 0.10 negligible, 0.10-0.20 small, >= 0.20 moderate-or-larger, but these are not hard adequacy cutoffs.

| Category | Train-Cal pp diff | Train-Cal SMD | Train-Test pp diff | Train-Test SMD | Cal-Test pp diff | Cal-Test SMD |
|---|---:|---:|---:|---:|---:|---:|
| `java` | +1.07 | +0.058 | -0.57 | -0.028 | -1.64 | -0.086 |
| `javascript` | -0.16 | -0.013 | -0.33 | -0.025 | -0.16 | -0.012 |
| `live_multiple` | -2.76 | -0.056 | -3.42 | -0.069 | -0.66 | -0.013 |
| `live_parallel` | -0.49 | -0.065 | -0.66 | -0.081 | -0.16 | -0.017 |
| `live_parallel_multiple` | -0.82 | -0.080 | -0.49 | -0.052 | +0.33 | +0.029 |
| `live_simple` | -2.95 | -0.092 | +3.63 | +0.131 | +6.58 | +0.222 |
| `multiple` | +1.73 | +0.065 | -0.08 | -0.003 | -1.81 | -0.067 |
| `parallel` | +0.50 | +0.019 | -1.15 | -0.042 | -1.64 | -0.061 |
| `parallel_multiple` | +1.73 | +0.067 | +1.08 | +0.041 | -0.66 | -0.026 |
| `simple` | +2.15 | +0.058 | +1.99 | +0.054 | -0.16 | -0.005 |

The same per-category values, absolute SMDs, failure-rate differences, and presence flags are available in columns of `results/phase2/split_category_distribution.csv`.

## Comparability assessment for evaluation

- **Category comparability:** All 10 categories are represented in every partition. The overall category x partition chi-square p-value is 0.0410 (Cramer's V = 0.0781, with 2 sparse expected cells <5), indicating a small but non-zero composition imbalance; pairwise TVD is 0.0669-0.0719 and max pairwise per-category |SMD| is 0.222. The main localized imbalance is `live_simple` (train 10.21%, calibration 13.16%, test 6.58%; calibration vs test SMD +0.222, train vs test +0.131), plus smaller-category jitter (e.g., `java` 4.03% / 2.96% / 4.61%, `live_multiple` 41.32% / 44.08% / 44.74%; `live_parallel` cells n=4-6). The split was grouped rather than category-stratified by design, and the distributions are sufficiently comparable for aggregate evaluation, but category-stratified reporting is needed and composition imbalance for `live_simple` and sparse categories should be flagged.
- **Label comparability:** Overall positive (`y_loss=1`) rates are close across partitions (train 23.62%, calibration 25.99%, test 24.34%; max pairwise gap 2.37 pp; max binary SMD 0.055), and the overall y_loss x partition chi-square test shows no strong evidence of overall prevalence imbalance. Per-category failure rates vary more in small categories due to limited counts, so category-specific calibration/risk estimates will be noisier there.
- **Evaluation guidance:** Use the locked split as-is; do not re-split or re-balance it. Keep test labels/performance untouched until the pre-specified final evaluation. Report pooled metrics and category-stratified diagnostics, and treat sparse-category differences and residual composition imbalance as limitations rather than reasons to alter the frozen split.
