# Phase 5 Experiment B: Window Recalibration Diagnostic

**Scope:** Exploratory deterministic repeated-window diagnostic; no model retraining, no calibrator refitting, and no change to the frozen threshold.

## 1. Protocol

- Alpha: `0.05`; loss unit: `near_duplicate_groups`; frozen comparison threshold: `0.17501723653727247`.
- Window sizes: `k = [50, 100, 200, 400]` groups; **250** deterministic repeated windows per k (total 1000 windows).
- Calibration pool: 608 rows / 573 groups from the frozen calibration partition.
- Evaluation pool: 608 rows / 578 groups from the frozen test partition.
- Each window samples k calibration groups and k evaluation groups without replacement with deterministic seeds; calibration and evaluation groups are disjoint by partition and verified disjoint per window.
- Threshold selection uses **only calibration-window scores and labels**. Evaluation/test labels never enter the calibration threshold calculation for any window. The frozen threshold is applied to the identical evaluation subset.

## 2. Aggregate comparison

| k | Policy | Windows | Eval groups | Eval rows mean | Coverage mean | Coverage median | Joint risk mean | Conditional rate median | Group mean loss mean | Eval corrected bound mean | Realized risk violation rate | Eval bound violation rate | λ mean | λ std | Zero fallback rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | frozen_policy | 250 | 50 | 52.56 | 0.5730 | 0.5686 | 0.035701 | 0.0625 | 0.037520 | 0.056392 | 0.3000 | 0.5920 | 0.175017 | 0.000000 | 0.0000 |
| 50 | window_policy | 250 | 50 | 52.56 | 0.4431 | 0.4706 | 0.025322 | 0.0417 | 0.026400 | 0.045490 | 0.1920 | 0.3440 | 0.134417 | 0.073825 | 0.0000 |
| 100 | frozen_policy | 250 | 100 | 105.11 | 0.5755 | 0.5794 | 0.039193 | 0.0667 | 0.041160 | 0.050653 | 0.2360 | 0.4040 | 0.175017 | 0.000000 | 0.0000 |
| 100 | window_policy | 250 | 100 | 105.11 | 0.5494 | 0.5625 | 0.038932 | 0.0625 | 0.040140 | 0.049644 | 0.3040 | 0.4200 | 0.181437 | 0.076433 | 0.0000 |
| 200 | frozen_policy | 250 | 200 | 210.28 | 0.5773 | 0.5787 | 0.039585 | 0.0678 | 0.041600 | 0.046368 | 0.1560 | 0.2720 | 0.175017 | 0.000000 | 0.0000 |
| 200 | window_policy | 250 | 200 | 210.28 | 0.5705 | 0.5634 | 0.040211 | 0.0677 | 0.041700 | 0.046468 | 0.2320 | 0.3280 | 0.180011 | 0.051790 | 0.0000 |
| 400 | frozen_policy | 250 | 400 | 420.60 | 0.5751 | 0.5748 | 0.039226 | 0.0691 | 0.041240 | 0.043631 | 0.0240 | 0.0800 | 0.175017 | 0.000000 | 0.0000 |
| 400 | window_policy | 250 | 400 | 420.60 | 0.5684 | 0.5660 | 0.038485 | 0.0687 | 0.040340 | 0.042733 | 0.0440 | 0.0840 | 0.172335 | 0.017191 | 0.0000 |

## 3. Threshold stability

| k | Minimum positive bound 1/(k+1) | λ mean | λ std | λ p05 | λ median | λ p95 | λ max | Unique λ values | Zero-fallback count |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.019608 | 0.134417 | 0.073825 | 0.057850 | 0.120185 | 0.305440 | 0.376418 | 159 | 0/250 |
| 100 | 0.009901 | 0.181437 | 0.076433 | 0.079998 | 0.160622 | 0.323436 | 0.383476 | 139 | 0/250 |
| 200 | 0.004975 | 0.180011 | 0.051790 | 0.118093 | 0.164966 | 0.293480 | 0.383078 | 92 | 0/250 |
| 400 | 0.002494 | 0.172335 | 0.017191 | 0.155807 | 0.167572 | 0.207822 | 0.271160 | 31 | 0/250 |

## 4. Finite-sample interpretation and non-claims

- The corrected-bound floor `1/(k+1)` is coarse at k=50 (0.0196) and decreases as k grows; candidate thresholds are observed score values, so coverage changes in discrete jumps and threshold selection at small k is unstable.
- Violation counts/rates here are empirical frequencies across repeated finite evaluation windows, not proof of a distribution-free guarantee. Realized group risk can exceed `alpha` even when a selection-stage corrected bound is satisfied.
- The conditional failure rate `executed failures / executed` is reported descriptively and is **not** controlled by the CRC bound; some windows exceed `alpha` in conditional rate even when joint/group risk is lower.
- The window policy is not substituted for the frozen policy and no threshold was tuned on the locked-test labels; calibration thresholds use calibration-partition labels only. Test labels are used only to evaluate the paired windows in this exploratory diagnostic.
- Phase 1-4 artifacts were hash-verified unchanged before and after the experiment.

## 5. Artifacts

- `results/phase5/window_recalibration/window_policy_runs.csv` (per-window records; 1000 rows)
- `results/phase5/window_recalibration/window_recalibration_summary.csv`
- `results/phase5/window_recalibration/window_threshold_stability.csv`
- `results/phase5/window_recalibration/window_recalibration_summary.json`
