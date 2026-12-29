# Phase 5 Final Execution Summary (Weeks 9-10)

**Date:** 2026-12-30  
**Status:** Complete; full test suite **158 passed** (135 pre-existing + 23 new Phase 5 tests). All 119 frozen Phase 1-4 files verified unchanged before and after Phase 5 generation. No retraining, calibrator refit, threshold change, or frozen dataset/split regeneration occurred.

## A. Roadmap audit

- No corrected 10-week plan file exists in the repository; Weeks 7-8 and Phase 5 followed the user-supplied specification without modifying prior artifacts.
- Phase 3 requirement for 500-1,000 repeated random splits and realized-risk violation rates was **not completed**. Phase 3 reports/artifacts contain grouped-CV resampling and calibration CRC bounds but no such repeated-split experiment. Recorded as a **deferred evidence gap** in `reports/phase5/PHASE5_READINESS_REPORT.md` and the final report. Phase 5B is a distinct exploratory window diagnostic and does **not** replace it.
- Preflight verified frozen hashes: cohort `8c9a838c...`; split `78708686...`; model `53f178c1...`; Platt `922024cc...`; Phase 3 manifest `22cfe7b4...`; Phase 4 manifest `bb2fe211...`; CRC results `5768a655...`; Phase 2 snapshot 71 files, Phase 3 28 artifacts, Phase 4 18 artifacts, combined 119 frozen files.

## B. Parameter rename/schema-drift experiment (Experiment A)

- Artifacts: `results/phase5/schema_drift/`, report `reports/phase5/SCHEMA_DRIFT_REPORT.md`.
- Actual Qwen re-inference infeasible locally: CPU-only torch 2.9.1+cpu, no CUDA, HF cache contains Qwen tokenizer/config only (no weight files). Did not fabricate token/log-probability features.
- Synthetic feature-level paired exploratory diagnostic reusing the 608 frozen locked-test rows (578 groups).
- Deterministic seed `20261230`; collision-free rename of **199/997** eligible parameter identifiers (selected fraction 0.1996, target 0.20); recursive schema transformation of nested `properties` and `required`.
- Drift label mapping: `y_drift = 1` if original label 1, else 1 if parsed call is schema-inconsistent under transformed schema. Transitions: 0->1 = 198, 0->0 = 262, 1->1 = 148, 1->0 = 0; mismatch rows = 282; rows touching renamed parameter = 275.
- Schema-matching features recomputed: `required_coverage` changed on 203 rows, `unknown_param_frac` on 275 rows; all other 16 features (including token/log-probability/uncertainty) held exactly unchanged and never fabricated. `name_in_schema_frac` verified unchanged.
- Frozen gate baseline reproduced Phase 4 with 0 probability and 0 decision mismatches.
- Results (frozen LightGBM C -> Platt -> frozen group CRC, alpha 0.05, lambda 0.17501723653727247):
  - Baseline: executed 350/608, coverage 0.575658, failures 24, joint risk 0.039474, conditional 0.068571, group loss 0.041522, corrected bound 0.043178.
  - Under drift: executed 235/608, coverage 0.386513, failures 37, joint risk 0.060855, conditional 0.157447, group loss 0.060554, corrected bound 0.062176.
  - All-execute original labels: 608 executed, 148 failures, joint risk 0.243421; all-execute drift labels: 608 executed, 346 failures, joint risk 0.569079.

## C. Window recalibration (Experiment B)

- Artifacts: `results/phase5/window_recalibration/`, report `reports/phase5/WINDOW_RECALIBRATION_REPORT.md`.
- Protocol: k = 50, 100, 200, 400 groups; 250 deterministic windows per k (1,000 windows total); group-disjoint calibration (573 groups) and test (578 groups) partitions; calibration/evaluation samples disjoint per window; threshold selection uses calibration-window scores and labels only; evaluation labels used only for paired scoring. Frozen threshold applied to identical evaluation subsets.
- Key mean results (frozen comparator -> window-recalibrated):
  - k=50: coverage 0.5730 -> 0.4431; joint risk 0.0357 -> 0.0253; median conditional rate 0.0625 -> 0.0417; group loss 0.0375 -> 0.0264; realized group-risk violation rate 0.300 -> 0.192; evaluation bound violation 0.592 -> 0.344; lambda std 0 -> 0.0738; zero fallback 0 for both.
  - k=100: coverage 0.5755 -> 0.5494; joint risk 0.0392 -> 0.0389; violation rate 0.236 -> 0.304; bound violation 0.404 -> 0.420.
  - k=200: coverage 0.5773 -> 0.5705; joint risk 0.0396 -> 0.0402; violation rate 0.156 -> 0.232; bound violation 0.272 -> 0.328.
  - k=400: coverage 0.5751 -> 0.5685; joint risk 0.0392 -> 0.0385; violation rate 0.024 -> 0.044; bound violation 0.080 -> 0.084; lambda std 0 -> 0.0172.
- Small-window corrected-bound floor `1/(k+1)` is 0.0196 at k=50 versus 0.0025 at k=400; candidate thresholds are discrete observed scores. Conditional-rate exceedance remains high (e.g., 0.440 at k=50 window, 0.948 at k=400 window) and is explicitly not controlled by CRC. No distribution-free or conditional-rate guarantee is claimed.

## D. Optional Llama cross-model result (Experiment C)

- Status: **blocked**; experiment not executed; 0 predictions/features generated.
- Artifacts: `results/phase5/cross_model/cross_model_feasibility.json`, `cross_model_status.csv`, report `reports/phase5/CROSS_MODEL_REPORT.md`.
- Blockers: CPU-only torch (no CUDA/GPU); no Llama model files in HF cache; no optimized Llama runtime (`vllm`/`llama_cpp`); local Ollama endpoint (`http://127.0.0.1:11434`) not reachable, hence no Llama model exposed.

## E. Phase 5 comparison and figures

- `src/build_phase5_comparison.py` generated `results/phase5/phase5_comparison.csv` (13 rows: 4 Experiment A, 8 Experiment B, 1 blocked Experiment C) and `results/phase5/phase5_comparison_summary.json`.
- Four required PNGs under `reports/phase5/figures/`: `schema_drift_comparison.png`, `window_recalibration_comparison.png`, `coverage_risk_comparison.png`, `calibration_drift_comparison.png`; all verified PNG/nonempty.
- Master runner `src/run_phase5_pipeline.py` runs A/B/C/comparison/final report and writes `results/phase5/phase5_pipeline_summary.json`.

## F. Final report

- `reports/FINAL_PROJECT_REPORT.md` generated with **18 numbered sections** (preserving/updating draft content, removing the obsolete "Phase 5 not started" limitation); explicitly separates grouped CV, calibration CRC, locked-test, Weeks 7-8, and Phase 5 exploratory scopes. Existing `reports/PROJECT_REPORT_DRAFT.md` preserved.

## G. Dataset card and repository documentation

- Added `DATA_CARD.md` (composition, labels, features, missingness, splits, provenance gaps, licensing/redistribution caution, out-of-scope uses).
- Added `REPRODUCIBILITY.md` (commands, pinned environment, deterministic seeds, frozen hashes, limitations).
- Added `requirements.txt` with pinned core dependencies and optional torch/transformers notes.
- Added `README.md` with results, layout, quick start, scope/non-claims, security notes.
- Benchmark licensing/redistribution status documented honestly: no verified upstream BFCL/Gorilla license/terms or redistribution permission bundled; treat raw/derived benchmark data as potentially restricted and do not publicly redistribute without upstream verification. No credentials/API keys/private data included.

## H. Repository cleanup

- Phase 5 outputs confined to `results/phase5/`, `reports/phase5/`, `reports/FINAL_PROJECT_REPORT.md`, `reports/FINAL_PRESENTATION_OUTLINE.md`, root docs, Phase 5 scripts, and Phase 5 tests.
- Frozen Phase 1-4 artifacts unchanged (119-file snapshot before/after; `verify_all_frozen_artifacts()` passed).
- No temp/debug scripts left in repository root; local `.pytest_cache` and Python `__pycache__` directories were removed after final validation.

## I. Presentation outline

- Added `reports/FINAL_PRESENTATION_OUTLINE.md` with **12 planned sections**, key tables/plots, evidence-discipline speaker notes, and backup slide candidates.

## J. Tests

- Added 23 Phase 5 tests in `tests/test_phase5_schema_drift.py`, `tests/test_phase5_window_recalibration.py`, `tests/test_phase5_comparison_and_reporting.py` covering drift mapping determinism, rename collision prevention, recursive schema transformation, label mapping, frozen model/calibrator/dataset/split hashes, group separation, calibration/evaluation separation, no future-label leakage, CRC calculations (including ties/fallback), valid coverage/risk metrics, reproducible outputs, docs/report checks, optional Llama blocked status, and no Phase 1-4 modifications.
- New Phase 5 suite: 23 passed. Full suite: **158 passed** in 129.11s (`results/phase5/pytest_results.txt`). All 135 prior tests preserved.

## K. Outstanding submission issues

1. Upstream BFCL source JSON/checker provenance not supplied; fresh upstream verification and license/redistribution check remain necessary.
2. Human label adjudication/correction register and forced priority cases remain outstanding; do not extrapolate audit results as completed human validation.
3. Phase 3 500-1,000 repeated random split realized-risk diagnostic remains deferred, requiring a separately versioned group-aware design.
4. Actual Qwen schema-drift re-inference and optional Llama cross-model evaluation require external compute/weights/APIs; neither was simulated or claimed.
