# Phase 5 Readiness and Roadmap Audit

**Date:** 2026-12-30  
**Scope:** Phase 5, Weeks 9-10 (schema-drift stress test, window recalibration, optional cross-model diagnostic, consolidated comparison, final documentation). This report is a preflight/audit record. All exploratory Phase 5 work reads and preserves frozen Phase 1-4 artifacts.

## 1. Preflight inventory

The repository was inspected before new Phase 5 output generation:

- Draft report: `reports/PROJECT_REPORT_DRAFT.md` (Phase 4 plus Weeks 7-8 draft, 8 top-level sections).
- Offline gate package: `src/gate/` (`gate_config.py`, `schemas.py`, `risk_gate.py`, `__init__.py`).
- Master Weeks 7-8 runner: `src/run_project_pipeline.py`.
- Frozen Phase 2/3/4 outputs under `results/phase2/`, `results/phase3/`, `results/phase4/`, `results/gate/`, `results/comparison/`, and `reports/figures/`.
- No `reports/phase5/` or `results/phase5/` directory existed at preflight; no Phase 5 scripts existed.
- No corrected 10-week plan file was found in the repository (searched all markdown/text files and file names). Weeks 7-8 and Phase 5 were executed against the user-supplied Phase 5 specification, without altering earlier frozen plans/artifacts.

## 2. Frozen-artifact hash verification

`verify_all_frozen_artifacts()` passed before Phase 5 experimentation:

| Artifact | SHA-256 |
|---|---|
| Official AST cohort (`data/processed/phase2_official_ast_v1.csv`) | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Frozen split (`data/processed/phase2_official_ast_split_v1.csv`) | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| Frozen LightGBM C model | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| Frozen Platt calibrator | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| Frozen isotonic candidate | `7b1af98692a803330c134281f682c263650967a2e13f3c2c90799b2ab5b7931b` |
| Phase 3 manifest | `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb` |
| Phase 4 manifest | `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876` |
| Phase 3 CRC results | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` |

Verification results: Phase 2 snapshot unchanged (71 files), Phase 3 manifest 28/28 artifacts matched, Phase 4 manifest 18/18 artifacts matched (17 generated hashes checked), and the combined frozen snapshot contains 119 files. Frozen policy values are unchanged: `alpha = 0.05`, `lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`, policy `group_crc_alpha_0.05`.

## 3. Baseline verification

- Prior test suite: **135 passed** before Phase 5 additions (includes Phase 1-4, gate, replay, comparison tests).
- Frozen cohort: 2,431 rows, 1,838 non-failures, 593 failures, 2,296 near-duplicate groups.
- Split: 1,215 train / 608 calibration (573 groups) / 608 locked test (578 groups), with zero group overlap across partitions.
- Locked-test primary-policy reference: 350 executed / 258 abstained, 24 executed failures, coverage 0.575658, empirical joint risk 0.039474, conditional failure rate 0.068571, group mean bounded loss 0.041522; all-execute: 608 executed, 148 failures, joint risk 0.243421.
- Approved structural missingness is limited to `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine` (3 rows in train and 3 in locked test).

## 4. Roadmap audit: repeated random splits and realized-risk violation rates

**Requirement checked:** Phase 3 methodology specified 500-1,000 repeated random splits to assess realized-risk violation rates of the calibrated CRC procedure.

**Audit finding:** This requirement was **not completed** in Phase 3. The Phase 3 report and artifact inventory contain model grouped-CV resampling, calibration-partition CRC thresholds, bounds, category diagnostics, and group exchangeability diagnostics, but no 500-1,000 repeated random split experiment and no realized-risk violation-rate table. No claim is made that this evidence exists.

**Action:** Recorded as a deferred Phase 3 evidence gap. A separately versioned group-aware repeated-split diagnostic for the Phase 3 calibration procedure would require a new sampling design that respects whole near-duplicate groups across all splits, recomputes/refits any calibration-stage calibration procedure inside each split, and defines realized-risk violations without touching the locked test. It is not silently backfilled into Phase 3.

**Phase 5 relationship:** Experiment B performs a distinct, explicitly labeled exploratory window-recalibration diagnostic (250 deterministic windows at each of k = 50, 100, 200, 400). It uses group-disjoint calibration and evaluation samples and reports realized group risk/bound violation frequencies, but it **does not** replace the missing Phase 3 500-1,000 repeated-split analysis and does not claim to retrofit Phase 3.

## 5. Environment and Qwen re-inference feasibility

Checked before Experiment A:

- Python 3.13; `torch 2.9.1+cpu`; `cuda_available = false`; no NVIDIA GPU tooling.
- Hugging Face cache contains `Qwen2.5-3B-Instruct` and `Qwen2.5-1.5B-Instruct` tokenizer/config files only; no `.safetensors` or PyTorch model weights are present locally.
- No retraining/refit is permitted, and no local Qwen model weights or inference script were supplied. CPU-only inference of a 3B model with low free RAM would not be feasible or faithful to the frozen generation protocol in this environment.
- Therefore actual Qwen re-inference under drifted schemas is **not feasible locally**. Experiment A is a synthetic, explicitly labeled feature-level schema-drift diagnostic that never fabricates token/log-probability features.

## 6. Phase 5 experiment scope and non-claims

- **Experiment A:** deterministic collision-free 20% parameter-identifier rename drift on frozen locked-test schemas, recomputing only exact schema-matching features from frozen parsed calls; documented monotone drift-label mapping; frozen gate and all-execute baseline; paired exploratory reuse of the 608 locked-test rows. No actual Qwen re-inference and no fabricated uncertainty features.
- **Experiment B:** deterministic repeated window recalibration at k = 50, 100, 200, 400 groups using frozen calibration-partition scores/labels for threshold selection only, evaluated on disjoint locked-test groups. Compares frozen and window thresholds using coverage, joint risk, group bounded loss, corrected bounds, conditional rate, violation counts/rates, and threshold stability. Does not claim conditional-rate control or a deployment guarantee.
- **Experiment C (optional):** check Llama availability after A/B; if unavailable, document blocker rather than fabricate features. If feasible, it would be separate from primary Qwen evidence and would evaluate the frozen Qwen-trained system without retraining.
- No Phase 1-4 artifact is regenerated or modified; all Phase 5 work is under Phase 5 paths/scripts/tests/docs.
