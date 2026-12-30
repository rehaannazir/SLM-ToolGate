# V3 Research Completion Audit

**Date:** 2026-12-30  
**Scope:** Final audit of Stage 3 repeated-split analysis, Stage 4 Qwen schema-drift status, Stage 5 deferred Llama scope, all-18-`COMPLETE` feature extraction, human adjudication status, and data licensing/provenance.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Stage 3 repeated group-disjoint split audit — `COMPLETE`

- `1,000` repeated group-disjoint splits over `1,216` out-of-sample rows
  (`608` calibration + `608` locked-test partitions, `1,151` near-duplicate
  groups), `seed=20261230`, `alpha=0.05`, loss unit `near_duplicate_groups`.
- Frozen LightGBM C probabilities and frozen Platt calibrator; fresh per-split
  group CRC threshold selection on calibration arm only; no model retraining or
  calibrator refit.
- Key measured results: selected lambda mean `0.191040` (std `0.026727`, p05
  `0.155807`, median `0.182906`, p95 `0.236988`); held-out coverage mean
  `0.5896`; empirical joint risk mean `0.0468`; group mean bounded loss mean
  `0.0488`; conditional failure rate mean `0.0786` (descriptive only);
  calibration-bound violation rate `0.0`; zero-coverage fallbacks `0`.
- Outputs isolated under `results/v3/stage3_repeated_splits/`; report:
  `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`.
- Interpretation preserved: CRC controls group-level expected bounded loss under
  exchangeability; it is not a per-split guarantee and does not control the
  conditional failure rate.

## 2. Stage 4 live Qwen schema-drift re-inference — `BLOCKED`

- `results/v3/stage4_qwen_schema_drift/status.json`: `status=BLOCKED`,
  `experiment_executed=false`, `n_predictions_generated=0`,
  `no_fabricated_outputs=true`.
- Protocol preserved: `Qwen/Qwen2.5-3B-Instruct` revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`, greedy, `max_new_tokens=512`
  (retry `1024`), seed `42`, `608` locked-test rows, drift map from Phase 5A.
- Measured blockers: local cache has tokenizer/config only (`0` weight files,
  `0` weight bytes); CUDA GPU unavailable (`torch 2.9.1+cpu`).
- Canonical report: `reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md`; older
  `STAGE4_QWEN_SCHEMA_DRIFT.md` remains consistent.

## 3. Stage 5 Llama cross-model live inference — `DEFERRED`

- `results/v3/stage5_llama_cross_model/status.json`: `status=DEFERRED`,
  `experiment_executed=false`, `n_predictions_generated=0`; exact decision
  phrase `DEFERRED — Single-model research scope selected for this release.`
- No Llama implementation, download, calls, features, or predictions were
  generated. Environment observations (`0` Llama weights; no `vllm`/`llama_cpp`/
  `bitsandbytes`; CPU-only torch) are recorded in `status.json` as context, not
  as a deferred-task blocker.
- Existing Phase 5C blocked historical record is unchanged.
- Report: `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`.

## 4. Exact 18-feature extraction — `COMPLETE`

- All `18/18` feature definitions now carry `COMPLETE` status.
- Recovered exact V5.2 notebook definitions for `arg_grounding_frac` and
  `query_tool_cosine`; full-row verification:
  - `arg_grounding_frac`: `3,175/3,175` present exact (`0` mismatches,
    `0` missing-pattern mismatches across `3,975` rows);
  - `query_tool_cosine`: `3,134/3,134` within `1e-6` (`0` mismatches, MAE
    `8.05e-8`, max abs error `5.30e-7`, `0` missing-pattern mismatches);
  - structural/schema counts exact; recorded-value identity replay `71,550`
    checks, `0` mismatches.
- Fail-closed all-`COMPLETE` gate remains enforced and tested.
- Canonical report: `reports/v3/COMPLETE_FEATURE_VERIFICATION.md`.

## 5. Human adjudication — infrastructure `COMPLETE`, results `BLOCKED`

- `reports/v3/ADJUDICATION_STATUS.md`: `BLOCKED`, `0` label files, `0` label
  rows, `0` reviewers, `0` labeled items, Krippendorff alpha `None`, pairwise
  kappa `{}`. No labels or agreement metrics fabricated.
- 40-item blank pilot template and register (all `UNASSIGNED`), rubric,
  instructions, validation, agreement CLI, and Streamlit review tab implemented
  and tested.
- Canonical report: `reports/v3/HUMAN_ADJUDICATION_COMPLETION.md`.

## 6. Licensing, provenance, and governance — verification `COMPLETE`, redistribution `BLOCKED`

- Dataset/model/feature provenance and hashes are documented in
  `reports/v3/DATA_AND_MODEL_PROVENANCE.md`.
- BFCL/Gorilla and reference-PDF redistribution terms remain unresolved;
  `data/`, `models/`, and `results/` remain gitignored and excluded from
  packaging. No public redistribution was performed.

## 7. Final classifications (kept distinct)

| Classification | Result | Basis |
|---|---|---|
| **ACADEMIC RESEARCH PROJECT COMPLETE** | **YES (`COMPLETE`)** for in-scope deliverables | Frozen Phase 1–5 research corpus preserved; Stage 3 repeated-split audit `COMPLETE`; exact 18-feature extractor verified all `COMPLETE`; operational V3 implementation and verification completed; external-resource-dependent live Qwen run (`BLOCKED`) and human labels (`BLOCKED`) and out-of-scope Llama work (`DEFERRED`) are transparently documented with zero fabricated outputs. |
| **LIVE QWEN TOOL-GATE SYSTEM VERIFIED** | **NO (`BLOCKED`)** | `0` live Qwen predictions; no local Qwen weight files; CPU-only host; Stage 4 not executed. Pipeline integration is tested with synthetic/annotated traces, not real Qwen generation. |
| **PRODUCTION READY** | **NO (`PARTIAL` local reference system)** | Local validation passes, but live Qwen runtime, human adjudication labels, Docker build/run, licensing clearance, load testing, and production operations remain open. |
