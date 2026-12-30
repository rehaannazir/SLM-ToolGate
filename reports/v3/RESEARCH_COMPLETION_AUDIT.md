# V3 Research Completion Audit

**Date:** 2026-12-30  
**Scope:** Audit of Stage 3 repeated-split methodology and report, Stage 4/5 blocked live-inference evidence, human adjudication readiness, and data licensing/provenance.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Stage 3 repeated group-disjoint split audit

**Status:** `COMPLETE`

- **Question:** Sensitivity of group-level CRC threshold selection, coverage,
  and realized risk to split randomness beyond the single frozen calibration /
  locked-test partition.
- **Pool:** 1,216 out-of-sample rows (608 frozen calibration partition + 608
  frozen locked-test partition), 1,151 near-duplicate groups (`group_id_near_0.9`).
- **Inputs pinned by SHA-256 in `results/v3/stage3_repeated_splits/repeated_split_summary.json`:**
  frozen calibration predictions (`f1b920b6...7691`), frozen locked-test
  predictions (`4b39facc...5b`), and frozen cohort
  (`8c9a838c...86abd`).
- **Design:** 1,000 repeated group-disjoint splits (`seed=20261230`, split seed
  increment `7919`, target calibration 608 rows); whole groups assigned to one
  arm; per-split CRC threshold selected only on calibration arm labels using
  frozen `select_group_level_crc_threshold` (`alpha=0.05`, loss unit
  `near_duplicate_groups`); evaluation labels used only for descriptive scoring
  after threshold selection. No model retraining, no calibrator refit, no
  reuse of the frozen threshold inside threshold selection.
- **Measured results (from `repeated_split_summary.json`):**
  - Selected lambda: mean `0.191040`, std `0.026727`, p05 `0.155807`, median
    `0.182906`, p95 `0.236988` (frozen lambda reference `0.17501723653727247`).
  - Held-out execution coverage: mean `0.5896`, std `0.0340`, p05 `0.5362`,
    p95 `0.6431`.
  - Held-out empirical joint risk: mean `0.0468`, std `0.0124`, p05 `0.0280`,
    p95 `0.0691`.
  - Group mean bounded loss: mean `0.0488`; conditional failure rate mean
    `0.0786` (descriptive only).
  - Tail rates: empirical joint risk > alpha in `0.3670` of splits; group
    bounded-loss bound > alpha in `0.4960`; calibration-arm corrected bound
    > alpha in `0.0000`; zero-coverage fallbacks `0`.
  - Frozen threshold as fixed reference: mean coverage `0.5764`, mean joint
    risk `0.0426`.
- **Audit check:** implementation matches report; tests check 1,000 unique
  splits, bounds `[0,1]`, non-null lambda, and group-disjointness invariant.
  `results/v3/stage3_repeated_splits/` is isolated from frozen Phase 3/4
  paths.
- **Interpretation preserved:** CRC targets expected group-uniform mean bounded
  loss under exchangeability, not a per-split deterministic guarantee and not
  conditional failure rate. No new distribution-free claim is made.

## 2. Stage 4 live Qwen schema-drift re-inference

**Status:** `BLOCKED`  
**Predictions generated:** `0`

- Required protocol preserved: `Qwen/Qwen2.5-3B-Instruct` revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`, greedy decoding,
  `max_new_tokens=512` (retry 1024), seed 42, 608 locked-test rows, parameter
  rename map from `results/phase5/schema_drift/schema_drift_parameter_map.csv`.
- Measured blockers: local cache has tokenizer/config only (`0` weight files,
  `0` weight bytes); CUDA GPU unavailable (`torch 2.9.1+cpu`).
- Artifacts: `results/v3/stage4_qwen_schema_drift/status.json` and
  `reports/v3/STAGE4_QWEN_SCHEMA_DRIFT.md` record `BLOCKED`,
  `experiment_executed=false`, `n_predictions_generated=0`.
- Existing Phase 5A outputs remain an explicitly synthetic feature-level
  diagnostic and were neither overwritten nor presented as live model output.

## 3. Stage 5 Llama cross-model live inference

**Status:** `BLOCKED`  
**Predictions generated:** `0`

- Required protocol preserved: candidate Llama IDs, same 18-feature schema and
  frozen Qwen-trained RiskGate without retraining, 608 locked-test rows.
- Measured blockers: `0` Llama weight files across four candidate IDs;
  `vllm`, `llama_cpp`, and `bitsandbytes` absent; `torch 2.9.1+cpu` CPU-only.
- Artifacts: `results/v3/stage5_llama_cross_model/status.json` and
  `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md` record `BLOCKED`,
  `experiment_executed=false`, `n_predictions_generated=0`; existing Phase 5C
  blocked record unchanged.

## 4. Human adjudication reviewer-ready package

**Infrastructure status:** `COMPLETE` (reviewer-ready, local-only)  
**Human label results status:** `BLOCKED`

- `adjudication/templates/pilot_review_template.csv`: 40 blank rows
  (40 items); `adjudication/register.csv`: 40 rows, all `UNASSIGNED`, 0 label
  rows; `adjudication/labels/`: no label CSVs (only `README.md`).
- Rubric, reviewer instructions, schema validation, per-reviewer label storage,
  Cohen kappa, Krippendorff nominal alpha, CLI report script, and Streamlit
  review tab are implemented and tested.
- Measured status report (`reports/v3/ADJUDICATION_STATUS.md`): `BLOCKED`,
  0 label files, 0 non-empty label rows, 0 reviewers, 0 labeled items,
  Krippendorff alpha `None`, pairwise kappa `{}`.
- Reviewer readiness caveat: template contains previews only; instructions
  require authorized local access to full question/schema context; labels must
  not be published before licensing review. No labels or agreement metrics were
  fabricated.

## 5. Licensing, provenance, and data governance

**Status:** `BLOCKED` for public redistribution/licensing clearance.

- `DATA_CARD.md` records benchmark origin as BFCL V5.2 / Gorilla
  (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, revision
  `f087fb14f26dd1829604c83abc0ceaec62269fd8`) run with Qwen2.5-3B-Instruct.
- Upstream license terms/redistribution permission were not verifiable in this
  environment; reference EDA PDF terms also remain third-party/unresolved.
- `LICENSE` covers original code/docs only; `/data/`, `/models/`, `/results/`
  remain gitignored and excluded from packaging. No public redistribution was
  performed.

## 6. Classification distinctions

| Classification | Result | Basis |
|---|---|---|
| **ACADEMIC RESEARCH PROJECT COMPLETE** | **PARTIAL / NOT CLAIMED as full V3 research extension** | Frozen V1/V2 Phase 1–5 research corpus preserved; Stage 3 mixed-status audit? No: Stage 3 audit is `COMPLETE`; Stage 4/5 live experiments are `BLOCKED`; human adjudication results `BLOCKED`. |
| **LIVE SLM TOOL-GATE SYSTEM VERIFIED** | **NO (`BLOCKED`)** | `0` live Qwen/Llama predictions; no local model weights; live extraction intentionally fails closed on two `PARTIAL` features. |
| **PRODUCTION READY** | **NO (`PARTIAL` local reference system)** | Local validation and controls pass, but live SLM execution, human adjudication, Docker build/run, release licensing, and production operations remain open. |
