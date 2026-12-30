# V3 Qwen Schema-Drift Results (Stage 4)

**Date:** 2026-12-30  
**Status:** `BLOCKED`  
**Live model predictions generated:** `0`

## 1. Executive result

Stage 4 live Qwen schema-drift re-inference was **not executed** on this host.
`results/v3/stage4_qwen_schema_drift/status.json` records:

- `status = "BLOCKED"`
- `experiment_executed = false`
- `n_predictions_generated = 0`
- `decision = "blocked; no live Qwen schema-drift predictions were generated and the existing synthetic feature-level Phase 5A diagnostic is not substituted"`
- `no_fabricated_outputs = true`
- `no_frozen_changes = true`

No live Qwen outputs, token log-probabilities, feature vectors, or risk
decisions were generated. The existing `results/phase5/schema_drift/` Phase 5A
experiment remains an explicitly synthetic feature-level diagnostic and was not
modified, relabeled, or substituted as a live run.

## 2. Preserved original protocol (for a future authorized run)

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` |
| Pinned revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Original runtime | `cuda:Tesla T4/torch.float16` |
| Decoding | greedy (`do_sample=false`), `max_new_tokens=512`, retry `1024`, seed `42`, repetition penalty `1.0` |
| Evaluation pool | `608` frozen locked-test rows |
| Drift source | `results/phase5/schema_drift/schema_drift_parameter_map.csv` |
| Target | live re-inference under schema drift, then the frozen 18-feature extractor and frozen RiskGate without retraining |

## 3. Measured blockers on this host

From the Stage 4 environment feasibility probe:

1. The local Hugging Face cache for
   `Qwen/Qwen2.5-3B-Instruct` revision
   `aa8e72537993ba99e69dfaafa59ed015b17504d1` contains **no model weight
   files** (tokenizer/config only; `0` weight files, `0` weight bytes).
2. CUDA GPU is unavailable (`torch 2.9.1+cpu`, `cuda_available=false`); the host
   is CPU-only.

These are hard blockers for real Qwen inference. No weights were downloaded
(profiles set `allow_model_download=false` and `allow_network=false`; adapter is
`local_files_only=True`).

## 4. Synthetic Phase 5A diagnostic boundary (unchanged)

The historical Phase 5A outputs remain a synthetic feature-level perturbation
study (`seed=20261230`, `20%` parameter rename, token/log-probability features
held fixed, never fabricated). For context only, the frozen historical summary
reports locked-test coverage change `0.5757 -> 0.3865` and empirical joint risk
`0.0395 -> 0.0609`, but this is **not** live Qwen schema-drift re-inference and
must not be described as such.

## 5. Runner contract

`src/run_qwen_schema_drift.py` always performs local availability checks first.
If authorized local weights and a valid runtime are present, it can invoke the
local adapter path; otherwise it writes the blocked status record and exits with
the documented blocked code. It refuses to fall back to recorded Qwen outputs or
synthetic feature drift.

## 6. Preservation and conclusion

- No frozen dataset, split, label, model, calibrator, threshold, config, or
  Phase 1–5 result was modified.
- New artifacts live only under `results/v3/stage4_qwen_schema_drift/` and
  `reports/v3/`.
- **Stage 4 Qwen schema-drift results:** `BLOCKED` with `0` live predictions.
- **LIVE QWEN TOOL-GATE SYSTEM VERIFIED:** **NO (`BLOCKED`)** for the same
  missing-weight/CPU-only reason; see `reports/v3/QWEN_RUNTIME_VERIFICATION.md`.
