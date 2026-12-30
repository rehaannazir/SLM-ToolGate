# V3 Stage 4: Live Qwen Schema-Drift Re-Inference

**Status:** `BLOCKED`

## Decision

blocked; no live Qwen schema-drift predictions were generated and the existing synthetic feature-level Phase 5A diagnostic is not substituted.

No live Qwen outputs, token log-probabilities, features, or risk decisions were
generated. The existing `results/phase5/schema_drift/` experiment remains an
explicitly synthetic feature-level diagnostic and was not modified or reused
as a live model run.

## Original protocol (preserved for a future authorized run)

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` |
| Revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Original runtime | `cuda:Tesla T4/torch.float16` |
| Generation | greedy (`do_sample=false`), `max_new_tokens=512`, retry 1024, seed 42 |
| Evaluation pool | 608 frozen locked-test rows |
| Drift mapping | `results/phase5/schema_drift/schema_drift_parameter_map.csv` |

## Blockers observed on this host

- local model cache for Qwen/Qwen2.5-3B-Instruct revision aa8e72537993ba99e69dfaafa59ed015b17504d1 contains no model weight files (tokenizer/config only or absent)
- CUDA GPU unavailable; host is CPU-only

## Local cache evidence

- Candidates inspected: `2`
- Weight files meeting size threshold: `0`
- Total weight bytes: `0`
- Tokenizer/config files present: `True`

## Reproducible runner contract

`src/run_qwen_schema_drift.py` always performs the local availability check first.
If local weights and a valid runtime are present it can invoke the adapter module
`src/slm_toolgate/adapters/local_hf.py`; otherwise it writes this blocked record.
It refuses to fall back to recorded Qwen outputs or synthetic feature drift.

## Preservation

No frozen dataset, split, label, model, calibrator, threshold, or Phase 1-5
result was modified. New artifacts live under `results/v3/stage4_qwen_schema_drift/`
and `reports/v3/`.
