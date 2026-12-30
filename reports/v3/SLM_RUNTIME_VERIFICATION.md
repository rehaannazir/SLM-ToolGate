# V3 SLM Runtime Verification

**Date:** 2026-12-30  
**Canonical report:** [`QWEN_RUNTIME_VERIFICATION.md`](QWEN_RUNTIME_VERIFICATION.md).

This file is retained for link compatibility. Current status:

- Local-only Hugging Face adapter (`src/slm_toolgate/adapters/local_hf.py`)
  implemented and unit-tested: `local_files_only=True`, weight-file availability
  threshold (`>= 100 MiB`), greedy decoding, per-token log-probability /
  entropy / margin, approximate name/args span annotation.
- Host runtime measured: Python `3.13.5`, `torch 2.9.1+cpu`,
  `cuda_available=false`; Qwen target `Qwen/Qwen2.5-3B-Instruct` revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`; local cache has `0` weight files
  (`0` bytes), tokenizer/config present only.
- Stage 4 live Qwen schema-drift re-inference: `BLOCKED`, `0` predictions
  (`results/v3/stage4_qwen_schema_drift/status.json`).
- Stage 5 Llama cross-model: `DEFERRED — Single-model research scope selected
  for this release.` `0` predictions; no Llama downloads/runs.
- Existing `results/phase5/schema_drift/` remains the explicitly synthetic
  feature-level diagnostic and is not relabeled as live Qwen inference.

Actual Qwen generation with real weights remains `BLOCKED`; no live Qwen token
probabilities or predictions were fabricated.
