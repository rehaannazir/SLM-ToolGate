# V3 Stage 5: Llama Cross-Model Live Inference

**Status:** `DEFERRED`

## Decision

`DEFERRED — Single-model research scope selected for this release.`

No Llama model outputs, token statistics, features, or gate decisions were
generated. The existing V2 Phase 5C feasibility artifact reported
`blocked` and was left unchanged. Llama implementation, model
download, and execution are explicitly out of scope for this single-model
Qwen/Qwen2.5-3B-Instruct release.

## Environment observations on this host (not a deferred-task blocker)

- no Llama model weight files found in local Hugging Face cache
- no optimized Llama runtime (vllm/llama_cpp) installed; transformer CPU path only
- CUDA GPU unavailable; host is CPU-only

## Cache and runtime evidence

- Candidate model IDs checked: `4`
- Weight files found: `0`
- Portable libraries: `{"accelerate": true, "bitsandbytes": false, "llama_cpp": false, "torch": true, "transformers": true, "vllm": false}`
- Torch version: `2.9.1+cpu`; CUDA: `False`

## Protocol if resources are supplied

The runner `src/run_llama_cross_model.py` requires a local weight directory or
explicitly authorized model cache and uses the exact 18-feature extractor and
the frozen Qwen-trained RiskGate without retraining. Outputs would be isolated
under `results/v3/stage5_llama_cross_model/` and never substituted into frozen
Phase 4/5 evidence.

## Preservation

No frozen dataset, split, label, model, calibrator, threshold, or historical
result was modified.
