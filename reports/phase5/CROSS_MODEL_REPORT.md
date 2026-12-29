# Phase 5 Experiment C: Optional Llama Cross-Model Check

**Status:** `blocked`

## Decision

blocked; no Llama features or predictions were generated

No Llama inference was run, no Llama calls/features were generated, and no cross-model performance numbers are reported. The primary Qwen-based evidence is unchanged.

## Blockers

- no CUDA/GPU available (CPU-only torch)
- no Llama model files found in the local Hugging Face cache
- no optimized Llama runtime (vllm/llama_cpp) installed; transformers alone has no local Llama weights and no GPU
- local Ollama-compatible service is not reachable

## Environment checks

- Installed libraries: `{"accelerate": true, "bitsandbytes": false, "llama_cpp": false, "peft": false, "torch": true, "transformers": true, "vllm": false}`
- Torch version: `2.9.1+cpu`; CUDA available: `False`
- Local Hugging Face cache Llama files: `0`
- Ollama endpoint configured: `True` (localhost: `True`); reachable: `False`
- Ollama models exposed: `[]`
- `LLAMA_LLM_ENDPOINT` environment variable present: `False`

## Protocol if resources become available

A future separately versioned run would need to generate Llama calls and the same 18 features under the frozen prompt/schema protocol, then apply the frozen Qwen-trained LightGBM C -> Platt -> CRC RiskGate without retraining. It must be reported separately from the primary Qwen results and must not alter frozen artifacts.

## Artifacts

- `results/phase5/cross_model/cross_model_feasibility.json`
- `results/phase5/cross_model/cross_model_status.csv`

Frozen artifacts were hash-verified unchanged by this check.
