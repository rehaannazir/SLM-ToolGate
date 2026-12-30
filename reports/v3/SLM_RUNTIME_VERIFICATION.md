# V3 SLM Runtime Verification

**Date:** 2026-12-30  
**Scope:** Local-only Hugging Face adapter, runtime/resource inspection, and Stage 4/5 execution status.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Adapter implementation (`src/slm_toolgate/adapters/local_hf.py`)

| Property | Implementation / verification | Status |
|---|---|---|
| Local-only loading | `LocalHFAdapter` defaults to `local_files_only=True` and passes `local_files_only` to both `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`; network downloads are refused. | `COMPLETE` (code/unit tests) |
| Local directory validation | Requires at least one weight file with suffix `.safetensors`, `.bin`, `.pt`, or `.pth` larger than 1 MiB; missing/empty directories return `available=False`. | `COMPLETE` |
| Hugging Face cache validation | Fixed in this sprint: cache availability now delegates to `inspect_local_model` and requires at least one weight file `>= 100 MiB` among `.safetensors`, `.bin`, `.gguf`, `.pt`, `.pth`; tokenizer/config-only caches are rejected. Previously a cached `config.json` could be mistaken for availability. | `COMPLETE` |
| Greedy decoding and statistics | Deterministic greedy decoding by default (`do_sample=False`); optional seed; `max_new_tokens`; repetition penalty; per-step log-probability from `log_softmax`, predictive entropy, and top-1/top-2 log-probability margin from real logits. | `COMPLETE` (code/unit tests; not run on real weights) |
| Prompt token count | Uses tokenizer-encoded `input_ids` length for the templated chat prompt. | `COMPLETE` (code/unit tests) |
| Token-kind annotation | `_classify_token_kinds` marks decoded character spans after `"name"` and `"arguments"` as `name`/`args`; explicitly approximate annotation metadata, not benchmark ground truth. | `COMPLETE` (code/unit tests) |
| Real model generation | No local Qwen or Llama weight files are present; `generate()` with real weights was not executed on this host. | `BLOCKED` |

## 2. Feature mapping from a live trace

`token_statistics_from_trace` in `src/slm_toolgate/features/extractor.py`
computes:

- `gen_token_len`: supplied trace length or number of token steps.
- `mean_log_prob`: mean of natural-log token probabilities.
- `min_token_prob`: `exp(min(log_prob))` (minimum token probability).
- `mean_entropy`: mean of per-token entropies when present.
- `max_entropy`: maximum of per-token entropies when present.
- `mean_margin`: mean of per-token top-1/top-2 log-probability margins when present.
- `name_mean_log_prob` / `args_mean_log_prob`: mean log-probability over steps
  annotated `name` / `args`; left missing when no such steps exist.

Token-level fields are never synthesized or back-filled from recorded CSV
columns when a live trace lacks them.

## 3. Measured host environment and resource evidence

Measured read-only in this sprint:

| Item | Measured value |
|---|---|
| Python | `3.13.5` |
| Torch | `2.9.1+cpu`; CUDA available: `False` |
| Transformers / Accelerate | installed (`True` / `True`) |
| bitsandbytes / vllm / llama_cpp | not installed (`False` / `False` / `False`) |
| Qwen target | `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Qwen local cache | `0` weight files meeting threshold, `0` weight bytes, tokenizer/config files present: `True` |
| Qwen blockers | No local model weights; CUDA GPU unavailable (CPU-only host) |
| Llama candidates checked | 4 candidate IDs; `0` weight files found |
| Llama blockers | No Llama weights; no optimized runtime (`vllm`/`llama_cpp`); CPU-only host |

## 4. Stage 4 / Stage 5 status artifacts

- `results/v3/stage4_qwen_schema_drift/status.json`:
  `status = BLOCKED`, `experiment_executed = false`,
  `n_predictions_generated = 0`, `no_fabricated_outputs = true`,
  `no_frozen_changes = true`. Report:
  `reports/v3/STAGE4_QWEN_SCHEMA_DRIFT.md`.
- `results/v3/stage5_llama_cross_model/status.json`:
  `status = BLOCKED`, `experiment_executed = false`,
  `n_predictions_generated = 0`, `no_fabricated_outputs = true`,
  `no_frozen_changes = true`; existing V2 Phase 5C record remains `blocked`
  and unchanged. Report: `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`.
- Existing `results/phase5/schema_drift/` remains the explicitly synthetic
  feature-level Phase 5A diagnostic and was not reused or relabeled as live
  Qwen inference.

## 5. Runtime tests and limitations

Tests added or present and passing (focused run `32 passed` across
`tests/test_v3_production_service.py`, `tests/test_v3_execution.py`,
`tests/test_v3_research_and_features.py`):

- Refuses missing local model directory and empty directory without network.
- New regression test:
  `test_local_hf_adapter_refuses_cache_without_weights` creates a cache with
  `config.json` + `tokenizer.json` only and verifies `available=False`,
  reason mentions no local weight files, and `load()` raises.
- Token-kind annotation returns aligned species in `{"name","args","other",None}`.
- `inspect_local_model` detects a 101 MiB weight file in a custom directory and
  reports no weights for config-only directory.

**Limitations:** real-weight loading, device/dtype execution, answer quality,
and generated token statistics have not been observed on this host; only the
refusal paths and annotation logic were unit-tested. Supplying authorized local
weights on a suitable runtime is required before claiming live SLM runtime
verification.
