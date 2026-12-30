# V3 Qwen Runtime Verification

**Date:** 2026-12-30  
**Scope:** Single-model `Qwen/Qwen2.5-3B-Instruct` runtime, local-only model adapter, host environment, and live execution status.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Target model and pinned revision

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` |
| Pinned revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Original research runtime | `cuda:Tesla T4/torch.float16` |
| Adapter | `src/slm_toolgate/adapters/local_hf.py` |
| Current host runtime | Python `3.13.5`, `torch 2.9.1+cpu`, `cuda_available=False` |

This release is single-model Qwen scope; no Llama implementation, download, or
run was performed (Stage 5 is `DEFERRED`).

## 2. Adapter implementation verification

| Control | Implementation | Status |
|---|---|---|
| Local-only loading | `LocalHFAdapter` defaults to `local_files_only=True` and passes it to both `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`; network downloads are refused. | `COMPLETE` (code/tests) |
| Local directory validation | Requires at least one weight file with suffix `.safetensors`, `.bin`, `.pt`, or `.pth` larger than 1 MiB; missing/empty directories return `available=False`. | `COMPLETE` (code/tests) |
| HF cache validation | Cache availability uses `inspect_local_model` and requires at least one weight file `>= 100 MiB`; tokenizer/config-only caches are rejected as unavailable and `load()` raises. | `COMPLETE` (code/tests) |
| Greedy decoding | `do_sample=False` by default; optional seed, `max_new_tokens`, repetition penalty. | `COMPLETE` (code/tests; not run on real weights) |
| Real token statistics | Per-step log probability from `log_softmax`, predictive entropy, and top-1/top-2 log-probability margin computed from real logits at each decoding step. | `COMPLETE` (code/tests; not run on real weights) |
| Prompt token count | Tokenizer-encoded chat prompt `input_ids.shape[-1]`. | `COMPLETE` (code/tests) |
| Token-kind annotation | `_classify_token_kinds` marks decoded spans after `"name"` and `"arguments"` as `name`/`args`; explicitly approximate annotation metadata, not benchmark truth. | `COMPLETE` (code/tests) |
| Actual Qwen weight loading / generation | Not executed: zero local weight files exist; host is CPU-only. | `BLOCKED` |

## 3. Measured host and model-cache evidence

From `results/v3/stage4_qwen_schema_drift/status.json`:

- Checked model: `Qwen/Qwen2.5-3B-Instruct`, revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Candidate local cache paths checked: `2`.
- Local cache weight files meeting threshold: `0`; total weight bytes: `0`.
- Tokenizer/config files present: `True` (examples: `merges.txt`,
  `tokenizer.json`, `tokenizer_config.json`, `vocab.json`).
- `weights_available = false`.
- Runtime: `torch_available = true`, `torch_version = 2.9.1+cpu`,
  `cuda_available = false`, `transformers_available = true`,
  `accelerate_available = true`, `bitsandbytes_available = false`.
- Blockers:
  1. local model cache contains no model weight files (tokenizer/config only);
  2. CUDA GPU unavailable; host is CPU-only.

Memory/disk observations from the environment probes (not a substitute for
authorized weights/GPU): total RAM ~16.28 GB with ~5.23 GB available; free disk
~65.8 GB at audit time; no network/model download was attempted because local
downloads are disabled by profiles and adapter defaults.

## 4. Stage statuses

| Stage | Status | Predictions | Evidence |
|---|---|---:|---|
| Stage 4 live Qwen schema-drift re-inference | `BLOCKED` | `0` | `results/v3/stage4_qwen_schema_drift/status.json`; `reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md`; `experiment_executed=false`, `no_fabricated_outputs=true` |
| Stage 5 Llama cross-model live inference | `DEFERRED` | `0` | `results/v3/stage5_llama_cross_model/status.json`; `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`; exact phrase `DEFERRED — Single-model research scope selected for this release.` |

The existing `results/phase5/schema_drift/` artifacts remain the explicitly
synthetic feature-level Phase 5A diagnostic and were not reused, relabeled, or
substituted as live Qwen inference.

## 5. Verification tests and scope

- Adapter refusal and availability tests include:
  - missing/empty local directory returns unavailable and refuses load without
    network;
  - tokenizer/config-only HF cache returns `available=False` and raises on load;
  - `inspect_local_model` detects a `101 MiB` weight file and reports no weights
    for a config-only directory;
  - token-kind annotation returns aligned values in `{"name", "args", "other", None}`.
- Pipeline tests use synthetic/annotated traces to verify exact feature
  extraction and fail-closed gates; they are **not** live Qwen inference and are
  not presented as such.
- Full test/QA counts are recorded in `reports/FINAL_COMPLETION_AUDIT.md`.

## 6. Honest conclusion

- **Qwen adapter implementation:** `COMPLETE` for local-only loading, weight
  validation, decoding logic, token statistics, and refusal behavior (unit
  tested).
- **Actual Qwen runtime verification with real weights:** `BLOCKED`. No real
  Qwen token probabilities, generated responses, or schema-drift predictions
  were produced on this host; zero predictions were fabricated.
- **LIVE QWEN TOOL-GATE SYSTEM VERIFIED:** **NO (`BLOCKED`)** until authorized
  Qwen weights and a suitable runtime are supplied and a real traced generation
  is executed end to end.
