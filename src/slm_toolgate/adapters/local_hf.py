"""Offline Hugging Face Transformers adapter with exact V5.2 token statistics.

This adapter loads model weights strictly from a local directory or an existing
Hugging Face cache (``local_files_only=True`` by default). It refuses to
download weights silently. Generation mirrors the recovered V5.2 notebook:

* prompt tokenization via ``tokenizer(prompt, return_tensors="pt")`` (default
  special tokens) with prompt length from ``encoded["input_ids"].shape[1]``;
* ``model.generate(..., return_dict_in_generate=True, output_logits=True)`` with
  greedy decoding, seed 42, ``repetition_penalty=1.0``, and paired EOS IDs from
  the tokenizer and ``model.generation_config``;
* one retry at a longer token budget when output hits the limit without EOS;
* terminal EOS removal from token IDs, logits, statistics, lengths, and text;
* per-token log-probability, full-vocabulary entropy, and top-1/top-2
  *probability* margin computed from the returned step logits;
* token-kind spans (``name``/``args``/``other``) derived from decoded character
  offsets using the V5.2 ``token_char_ends``/``call_spans``/``span_token_indices``
  helpers.

The CPU single-step loop that previously lived here is intentionally replaced:
it computed a log-probability difference instead of the V5.2 probability margin,
did not exclude terminal EOS, and used prefix-matching token kinds.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import (
    AdapterUnavailableError,
    GenerationRequest,
    GenerationResult,
    ModelAdapter,
    TokenStepRecord,
)
from .parsing import (
    call_spans,
    parse_tool_calls,
    span_token_indices,
    token_char_ends,
)


def _classify_token_kinds(tokens: List[str], text: str) -> List[Optional[str]]:
    """Legacy best-effort span annotation retained for compatibility tests.

    The live adapter now uses the exact V5.2 token-span helpers from
    :mod:`slm_toolgate.adapters.parsing` instead of this heuristic.
    """
    kinds: List[Optional[str]] = []
    cursor = 0
    name_spans: List[Tuple[int, int]] = []
    args_spans: List[Tuple[int, int]] = []
    lowered = text.lower()
    index = 0
    while True:
        found = lowered.find('"name"', index)
        if found < 0:
            break
        start = found
        end = lowered.find(",", found + 6)
        if end < 0:
            end = len(text)
        name_spans.append((start, end))
        index = end
    index = 0
    while True:
        found = lowered.find('"arguments"', index)
        if found < 0:
            break
        start = found
        end = len(text)
        args_spans.append((start, end))
        index = found + 11
    for token in tokens:
        position = text.find(token, cursor) if token else -1
        if position < 0:
            position = text.find(token) if token else cursor
        if position >= 0:
            end = position + len(token)
            cursor = max(cursor, end)
        else:
            end = cursor
        kind: Optional[str] = None
        if any(a <= position < b for a, b in name_spans):
            kind = "name"
        elif any(a <= position < b for a, b in args_spans):
            kind = "args"
        elif position >= 0:
            kind = "other"
        kinds.append(kind)
    return kinds


def _normalise_token_ids(value: Any) -> set:
    """Normalize an EOS token-id source (int, list, tuple, set) to a set."""
    ids: set = set()
    if value is None:
        return ids
    if isinstance(value, (list, tuple, set)):
        for item in value:
            if item is not None:
                ids.add(int(item))
    else:
        ids.add(int(value))
    return ids


def _eos_token_ids(tokenizer: Any, model: Any) -> set:
    """All token IDs that can legitimately terminate Qwen generation."""
    ids = set()
    sources = [
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ]
    for source in sources:
        ids |= _normalise_token_ids(source)
    return ids


def _per_token_stats(step_logits, token_ids, chunk: int = 8):
    """Chosen-token log-prob, full-vocab entropy, and top-1/top-2 probability margin."""
    import torch

    lp_all, ent_all, margin_all = [], [], []
    for start in range(0, step_logits.shape[0], chunk):
        logits = step_logits[start : start + chunk].float()
        ids = token_ids[start : start + chunk]
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        lp_all.append(logp.gather(1, ids.unsqueeze(1)).squeeze(1))
        ent_all.append(-(probs * logp).sum(dim=-1))
        if probs.shape[-1] >= 2:
            top2 = torch.topk(probs, k=2, dim=-1).values
            margin_all.append(top2[:, 0] - top2[:, 1])
        else:
            margin_all.append(torch.zeros(probs.shape[0], dtype=probs.dtype))
    cat = lambda values: torch.cat(values).detach().cpu().numpy().astype(np.float64)
    return cat(lp_all), cat(ent_all), cat(margin_all)


class LocalHFAdapter(ModelAdapter):
    """Transformers-backed local inference adapter."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: Optional[str] = None,
        local_model_path: Optional[str | Path] = None,
        device: str = "cpu",
        dtype: str = "float32",
        local_files_only: bool = True,
        device_map: Optional[str] = None,
        low_cpu_mem_usage: bool = False,
        trust_remote_code: bool = False,
        require_cuda: bool = False,
        max_new_tokens_retry: int = 1024,
        retry_truncated: bool = True,
        use_fast: bool = True,
    ) -> None:
        self.model_id = model_id
        self.model_revision = revision
        self.local_model_path = (
            str(Path(local_model_path).expanduser()) if local_model_path else None
        )
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self.device_map = device_map
        self.low_cpu_mem_usage = bool(low_cpu_mem_usage)
        self.trust_remote_code = bool(trust_remote_code)
        self.require_cuda = bool(require_cuda)
        self.max_new_tokens_retry = int(max_new_tokens_retry)
        self.retry_truncated = bool(retry_truncated)
        self.use_fast = bool(use_fast)
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def _source(self) -> str:
        return self.local_model_path or self.model_id

    def _requires_cuda(self) -> bool:
        return self.require_cuda or str(self.device).lower().startswith("cuda")

    def availability(self) -> Dict[str, Any]:
        source = Path(self._source())
        local_dir = source.exists() and source.is_dir()
        if self.local_model_path and not local_dir:
            return {
                "available": False,
                "reason": (
                    f"local model directory {self.local_model_path} does not exist "
                    "or is not a directory; network downloads are disabled"
                ),
                "source": self.local_model_path,
            }
        if local_dir:
            weights = [
                path
                for path in source.rglob("*")
                if path.is_file()
                and path.suffix in {".safetensors", ".bin", ".pt", ".pth"}
                and path.stat().st_size > 1024 * 1024
            ]
            if not weights:
                return {
                    "available": False,
                    "reason": f"local model directory {source} contains no weight files >= 1 MiB",
                    "source": str(source),
                }
        else:
            try:
                from ..research.feasibility import inspect_local_model

                info = inspect_local_model(
                    self.model_id, revision=self.model_revision
                )
                if not info["weights_available"]:
                    return {
                        "available": False,
                        "reason": (
                            f"model {self.model_id} has no local weight files >= 100 MiB "
                            "in the Hugging Face cache; tokenizer/config alone are "
                            "insufficient and network downloads are disabled"
                        ),
                        "source": source.as_posix(),
                        "weight_file_count": info["weight_file_count"],
                    }
            except Exception as exc:  # pragma: no cover - hub version dependent
                return {
                    "available": False,
                    "reason": f"cache inspection failed: {type(exc).__name__}: {exc}",
                    "source": source.as_posix(),
                }
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as exc:
            return {
                "available": False,
                "reason": f"runtime unavailable: {type(exc).__name__}: {exc}",
                "source": source.as_posix(),
            }
        if self._requires_cuda():
            try:
                import torch

                if not torch.cuda.is_available():
                    return {
                        "available": False,
                        "reason": (
                            "CUDA GPU is unavailable; the pinned live runtime requires "
                            "FP16 on CUDA and refuses to fall back to CPU or another model"
                        ),
                        "source": source.as_posix(),
                        "device": self.device,
                        "dtype": self.dtype,
                        "cuda_available": False,
                    }
            except Exception as exc:  # pragma: no cover - environment dependent
                return {
                    "available": False,
                    "reason": f"CUDA check failed: {type(exc).__name__}: {exc}",
                    "source": source.as_posix(),
                }
        return {
            "available": True,
            "reason": "local weights and transformers runtime detected",
            "source": source.as_posix(),
            "local_files_only": self.local_files_only,
            "device": self.device,
            "dtype": self.dtype,
            "device_map": self.device_map,
            "require_cuda": self.require_cuda,
        }

    def load(self) -> None:
        if self._loaded:
            return
        status = self.availability()
        if not status["available"]:
            raise AdapterUnavailableError(status["reason"])
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.dtype, torch.float32)
        source = self._source()
        tokenizer_kwargs: Dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "use_fast": self.use_fast,
            "trust_remote_code": self.trust_remote_code,
        }
        load_kwargs: Dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.model_revision and not self.local_model_path:
            tokenizer_kwargs["revision"] = self.model_revision
            load_kwargs["revision"] = self.model_revision
        self._tokenizer = AutoTokenizer.from_pretrained(source, **tokenizer_kwargs)
        if getattr(self._tokenizer, "pad_token_id", None) is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        if self.low_cpu_mem_usage:
            load_kwargs["low_cpu_mem_usage"] = True
        if self.device_map:
            load_kwargs["device_map"] = self.device_map
        try:
            tf_major_minor = tuple(
                int(part) for part in transformers.__version__.split(".")[:2]
            )
        except Exception:
            tf_major_minor = (4, 51)
        if tf_major_minor >= (4, 56):
            load_kwargs["dtype"] = torch_dtype
        else:
            load_kwargs["torch_dtype"] = torch_dtype
        self._model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
        if not self.device_map:
            self._model.to(self.device)
        self._model.eval()
        self._loaded = True

    def _move_encoded(self, encoded: Any, target_device: Any) -> Any:
        if hasattr(encoded, "to"):
            return encoded.to(target_device)
        moved: Dict[str, Any] = {}
        for key, value in dict(encoded).items():
            moved[key] = value.to(target_device) if hasattr(value, "to") else value
        return moved

    @staticmethod
    def _stack_step_logits(logits: Any, n_tokens: int, torch_module: Any):
        if isinstance(logits, (tuple, list)):
            steps = []
            for step in list(logits)[:n_tokens]:
                tensor = step
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(0)
                elif tensor.dim() == 2:
                    tensor = tensor[0:1]
                steps.append(tensor)
            if len(steps) != n_tokens:
                raise RuntimeError(
                    f"generate() returned {len(steps)} logit steps for {n_tokens} tokens"
                )
            return torch_module.cat(steps, dim=0)
        if isinstance(logits, torch_module.Tensor):
            tensor = logits
            if tensor.dim() == 3:
                return tensor[0, :n_tokens, :]
            if tensor.dim() == 2:
                return tensor[:n_tokens, :]
        raise RuntimeError(
            "generate() returned no usable token logits; exact token features cannot be computed"
        )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not self._loaded:
            self.load()
        import torch

        assert self._model is not None and self._tokenizer is not None
        tokenizer = self._tokenizer
        model = self._model
        messages = [dict(message) for message in request.messages]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=request.tools or None,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        target_device = getattr(model, "device", None) or self.device
        encoded = tokenizer(prompt_text, return_tensors="pt")
        encoded = self._move_encoded(encoded, target_device)
        input_ids = encoded["input_ids"]
        prompt_token_len = int(input_ids.shape[-1])

        if request.seed is not None:
            torch.manual_seed(int(request.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(request.seed))

        eos_ids = _eos_token_ids(tokenizer, model)
        pad_token_id = (
            tokenizer.pad_token_id
            if getattr(tokenizer, "pad_token_id", None) is not None
            else getattr(tokenizer, "eos_token_id", None)
        )

        def _generate_once(max_new: int):
            with torch.no_grad():
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new,
                    do_sample=bool(request.do_sample),
                    repetition_penalty=float(request.repetition_penalty),
                    pad_token_id=pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                    output_logits=True,
                )
            generated = [int(x) for x in output.sequences[0, prompt_token_len:].tolist()]
            ended = bool(generated and generated[-1] in eos_ids)
            hit_limit = len(generated) >= max_new and not ended
            return output, generated, ended, hit_limit

        max_new = max(1, int(request.max_new_tokens))
        output, generated_ids, ended_with_eos, hit_limit = _generate_once(max_new)
        retry_count = 0
        retry_budget = max(max_new, int(self.max_new_tokens_retry))
        if (
            hit_limit
            and self.retry_truncated
            and retry_budget > max_new
        ):
            del output
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            output, generated_ids, ended_with_eos, hit_limit = _generate_once(
                retry_budget
            )
            retry_count = 1

        # Remove terminal EOS from both token IDs and corresponding logits.
        if ended_with_eos and generated_ids:
            generated_ids = generated_ids[:-1]
        n_tokens = len(generated_ids)
        response = tokenizer.decode(
            generated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        calls, blocks, parse_diag = parse_tool_calls(response)
        diagnostics: Dict[str, Any] = {
            **parse_diag,
            "hit_max_tokens": int(hit_limit),
            "retry_count": int(retry_count),
            "ended_with_eos": int(ended_with_eos),
        }

        steps: List[TokenStepRecord] = []
        if n_tokens > 0:
            # Transformers exposes both raw logits (output_logits=True, used by
            # V5.2's original feature formulas) and processed scores
            # (output_scores=True). Prefer raw logits, falling back to scores
            # only when the runtime exposes no logits.
            logits_source = getattr(output, "logits", None)
            logits_kind = "logits"
            if logits_source is None:
                logits_source = getattr(output, "scores", None)
                logits_kind = "scores"
            if logits_source is None:
                raise RuntimeError(
                    "generate() returned neither logits nor scores; exact token "
                    "features cannot be computed"
                )
            step_logits = self._stack_step_logits(logits_source, n_tokens, torch)
            token_tensor = torch.tensor(
                generated_ids, device=step_logits.device, dtype=torch.long
            )
            with torch.no_grad():
                log_probs, entropies, margins = _per_token_stats(
                    step_logits, token_tensor
                )
            del step_logits
            char_ends = token_char_ends(tokenizer, generated_ids)
            name_spans, arg_spans = call_spans(response, blocks)
            name_indices = set(span_token_indices(char_ends, name_spans))
            args_indices = set(span_token_indices(char_ends, arg_spans))
            diagnostics["token_stat_source"] = logits_kind
            for index, token_id in enumerate(generated_ids):
                if index in name_indices:
                    kind: Optional[str] = "name"
                elif index in args_indices:
                    kind = "args"
                else:
                    kind = "other"
                piece = tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                margin = float(margins[index])
                steps.append(
                    TokenStepRecord(
                        token_id=int(token_id),
                        token=piece,
                        log_prob=float(log_probs[index]),
                        entropy=float(entropies[index]),
                        margin=margin if math.isfinite(margin) else 0.0,
                        kind=kind,
                    )
                )

        finish_reason = (
            "stop" if ended_with_eos else ("length" if hit_limit else "stop")
        )
        runtime = f"{self.device}/torch.{self.dtype}"
        return GenerationResult(
            text=response,
            prompt_token_len=prompt_token_len,
            gen_token_len=n_tokens,
            token_steps=tuple(steps),
            model_id=self.model_id,
            model_revision=self.model_revision,
            runtime=runtime,
            finish_reason=finish_reason,
            hit_max_tokens=bool(hit_limit),
            retry_count=retry_count,
            ended_with_eos=bool(ended_with_eos),
            tool_call_diagnostics=diagnostics,
            parsed_calls=tuple(calls),
            generated_token_ids=tuple(generated_ids),
        )
