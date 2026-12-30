"""Offline Hugging Face Transformers adapter with exact token statistics.

This adapter loads model weights strictly from a local directory or an existing
Hugging Face cache (``local_files_only=True``). It refuses to download weights
silently. It generates greedily by default and computes per-token log
probabilities, entropy, and top-1/top-2 margin from the model logits at each
decoding step. Token-kind labels (``name``/``args``) are derived from decoded
character spans and are approximate annotation metadata, not benchmark ground
truth.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import (
    AdapterUnavailableError,
    GenerationRequest,
    GenerationResult,
    ModelAdapter,
    TokenStepRecord,
)


def _classify_token_kinds(tokens: List[str], text: str) -> List[Optional[str]]:
    """Best-effort span annotation for generated JSON tool calls."""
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
    ) -> None:
        self.model_id = model_id
        self.model_revision = revision
        self.local_model_path = (
            str(Path(local_model_path).expanduser()) if local_model_path else None
        )
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def _source(self) -> str:
        return self.local_model_path or self.model_id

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
        return {
            "available": True,
            "reason": "local weights and transformers runtime detected",
            "source": source.as_posix(),
            "local_files_only": self.local_files_only,
            "device": self.device,
            "dtype": self.dtype,
        }

    def load(self) -> None:
        if self._loaded:
            return
        status = self.availability()
        if not status["available"]:
            raise AdapterUnavailableError(status["reason"])
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.dtype, torch.float32)
        source = self._source()
        kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.model_revision and not self.local_model_path:
            kwargs["revision"] = self.model_revision
        self._tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self._model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch_dtype, **kwargs
        )
        self._model.to(self.device)
        self._model.eval()
        self._loaded = True

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not self._loaded:
            self.load()
        import torch

        assert self._model is not None and self._tokenizer is not None
        tokenizer = self._tokenizer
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
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        prompt_token_len = int(input_ids.shape[-1])

        if request.seed is not None:
            torch.manual_seed(int(request.seed))

        generated_ids: List[int] = []
        steps: List[TokenStepRecord] = []
        max_new = max(1, int(request.max_new_tokens))
        eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        finish_reason = "length"
        current = input_ids
        current_mask = attention_mask
        with torch.no_grad():
            for _ in range(max_new):
                outputs = self._model(input_ids=current, attention_mask=current_mask)
                logits = outputs.logits[0, -1, :].to(torch.float32)
                if request.repetition_penalty and request.repetition_penalty != 1.0:
                    for token_id in set(generated_ids + current[0].tolist()):
                        if logits[token_id] > 0:
                            logits[token_id] /= float(request.repetition_penalty)
                        else:
                            logits[token_id] *= float(request.repetition_penalty)
                if request.do_sample:
                    probabilities = torch.softmax(logits, dim=-1)
                    next_id = int(torch.multinomial(probabilities, num_samples=1).item())
                else:
                    next_id = int(torch.argmax(logits).item())
                log_probs = torch.log_softmax(logits, dim=-1)
                log_prob = float(log_probs[next_id].item())
                probabilities = torch.softmax(logits, dim=-1)
                entropy = float(
                    -(probabilities * torch.log(probabilities.clamp_min(1e-30))).sum().item()
                )
                top2 = torch.topk(log_probs, k=min(2, log_probs.shape[-1])).values
                margin = (
                    float((top2[0] - top2[1]).item())
                    if top2.numel() >= 2
                    else float("inf")
                )
                token_piece = tokenizer.decode([next_id], skip_special_tokens=False)
                generated_ids.append(next_id)
                steps.append(
                    TokenStepRecord(
                        token_id=next_id,
                        token=token_piece,
                        log_prob=log_prob,
                        entropy=entropy,
                        margin=margin if math.isfinite(margin) else 0.0,
                    )
                )
                current = torch.cat(
                    [current, torch.tensor([[next_id]], device=self.device)], dim=-1
                )
                if current_mask is not None:
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones((1, 1), dtype=current_mask.dtype, device=self.device),
                        ],
                        dim=-1,
                    )
                if next_id in eos_ids:
                    finish_reason = "stop"
                    break

        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        kinds = _classify_token_kinds([step.token for step in steps], text)
        annotated = tuple(
            TokenStepRecord(
                token_id=step.token_id,
                token=step.token,
                log_prob=step.log_prob,
                entropy=step.entropy,
                margin=step.margin,
                kind=kind,
            )
            for step, kind in zip(steps, kinds)
        )
        runtime = f"{self.device}/torch.{self.dtype}"
        return GenerationResult(
            text=text,
            prompt_token_len=prompt_token_len,
            gen_token_len=len(annotated),
            token_steps=annotated,
            model_id=self.model_id,
            model_revision=self.model_revision,
            runtime=runtime,
            finish_reason=finish_reason,
            hit_max_tokens=finish_reason == "length",
        )
