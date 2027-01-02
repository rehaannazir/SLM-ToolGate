"""Shared adapter contracts for local small-language-model generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class AdapterUnavailableError(RuntimeError):
    """Raised when required model weights or runtime are not available locally."""


@dataclass(frozen=True)
class GenerationRequest:
    messages: List[Dict[str, str]]
    tools: List[Dict[str, Any]] = field(default_factory=list)
    max_new_tokens: int = 512
    do_sample: bool = False
    seed: int = 42
    repetition_penalty: float = 1.0


@dataclass(frozen=True)
class TokenStepRecord:
    token_id: int
    token: str
    log_prob: float
    entropy: float
    margin: float
    kind: Optional[str] = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_token_len: int
    gen_token_len: int
    token_steps: Tuple[TokenStepRecord, ...]
    model_id: str
    model_revision: Optional[str]
    runtime: str
    finish_reason: str = "stop"
    hit_max_tokens: bool = False
    retry_count: int = 0
    ended_with_eos: bool = False
    tool_call_diagnostics: Dict[str, Any] = field(default_factory=dict)
    parsed_calls: Tuple[Dict[str, Any], ...] = ()
    generated_token_ids: Tuple[int, ...] = ()

    def metadata(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "runtime": self.runtime,
            "prompt_token_len": self.prompt_token_len,
            "gen_token_len": self.gen_token_len,
            "finish_reason": self.finish_reason,
            "hit_max_tokens": self.hit_max_tokens,
            "retry_count": self.retry_count,
            "ended_with_eos": self.ended_with_eos,
            "tool_call_diagnostics": dict(self.tool_call_diagnostics),
            "n_parsed_calls": len(self.parsed_calls),
        }


class ModelAdapter:
    """Protocol-like base class for local generation backends."""

    model_id: str = "unknown"
    model_revision: Optional[str] = None

    def availability(self) -> Dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    def generate(self, request: GenerationRequest) -> GenerationResult:  # pragma: no cover
        raise NotImplementedError
