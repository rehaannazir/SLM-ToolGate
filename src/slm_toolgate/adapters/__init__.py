"""Model adapters for live SLM inference (V3).

Adapters never fabricate model outputs. If weights/runtime are unavailable a
typed ``AdapterUnavailableError`` is raised and callers must report a blocker.
"""
from .base import (
    AdapterUnavailableError,
    GenerationRequest,
    GenerationResult,
    ModelAdapter,
    TokenStepRecord,
)
from .local_hf import LocalHFAdapter

__all__ = [
    "AdapterUnavailableError",
    "GenerationRequest",
    "GenerationResult",
    "LocalHFAdapter",
    "ModelAdapter",
    "TokenStepRecord",
]
