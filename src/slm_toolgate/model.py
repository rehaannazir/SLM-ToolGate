"""Backwards-compatible inference service shim.

Canonical implementation: :mod:`slm_toolgate.services.inference_service`.
Re-exports only; no prediction or policy logic is duplicated here.
"""
from .domain.schemas import InferenceOutcome, PROBABILITY_COMPARISON_TOLERANCE
from .services.inference_service import (
    clear_cached_gate,
    get_risk_gate,
    model_information,
    run_fresh_inference,
    verify_all_locked_test_predictions,
)

__all__ = [
    "InferenceOutcome",
    "PROBABILITY_COMPARISON_TOLERANCE",
    "clear_cached_gate",
    "get_risk_gate",
    "model_information",
    "run_fresh_inference",
    "verify_all_locked_test_predictions",
]
