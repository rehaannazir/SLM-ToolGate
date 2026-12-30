"""Typed result objects returned by ToolGuard services.

These schemas contain no model logic; all prediction and policy behavior is
delegated to the frozen ``gate.risk_gate.RiskGate``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

# Frozen Phase 4 prediction CSVs store probabilities rounded to six decimals.
PROBABILITY_COMPARISON_TOLERANCE = 1e-6


@dataclass(frozen=True)
class InferenceOutcome:
    """Result of one fresh RiskGate inference, without ground-truth labels."""

    record_id: str
    decision: str
    raw_probability: float
    calibrated_probability: float
    alpha: float
    lambda_value: float
    policy: str
    loss_unit: str
    rule: str
    reason: str
    decision_margin_from_lambda: float
    missing_imputed_features: tuple[str, ...]
    inference_duration_ms: float
    integrity_checked: bool
    integrity_ok: bool
    integrity_detail: Optional[Dict[str, Any]]
    frozen_raw_probability: float
    frozen_calibrated_probability: float
    frozen_decision: str
    raw_abs_diff: float
    calibrated_abs_diff: float
    probabilities_match: bool
    decision_matches: bool
    probability_tolerance: float = PROBABILITY_COMPARISON_TOLERANCE

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IntegrityCheck:
    """Result of one integrity check."""

    name: str
    label: str
    status: str
    detail: str
    duration_ms: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)
