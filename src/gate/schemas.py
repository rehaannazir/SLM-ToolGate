"""Structured schemas for the offline RiskGate wrapper.

The gate is a thin, deterministic, offline decision layer around the frozen
Phase 2 LightGBM Configuration C model and the frozen Phase 3 Platt
calibrator.  It does not train, refit, call external services, or execute
arbitrary tool calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

GATE_VERSION = "risk_gate_v1"
DECISION_EXECUTE = "EXECUTE"
DECISION_ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class GateConfig:
    """Frozen configuration used by :class:`gate.risk_gate.RiskGate`."""

    alpha: float
    lambda_value: float
    policy: str
    loss_unit: str
    rule: str
    feature_names: Tuple[str, ...]
    approved_missing_features: Tuple[str, ...]
    integral_features: Tuple[str, ...]
    model_path: Path
    calibrator_path: Path
    model_sha256: str
    calibrator_sha256: str
    gate_version: str = GATE_VERSION

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


@dataclass(frozen=True)
class GateResult:
    """Structured output of one RiskGate evaluation."""

    decision: str
    raw_probability: float
    calibrated_probability: float
    alpha: float
    lambda_value: float
    policy: str
    loss_unit: str
    rule: str
    reason: str
    missing_imputed_features: Tuple[str, ...] = ()

    @property
    def p_fail(self) -> float:
        """Calibrated failure probability used for the frozen threshold."""
        return self.calibrated_probability

    @property
    def executed(self) -> bool:
        return self.decision == DECISION_EXECUTE

    @property
    def abstained(self) -> bool:
        return self.decision == DECISION_ABSTAIN

    def as_dict(self) -> Dict[str, Any]:
        """JSON-serialisable representation with explicit alpha/lambda keys."""
        return {
            "decision": self.decision,
            "executed": self.executed,
            "raw_probability": self.raw_probability,
            "calibrated_probability": self.calibrated_probability,
            "p_fail": self.p_fail,
            "alpha": self.alpha,
            "lambda": self.lambda_value,
            "lambda_value": self.lambda_value,
            "policy": self.policy,
            "loss_unit": self.loss_unit,
            "rule": self.rule,
            "reason": self.reason,
            "missing_imputed_features": list(self.missing_imputed_features),
        }
