"""Offline RiskGate wrapper for the frozen LightGBM C + Platt decision system."""
from .gate_config import (
    APPROVED_MISSING_FEATURES,
    FEATURE_NAMES,
    POLICY_DESCRIPTION,
    POLICY_ID,
    POLICY_RULE,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    load_gate_config,
)
from .risk_gate import RiskGate, apply_frozen_decision, validate_feature_vector
from .schemas import (
    DECISION_ABSTAIN,
    DECISION_EXECUTE,
    GATE_VERSION,
    GateConfig,
    GateResult,
)

__all__ = [
    "APPROVED_MISSING_FEATURES",
    "DECISION_ABSTAIN",
    "DECISION_EXECUTE",
    "FEATURE_NAMES",
    "GATE_VERSION",
    "GateConfig",
    "GateResult",
    "POLICY_DESCRIPTION",
    "POLICY_ID",
    "POLICY_RULE",
    "PRIMARY_ALPHA",
    "PRIMARY_LAMBDA",
    "RiskGate",
    "apply_frozen_decision",
    "load_gate_config",
    "validate_feature_vector",
]
