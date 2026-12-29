"""Offline RiskGate wrapper around the frozen LightGBM C + Platt system.

The gate:
- loads the frozen LightGBM Configuration C pipeline and frozen Platt calibrator;
- requires the exact 18 Configuration C feature names;
- rejects missing/unexpected features and NaN/infinity/invalid/out-of-bounds
  values, except approved structural missing values that the frozen pipeline's
  fitted median imputer is authorized to handle;
- applies the frozen preprocessing, raw model probability, Platt calibration,
  and the frozen Phase 3 group-CRC threshold;
- returns an explicit EXECUTE or ABSTAIN result with structured fields.

It makes no external API calls and executes no arbitrary tool calls.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from phase3_probability_calibration import apply_calibrator

from .gate_config import FEATURE_BOUNDS, load_gate_config
from .schemas import (
    DECISION_ABSTAIN,
    DECISION_EXECUTE,
    GateConfig,
    GateResult,
)


def apply_frozen_decision(probability: float, lambda_value: float) -> bool:
    """Apply the frozen rule verbatim: execute iff calibrated p_fail <= lambda."""
    p = float(probability)
    lam = float(lambda_value)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError("probability must be finite in [0, 1]")
    if not math.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError("lambda_value must be finite in [0, 1]")
    return bool(p <= lam)


def _is_missing_scalar(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    return False


def _validate_scalar(
    feature: str,
    value: Any,
    *,
    approved_missing: Tuple[str, ...],
    integral_features: Tuple[str, ...],
) -> Tuple[float, bool]:
    """Validate one feature value; return (float value, was_approved_missing)."""
    if _is_missing_scalar(value):
        if feature not in approved_missing:
            raise ValueError(
                f"Missing/NaN value rejected for feature {feature!r}; only "
                f"approved structural missing features are accepted: "
                f"{list(approved_missing)}"
            )
        return float("nan"), True

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid boolean value for numeric feature {feature!r}")
    if isinstance(value, (str, bytes)):
        raise ValueError(
            f"Invalid non-numeric value for feature {feature!r}: {value!r}"
        )
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"Invalid non-numeric value for feature {feature!r}: {type(value).__name__}"
        )

    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite value rejected for feature {feature!r}")

    if feature in integral_features and not numeric.is_integer():
        raise ValueError(
            f"Feature {feature!r} must be an integral count, got {numeric!r}"
        )

    bounds = FEATURE_BOUNDS[feature]
    lower = bounds.get("min")
    upper = bounds.get("max")
    if lower is not None and numeric < float(lower):
        raise ValueError(
            f"Feature {feature!r} value {numeric!r} is below minimum {lower!r}"
        )
    if upper is not None and numeric > float(upper):
        raise ValueError(
            f"Feature {feature!r} value {numeric!r} is above maximum {upper!r}"
        )
    return numeric, False


def validate_feature_vector(
    feature_vector: Any,
    config: GateConfig,
) -> Tuple[pd.DataFrame, Tuple[str, ...]]:
    """Return a one-row DataFrame in exact model feature order plus imputed names."""
    if isinstance(feature_vector, pd.Series):
        if not feature_vector.index.is_unique:
            raise ValueError("feature_vector has duplicate feature names")
        mapping = feature_vector.to_dict()
    elif isinstance(feature_vector, Mapping):
        mapping = dict(feature_vector)
    else:
        raise TypeError(
            "feature_vector must be a mapping or pandas Series of the exact 18 "
            "Configuration C feature names"
        )

    expected = tuple(config.feature_names)
    provided = set(mapping.keys())
    expected_set = set(expected)
    missing = sorted(expected_set - provided)
    unexpected = sorted(provided - expected_set, key=lambda key: str(key))
    if missing or unexpected:
        raise ValueError(
            "Feature schema mismatch: "
            f"missing={missing}; unexpected={[repr(x) for x in unexpected]}"
        )

    values: Dict[str, float] = {}
    missing_imputed = []
    for feature in expected:
        value, was_missing = _validate_scalar(
            feature,
            mapping[feature],
            approved_missing=config.approved_missing_features,
            integral_features=config.integral_features,
        )
        values[feature] = value
        if was_missing:
            missing_imputed.append(feature)

    frame = pd.DataFrame([values], columns=list(expected))
    return frame, tuple(missing_imputed)


class RiskGate:
    """Deterministic offline wrapper around the frozen LightGBM + Platt model."""

    def __init__(
        self,
        config: GateConfig,
        model: Any,
        calibrator: Any,
    ) -> None:
        self.config = config
        self.model = model
        self.calibrator = calibrator
        model_features = list(getattr(model, "feature_names_in_", []))
        if model_features != list(config.feature_names):
            raise ValueError(
                "Frozen model feature names do not match exact Configuration C "
                f"schema: {model_features!r}"
            )
        preprocess = getattr(model, "named_steps", {}).get("preprocess")
        if preprocess is not None and hasattr(preprocess, "transformers_"):
            for _, _, columns in preprocess.transformers_:
                if list(columns) != list(config.feature_names):
                    raise ValueError(
                        "Frozen preprocessing columns do not match exact "
                        "Configuration C schema"
                    )
        if not hasattr(model, "predict_proba"):
            raise TypeError("Frozen model does not expose predict_proba")
        if not hasattr(calibrator, "predict"):
            raise TypeError("Frozen calibrator does not expose predict")

    @classmethod
    def from_artifacts(cls) -> "RiskGate":
        """Load and verify the frozen model and calibrator artifacts."""
        config = load_gate_config()
        model = joblib.load(config.model_path)
        calibrator = joblib.load(config.calibrator_path)
        return cls(config=config, model=model, calibrator=calibrator)

    def evaluate(self, feature_vector: Any) -> GateResult:
        """Evaluate one feature vector and return EXECUTE or ABSTAIN."""
        frame, missing_imputed = validate_feature_vector(
            feature_vector, self.config
        )
        raw_array = np.asarray(self.model.predict_proba(frame)[:, 1], dtype=float)
        if raw_array.shape != (1,):
            raise ValueError("Frozen model returned unexpected probability shape")
        raw_probability = float(raw_array[0])
        if not math.isfinite(raw_probability) or not (0.0 <= raw_probability <= 1.0):
            raise ValueError("Frozen model produced non-finite/out-of-range probability")
        calibrated_array = np.asarray(
            apply_calibrator(self.calibrator, [raw_probability]), dtype=float
        )
        if calibrated_array.shape != (1,):
            raise ValueError("Frozen calibrator returned unexpected shape")
        calibrated_probability = float(calibrated_array[0])
        if (
            not math.isfinite(calibrated_probability)
            or not (0.0 <= calibrated_probability <= 1.0)
        ):
            raise ValueError(
                "Frozen calibrator produced non-finite/out-of-range probability"
            )

        lam = float(self.config.lambda_value)
        execute = apply_frozen_decision(calibrated_probability, lam)
        decision = DECISION_EXECUTE if execute else DECISION_ABSTAIN
        if execute:
            reason = (
                f"calibrated p_fail={calibrated_probability:.17g} <= "
                f"frozen lambda={lam:.17g} (alpha={self.config.alpha:g}, "
                f"policy={self.config.policy}); execute"
            )
        else:
            reason = (
                f"calibrated p_fail={calibrated_probability:.17g} > "
                f"frozen lambda={lam:.17g} (alpha={self.config.alpha:g}, "
                f"policy={self.config.policy}); abstain/escalate"
            )
        return GateResult(
            decision=decision,
            raw_probability=raw_probability,
            calibrated_probability=calibrated_probability,
            alpha=self.config.alpha,
            lambda_value=lam,
            policy=self.config.policy,
            loss_unit=self.config.loss_unit,
            rule=self.config.rule,
            reason=reason,
            missing_imputed_features=missing_imputed,
        )


__all__ = [
    "RiskGate",
    "apply_frozen_decision",
    "validate_feature_vector",
]
