"""Fresh inference service for ToolGuard.

All prediction, calibration, and policy logic is delegated to the existing
`gate.risk_gate.RiskGate`. This module only extracts the exact frozen feature
vector, times and verifies the call, and compares the result with the frozen
Phase 4 prediction.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import load_model_config
from .data import (
    get_feature_vector,
    is_locked_test_id,
    load_test_predictions,
    locked_test_ids,
)
from .integrity import verify_frozen_integrity
from .paths import resolve_path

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


@lru_cache(maxsize=1)
def get_risk_gate():
    """Load and verify the frozen RiskGate once per process."""
    from gate.risk_gate import RiskGate

    return RiskGate.from_artifacts()


def clear_cached_gate() -> None:
    """Clear the cached gate (used by tests and explicit reload checks)."""
    get_risk_gate.cache_clear()


def _frozen_prediction_row(record_id: str) -> pd.Series:
    predictions = load_test_predictions()
    matches = predictions.loc[predictions["id"].astype(str).eq(str(record_id))]
    if matches.empty:
        raise KeyError(f"Record {record_id!r} has no frozen Phase 4 prediction")
    return matches.iloc[0]


def run_fresh_inference(
    record_id: str,
    *,
    verify_integrity: bool = True,
    integrity_result: Optional[Dict[str, Any]] = None,
) -> InferenceOutcome:
    """Run fresh model + Platt + CRC inference for one locked-test record."""
    if not is_locked_test_id(record_id):
        raise ValueError(f"Record {record_id!r} is not in the locked test split")

    integrity_ok = False
    integrity_detail: Optional[Dict[str, Any]] = None
    if verify_integrity:
        integrity = verify_frozen_integrity()
        integrity_ok = bool(integrity["ok"])
        integrity_detail = integrity["result"]
    elif integrity_result is not None:
        integrity_ok = bool(integrity_result.get("ok", False))
        integrity_detail = integrity_result.get("result", integrity_result)

    gate = get_risk_gate()
    feature_vector = get_feature_vector(record_id)

    from gate.gate_config import verify_gate_frozen_inputs

    if verify_integrity:
        # In addition to full preservation, explicitly re-verify the exact
        # model/calibrator/CRC inputs used by the gate at click time.
        gate_inputs = verify_gate_frozen_inputs()
        integrity_ok = integrity_ok and bool(gate_inputs)
        if integrity_detail is not None:
            integrity_detail = {**integrity_detail, "gate_inputs": gate_inputs}

    start = time.perf_counter()
    result = gate.evaluate(feature_vector)
    duration_ms = (time.perf_counter() - start) * 1000.0

    frozen = _frozen_prediction_row(record_id)
    frozen_raw = float(frozen["raw_probability"])
    frozen_calibrated = float(frozen["calibrated_probability"])
    frozen_decision = (
        "EXECUTE" if int(frozen["primary_group_crc_execute"]) == 1 else "ABSTAIN"
    )
    raw_diff = abs(float(result.raw_probability) - frozen_raw)
    calibrated_diff = abs(float(result.calibrated_probability) - frozen_calibrated)
    probabilities_match = (
        raw_diff <= PROBABILITY_COMPARISON_TOLERANCE
        and calibrated_diff <= PROBABILITY_COMPARISON_TOLERANCE
    )

    return InferenceOutcome(
        record_id=str(record_id),
        decision=result.decision,
        raw_probability=float(result.raw_probability),
        calibrated_probability=float(result.calibrated_probability),
        alpha=float(result.alpha),
        lambda_value=float(result.lambda_value),
        policy=result.policy,
        loss_unit=result.loss_unit,
        rule=result.rule,
        reason=result.reason,
        decision_margin_from_lambda=float(result.lambda_value)
        - float(result.calibrated_probability),
        missing_imputed_features=tuple(result.missing_imputed_features),
        inference_duration_ms=round(duration_ms, 4),
        integrity_checked=True,
        integrity_ok=integrity_ok,
        integrity_detail=integrity_detail,
        frozen_raw_probability=frozen_raw,
        frozen_calibrated_probability=frozen_calibrated,
        frozen_decision=frozen_decision,
        raw_abs_diff=raw_diff,
        calibrated_abs_diff=calibrated_diff,
        probabilities_match=probabilities_match,
        decision_matches=result.decision == frozen_decision,
    )


def verify_all_locked_test_predictions() -> Dict[str, Any]:
    """Run fresh inference on all 608 locked-test records and compare Phase 4.

    Integrity is verified once before the loop; every row is then evaluated
    through the actual RiskGate (no batched or duplicated prediction code).
    """
    from gate.gate_config import verify_gate_frozen_inputs

    integrity = verify_frozen_integrity()
    gate_inputs = verify_gate_frozen_inputs()
    predictions = load_test_predictions().set_index("id")
    decision_mismatches: List[str] = []
    probability_mismatches: List[str] = []
    max_raw_diff = 0.0
    max_calibrated_diff = 0.0
    total_duration_ms = 0.0

    for record_id in locked_test_ids():
        outcome = run_fresh_inference(
            record_id,
            verify_integrity=False,
            integrity_result=integrity,
        )
        total_duration_ms += outcome.inference_duration_ms
        max_raw_diff = max(max_raw_diff, outcome.raw_abs_diff)
        max_calibrated_diff = max(max_calibrated_diff, outcome.calibrated_abs_diff)
        if not outcome.decision_matches or outcome.decision != (
            "EXECUTE"
            if int(predictions.loc[record_id, "primary_group_crc_execute"]) == 1
            else "ABSTAIN"
        ):
            decision_mismatches.append(str(record_id))
        if not outcome.probabilities_match:
            probability_mismatches.append(str(record_id))

    n_records = len(locked_test_ids())
    ok = (
        not decision_mismatches
        and not probability_mismatches
        and integrity["ok"]
        and bool(gate_inputs)
    )
    return {
        "ok": ok,
        "n_records": n_records,
        "n_decision_mismatches": len(decision_mismatches),
        "n_probability_mismatches": len(probability_mismatches),
        "decision_mismatches": decision_mismatches,
        "probability_mismatches": probability_mismatches,
        "max_raw_abs_diff": max_raw_diff,
        "max_calibrated_abs_diff": max_calibrated_diff,
        "tolerance": PROBABILITY_COMPARISON_TOLERANCE,
        "total_inference_duration_ms": round(total_duration_ms, 3),
        "files_verified": integrity["result"].get("frozen_files_snapshot_count"),
    }


def model_information() -> Dict[str, Any]:
    """Return model/calibrator metadata from config and frozen JSON files."""
    model_config = load_model_config()
    metadata_path = resolve_path(model_config["model"]["metadata_path"])
    calibrator_meta_path = resolve_path(model_config["calibrator"]["metadata_path"])
    model_metadata = {}
    if metadata_path.exists():
        model_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    calibrator_metadata = {}
    if calibrator_meta_path.exists():
        calibrator_metadata = json.loads(calibrator_meta_path.read_text(encoding="utf-8"))
    selected = calibrator_metadata.get("selected_calibrator", {})
    return {
        "model_name": model_config["model"]["model_name"],
        "model_path": model_config["model"]["artifact_path"],
        "model_sha256": model_config["model"]["sha256"],
        "feature_configuration": model_config["model"]["feature_configuration"],
        "feature_count": model_config["model"]["feature_count"],
        "calibrator_method": model_config["calibrator"]["method"],
        "calibrator_path": model_config["calibrator"]["artifact_path"],
        "calibrator_sha256": model_config["calibrator"]["sha256"],
        "model_metadata": model_metadata,
        "calibrator_metadata": calibrator_metadata,
        "platt_fitted_parameters": selected.get("fitted_parameters", {}),
        "selected_method": calibrator_metadata.get("selected_method"),
    }
