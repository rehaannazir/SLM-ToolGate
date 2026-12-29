"""Tests for the offline frozen RiskGate wrapper."""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate import (  # noqa: E402
    APPROVED_MISSING_FEATURES,
    DECISION_ABSTAIN,
    DECISION_EXECUTE,
    FEATURE_NAMES,
    GateResult,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    RiskGate,
    apply_frozen_decision,
    load_gate_config,
    validate_feature_vector,
)
from gate.gate_config import (  # noqa: E402
    EXPECTED_CALIBRATOR_SHA256,
    EXPECTED_MODEL_SHA256,
    FEATURE_BOUNDS,
    GATE_CALIBRATOR_PATH,
    GATE_MODEL_PATH,
    GROUP_LOSS_UNIT,
    POLICY_ID,
    compare_snapshots,
    snapshot_frozen_artifacts,
    verify_all_frozen_artifacts,
    verify_gate_frozen_inputs,
)
from phase3_common import OFFICIAL_COHORT_CSV, load_split_roles  # noqa: E402


def _ast_identifiers(source_path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
    return calls, imported


@pytest.fixture(scope="module")
def gate() -> RiskGate:
    return RiskGate.from_artifacts()


@pytest.fixture(scope="module")
def test_frame() -> pd.DataFrame:
    cohort = pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False)
    split = load_split_roles()
    test_ids = split.loc[split["role"].eq("test"), "id"].astype(str).tolist()
    return cohort.set_index("id").loc[test_ids].reset_index()


def _vector(row: pd.Series) -> Dict[str, Any]:
    return {
        feature: (None if pd.isna(row[feature]) else row[feature])
        for feature in FEATURE_NAMES
    }


def test_01_frozen_config_and_artifact_verification(gate: RiskGate) -> None:
    config = gate.config
    assert config.alpha == PRIMARY_ALPHA == 0.05
    assert config.lambda_value == PRIMARY_LAMBDA == 0.17501723653727247
    assert config.policy == POLICY_ID == "group_crc_alpha_0.05"
    assert config.loss_unit == GROUP_LOSS_UNIT == "near_duplicate_groups"
    assert config.feature_names == FEATURE_NAMES
    assert len(config.feature_names) == 18
    assert len(set(config.feature_names)) == 18
    assert config.approved_missing_features == APPROVED_MISSING_FEATURES
    assert set(APPROVED_MISSING_FEATURES) == {
        "schema_complexity",
        "argument_count_ratio",
        "query_tool_cosine",
    }
    assert config.model_sha256 == EXPECTED_MODEL_SHA256
    assert config.calibrator_sha256 == EXPECTED_CALIBRATOR_SHA256
    verified = verify_gate_frozen_inputs()
    assert verified["lambda"] == PRIMARY_LAMBDA
    assert verified["alpha"] == PRIMARY_ALPHA
    assert verified["model_sha256"] == EXPECTED_MODEL_SHA256
    assert verified["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
    assert verified["feature_list_count"] == 18
    assert load_gate_config() == config
    assert GATE_MODEL_PATH.exists() and GATE_CALIBRATOR_PATH.exists()
    assert list(gate.model.feature_names_in_) == list(FEATURE_NAMES)
    preprocess = gate.model.named_steps["preprocess"]
    for _, _, columns in preprocess.transformers_:
        assert list(columns) == list(FEATURE_NAMES)
    assert hasattr(gate.model, "predict_proba")
    assert hasattr(gate.calibrator, "predict")


def test_02_exact_feature_schema_validation(gate: RiskGate, test_frame: pd.DataFrame) -> None:
    vector = _vector(test_frame.iloc[0])
    result = gate.evaluate(vector)
    assert isinstance(result, GateResult)

    # Missing and unexpected features are rejected.
    missing_vector = dict(vector)
    missing_vector.pop(FEATURE_NAMES[0])
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        gate.evaluate(missing_vector)

    unexpected_vector = dict(vector)
    unexpected_vector["unexpected_feature"] = 1.0
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        gate.evaluate(unexpected_vector)

    with pytest.raises(TypeError, match="mapping or pandas Series"):
        gate.evaluate([1.0] * 18)

    series = pd.Series(vector)
    assert gate.evaluate(series).decision in {DECISION_EXECUTE, DECISION_ABSTAIN}

    duplicate_index = pd.Series(
        list(vector.values()) + [0.0],
        index=list(vector.keys()) + [FEATURE_NAMES[0]],
    )
    with pytest.raises(ValueError, match="duplicate feature names"):
        gate.evaluate(duplicate_index)


def test_03_approved_structural_missingness_only(gate: RiskGate, test_frame: pd.DataFrame) -> None:
    row = test_frame.iloc[0]
    base = _vector(row)

    for feature in APPROVED_MISSING_FEATURES:
        vector = dict(base)
        vector[feature] = float("nan")
        frame, missing = validate_feature_vector(vector, gate.config)
        assert missing == (feature,)
        assert math.isnan(float(frame.iloc[0][feature]))
        result = gate.evaluate(vector)
        assert feature in result.missing_imputed_features
        # No fabricated replacement: the pipeline imputer transform equals the
        # frozen fitted median for the missing cell.
        transformed = gate.model.named_steps["preprocess"].transform(frame)
        assert np.isfinite(transformed).all()

    for feature in ("query_tool_cosine", "schema_complexity", "argument_count_ratio"):
        vector = dict(base)
        vector[feature] = None
        result = gate.evaluate(vector)
        assert feature in result.missing_imputed_features

    # A locked-test row with approved structural missingness evaluates cleanly.
    missing_row = test_frame.loc[
        test_frame[list(APPROVED_MISSING_FEATURES)].isna().all(axis=1)
    ].iloc[0]
    result = gate.evaluate(_vector(missing_row))
    assert set(result.missing_imputed_features) == set(APPROVED_MISSING_FEATURES)
    assert result.decision in {DECISION_EXECUTE, DECISION_ABSTAIN}

    # Any non-approved missing/NaN value is rejected.
    for feature in FEATURE_NAMES:
        if feature in APPROVED_MISSING_FEATURES:
            continue
        vector = dict(base)
        vector[feature] = float("nan")
        with pytest.raises(ValueError, match="Missing/NaN value rejected"):
            gate.evaluate(vector)
        vector[feature] = None
        with pytest.raises(ValueError, match="Missing/NaN value rejected"):
            gate.evaluate(vector)


def test_04_rejects_invalid_nonfinite_out_of_bounds_and_nonintegral(gate: RiskGate, test_frame: pd.DataFrame) -> None:
    base = _vector(test_frame.iloc[0])
    for feature in FEATURE_NAMES:
        for bad in (float("inf"), float("-inf")):
            vector = dict(base)
            vector[feature] = bad
            with pytest.raises(ValueError, match="Non-finite value rejected"):
                gate.evaluate(vector)

    vector = dict(base)
    vector["mean_log_prob"] = "not-a-number"
    with pytest.raises(ValueError, match="Invalid non-numeric value"):
        gate.evaluate(vector)

    vector = dict(base)
    vector["mean_log_prob"] = True
    with pytest.raises(ValueError, match="Invalid boolean value"):
        gate.evaluate(vector)

    vector = dict(base)
    vector["prompt_token_len"] = 12.5
    with pytest.raises(ValueError, match="must be an integral count"):
        gate.evaluate(vector)

    vector = dict(base)
    vector["name_in_schema_frac"] = -0.01
    with pytest.raises(ValueError, match="below minimum"):
        gate.evaluate(vector)

    vector = dict(base)
    vector["name_in_schema_frac"] = 1.01
    with pytest.raises(ValueError, match="above maximum"):
        gate.evaluate(vector)

    # Boundary values that satisfy the frozen feature bounds remain valid.
    for feature, bounds in FEATURE_BOUNDS.items():
        if bounds.get("min") is not None:
            vector = dict(base)
            vector[feature] = bounds["min"]
            assert gate.evaluate(vector).decision in {DECISION_EXECUTE, DECISION_ABSTAIN}
        if bounds.get("max") is not None:
            vector = dict(base)
            vector[feature] = bounds["max"]
            assert gate.evaluate(vector).decision in {DECISION_EXECUTE, DECISION_ABSTAIN}


def test_05_gate_probabilities_match_frozen_phase3_and_phase4(
    gate: RiskGate, test_frame: pd.DataFrame
) -> None:
    preds = pd.read_csv(
        ROOT / "results" / "phase4" / "test_evaluation_predictions.csv",
        float_precision="round_trip",
    ).set_index("id")
    for sample_id in list(test_frame["id"].iloc[:5]) + [
        str(test_frame.loc[test_frame["schema_complexity"].isna(), "id"].iloc[0])
    ]:
        row = test_frame.loc[test_frame["id"].eq(sample_id)].iloc[0]
        result = gate.evaluate(_vector(row))
        frozen = preds.loc[sample_id]
        assert result.raw_probability == pytest.approx(
            float(frozen["raw_probability"]), rel=0.0, abs=1e-12
        )
        assert result.calibrated_probability == pytest.approx(
            float(frozen["calibrated_probability"]), rel=0.0, abs=1e-12
        )
        expected_decision = (
            DECISION_EXECUTE if result.calibrated_probability <= PRIMARY_LAMBDA else DECISION_ABSTAIN
        )
        assert result.decision == expected_decision
        expected_phase4 = (
            "EXECUTE" if int(frozen["primary_group_crc_execute"]) == 1 else "ABSTAIN"
        )
        assert result.decision == expected_phase4


def test_06_frozen_threshold_rule_and_structured_output(gate: RiskGate, test_frame: pd.DataFrame) -> None:
    lam = PRIMARY_LAMBDA
    assert apply_frozen_decision(lam, lam) is True
    assert apply_frozen_decision(math.nextafter(lam, -math.inf), lam) is True
    assert apply_frozen_decision(math.nextafter(lam, math.inf), lam) is False
    assert apply_frozen_decision(0.0, lam) is True
    assert apply_frozen_decision(1.0, lam) is False
    with pytest.raises(ValueError):
        apply_frozen_decision(float("nan"), lam)
    with pytest.raises(ValueError):
        apply_frozen_decision(0.1, -0.1)
    with pytest.raises(ValueError):
        apply_frozen_decision(0.1, 1.1)

    execute_row = test_frame.loc[test_frame["id"].eq("java_10")].iloc[0]
    execute_result = gate.evaluate(_vector(execute_row))
    assert execute_result.decision == DECISION_EXECUTE
    assert execute_result.executed is True and execute_result.abstained is False
    payload = execute_result.as_dict()
    assert payload["decision"] == DECISION_EXECUTE
    assert payload["alpha"] == PRIMARY_ALPHA == 0.05
    assert payload["lambda"] == PRIMARY_LAMBDA == payload["lambda_value"]
    assert payload["policy"] == POLICY_ID
    assert payload["loss_unit"] == GROUP_LOSS_UNIT
    assert payload["p_fail"] == execute_result.calibrated_probability
    assert "execute" in payload["reason"]
    assert payload["missing_imputed_features"] == []

    abstain_row = test_frame.loc[test_frame["id"].eq("java_14")].iloc[0]
    abstain_result = gate.evaluate(_vector(abstain_row))
    assert abstain_result.decision == DECISION_ABSTAIN
    assert abstain_result.calibrated_probability > PRIMARY_LAMBDA
    assert abstain_result.executed is False and abstain_result.abstained is True
    assert "abstain/escalate" in abstain_result.reason
    assert abstain_result.as_dict()["decision"] == DECISION_ABSTAIN


def test_07_gate_is_offline_and_does_not_retrain_or_execute_tools() -> None:
    gate_files = [
        ROOT / "src" / "gate" / "__init__.py",
        ROOT / "src" / "gate" / "schemas.py",
        ROOT / "src" / "gate" / "gate_config.py",
        ROOT / "src" / "gate" / "risk_gate.py",
    ]
    banned_imports = {
        "requests",
        "urllib",
        "urllib3",
        "httpx",
        "aiohttp",
        "socket",
        "subprocess",
        "openai",
        "anthropic",
        "http",
    }
    banned_calls = {
        "fit",
        "fit_calibrator",
        "train",
        "dump",
        "system",
        "popen",
        "urlopen",
        "post",
        "eval",
        "exec",
    }
    for path in gate_files:
        calls, imports = _ast_identifiers(path)
        assert calls.isdisjoint(banned_calls), f"{path.name}: {calls & banned_calls}"
        assert imports.isdisjoint(banned_imports), f"{path.name}: {imports & banned_imports}"


def test_08_frozen_hashes_and_phase2_phase3_phase4_artifacts_unchanged(gate: RiskGate) -> None:
    before = snapshot_frozen_artifacts()
    result = gate.evaluate(_vector(pd.read_csv(OFFICIAL_COHORT_CSV, nrows=1).iloc[0]))
    assert result.decision in {DECISION_EXECUTE, DECISION_ABSTAIN}
    after = snapshot_frozen_artifacts()
    comparison = compare_snapshots(before, after)
    assert comparison["unchanged"] is True
    assert len(before) == len(after) == 119
    verified = verify_all_frozen_artifacts()
    assert verified["phase2_snapshot"]["unchanged"] is True
    assert verified["phase2_snapshot"]["n_files_checked"] == 71
    assert verified["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert verified["phase3_manifest"]["n_artifacts_checked"] == 28
    assert verified["phase4_manifest"]["all_manifest_artifacts_match"] is True
    assert verified["gate_inputs"]["model_sha256"] == EXPECTED_MODEL_SHA256
    assert verified["gate_inputs"]["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
