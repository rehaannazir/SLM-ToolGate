"""Service-layer, label-redaction, and real fresh-inference tests for ToolGuard."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

ARTIFACTS_PRESENT = all(
    (ROOT / relative).exists()
    for relative in [
        "data/processed/phase2_official_ast_v1.csv",
        "data/processed/phase2_official_ast_split_v1.csv",
        "data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv",
        "models/lightgbm/C_lightgbm.joblib",
        "models/phase3/selected_calibrator.joblib",
        "results/phase3/crc_threshold_results.csv",
        "results/phase4/test_evaluation_predictions.csv",
    ]
)
pytestmark = pytest.mark.skipif(
    not ARTIFACTS_PRESENT,
    reason="Authorized local frozen benchmark/model/result artifacts are not present; "
    "ToolGuard inference services require them.",
)


def test_01_public_locked_test_record_redacts_ground_truth_fields() -> None:
    from slm_toolgate.data import SENSITIVE_RAW_FIELDS, get_public_record

    record = get_public_record("java_10")
    assert record["id"] == "java_10"
    assert record["category_short"] == "java"
    assert len(record["feature_vector"]) == 18
    assert "y_loss" not in record
    assert "ground_truth" not in record
    assert "ast_error_type" not in record
    assert record["raw_response"] is not None

    inventory_fields = {item["field"] for item in record["field_inventory"]}
    # Sensitive raw fields appear only as protected inventory markers, never as
    # public field values on the record.
    protected = {
        item["field"]
        for item in record["field_inventory"]
        if item.get("type") == "protected_label"
    }
    assert "ground_truth_json" in protected
    assert "label_correct" in protected
    assert protected <= SENSITIVE_RAW_FIELDS
    assert not (inventory_fields & SENSITIVE_RAW_FIELDS - protected)
    assert record.get("ground_truth") is None
    assert "ast_error_type" not in record
    assert "y_loss" not in record


def test_02_dataset_overview_split_integrity_and_missingness() -> None:
    from slm_toolgate.data import (
        dataset_overview,
        feature_missingness_table,
        split_summary_table,
    )

    overview = dataset_overview()
    assert overview["rows"] == 2431
    assert overview["columns"] == 32
    assert overview["failures"] == 593
    assert overview["non_failures"] == 1838
    assert overview["groups"] == 2296
    assert overview["categories"] == 10
    assert overview["duplicate_ids"] == 0
    assert overview["duplicate_rows"] == 0
    assert overview["split_group_overlap"] == 0
    assert overview["split_rows"] == 2431
    assert abs(overview["failure_rate"] - 593 / 2431) < 1e-12

    splits = split_summary_table().set_index("split")
    assert splits.loc["train", "rows"] == 1215
    assert splits.loc["calibration", "rows"] == 608
    assert splits.loc["locked test", "rows"] == 608
    assert splits.loc["train", "groups"] == 1145
    assert splits.loc["calibration", "groups"] == 573
    assert splits.loc["locked test", "groups"] == 578
    assert splits.loc["test" if "test" in splits.index else "locked test", "failures_y_loss_1"] == 148

    missing = feature_missingness_table().set_index("feature")
    assert set(missing.index) == {
        "schema_complexity",
        "argument_count_ratio",
        "query_tool_cosine",
    }
    assert all(missing["missing_rows"] == 6)
    assert all(missing["approved_structural_missing"])


def test_03_presets_are_verified_against_frozen_phase4_predictions() -> None:
    from slm_toolgate.data import get_presets

    presets = {item["id"]: item for item in get_presets()}
    assert set(presets) == {"java_10", "java_14", "live_multiple_226-100-0"}
    assert presets["java_10"]["expected_decision"] == "EXECUTE"
    assert presets["java_10"]["y_loss"] == 0
    assert presets["java_14"]["expected_decision"] == "ABSTAIN"
    assert presets["java_14"]["y_loss"] == 1
    assert presets["live_multiple_226-100-0"]["expected_decision"] == "ABSTAIN"
    assert presets["live_multiple_226-100-0"]["y_loss"] == 1
    for preset in presets.values():
        assert preset["verified"] is True


def test_04_fresh_inference_java_10_execute_matches_frozen_prediction() -> None:
    from slm_toolgate.model import run_fresh_inference

    outcome = run_fresh_inference("java_10")
    assert outcome.decision == "EXECUTE"
    assert outcome.frozen_decision == "EXECUTE"
    assert outcome.decision_matches is True
    assert outcome.probabilities_match is True
    assert outcome.integrity_ok is True
    assert outcome.integrity_checked is True
    assert outcome.lambda_value == 0.17501723653727247
    assert outcome.alpha == 0.05
    assert outcome.policy == "group_crc_alpha_0.05"
    assert outcome.missing_imputed_features == ()
    assert abs(outcome.raw_probability - 0.15011443232958804) < 1e-12
    assert abs(outcome.calibrated_probability - 0.06722746388277805) < 1e-12
    assert outcome.inference_duration_ms >= 0.0
    assert outcome.raw_abs_diff <= 1e-6
    assert outcome.calibrated_abs_diff <= 1e-6
    assert outcome.calibrated_probability <= outcome.lambda_value


def test_05_fresh_inference_abstain_presets_and_imputation() -> None:
    from slm_toolgate.model import run_fresh_inference

    java14 = run_fresh_inference("java_14")
    assert java14.decision == "ABSTAIN"
    assert java14.decision_matches is True
    assert java14.probabilities_match is True
    assert abs(java14.calibrated_probability - 0.34691238768081273) < 1e-12
    assert java14.calibrated_probability > java14.lambda_value

    missing = run_fresh_inference("live_multiple_226-100-0")
    assert missing.decision == "ABSTAIN"
    assert missing.decision_matches is True
    assert missing.probabilities_match is True
    assert set(missing.missing_imputed_features) == {
        "schema_complexity",
        "argument_count_ratio",
        "query_tool_cosine",
    }
    assert abs(missing.calibrated_probability - 0.3219537521253929) < 1e-12


def test_06_fresh_inference_rejects_non_locked_test_record() -> None:
    from slm_toolgate.model import run_fresh_inference

    with pytest.raises(ValueError, match="not in the locked test split"):
        run_fresh_inference("not_a_real_record")


def test_07_model_information_matches_frozen_hashes_and_platt_params() -> None:
    from slm_toolgate.model import model_information

    info = model_information()
    assert info["model_name"] == "LightGBM Configuration C"
    assert info["feature_configuration"] == "C"
    assert info["feature_count"] == 18
    assert info["calibrator_method"] == "Platt Scaling"
    assert info["model_sha256"] == (
        "53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5"
    )
    assert info["calibrator_sha256"] == (
        "922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829"
    )
    params = info["platt_fitted_parameters"]
    assert "coefficient" in params and "intercept" in params


def test_08_metrics_evidence_loaders_match_frozen_headline_numbers() -> None:
    from slm_toolgate.metrics import (
        key_findings,
        offline_replay_summary,
        primary_policy_metrics,
        schema_drift_metrics,
        test_model_metrics,
    )

    primary = primary_policy_metrics()
    assert int(primary["executed_calls"]) == 350
    assert int(primary["abstained_calls"]) == 258
    assert int(primary["executed_failures"]) == 24
    assert abs(float(primary["execution_coverage"]) - 0.575658) < 1e-6
    assert abs(float(primary["empirical_joint_risk"]) - 0.039474) < 1e-6
    assert abs(float(primary["conditional_failure_rate"]) - 0.068571) < 1e-6

    model_metrics = test_model_metrics().set_index("probability_source")
    assert abs(float(model_metrics["average_precision"].max()) - 0.772272) < 1e-6

    findings = key_findings()
    assert findings["executed"] == 350
    assert findings["replay_decision_mismatches"] == 0

    replay = offline_replay_summary()
    assert replay["decision_mismatch_count"] == 0
    assert replay["metrics"]["n_test_observations"] == 608

    drift = schema_drift_metrics().set_index("scenario")
    drifted = drift.loc["frozen_gate_schema_drift"]
    assert abs(float(drifted["execution_coverage"]) - 0.386513) < 1e-6
    assert abs(float(drifted["empirical_joint_risk"]) - 0.060855) < 1e-6


def test_09_integrity_checks_pass_and_manifest_verifies_when_built() -> None:
    from slm_toolgate.integrity import (
        collect_integrity_checks,
        verify_artifact_manifest,
        verify_frozen_integrity,
    )

    frozen = verify_frozen_integrity()
    assert frozen["ok"] is True
    result = frozen["result"]
    assert result["frozen_files_snapshot_count"] == 119

    checks = collect_integrity_checks()
    assert len(checks) == 4
    assert all(check.status == "passed" for check in checks), [
        (check.name, check.detail) for check in checks if check.status != "passed"
    ]

    manifest_path = ROOT / "artifacts" / "manifest.json"
    if manifest_path.exists():
        report = verify_artifact_manifest(manifest_path)
        assert report["ok"] is True, report
        assert report["entries_verified"] == report["entries_total"] > 0


def test_10_all_608_fresh_predictions_match_frozen_phase4() -> None:
    from slm_toolgate.model import verify_all_locked_test_predictions

    verification = verify_all_locked_test_predictions()
    assert verification["ok"] is True, verification
    assert verification["n_records"] == 608
    assert verification["n_decision_mismatches"] == 0
    assert verification["n_probability_mismatches"] == 0
    assert verification["max_raw_abs_diff"] <= 1e-6
    assert verification["max_calibrated_abs_diff"] <= 1e-6
    assert verification["files_verified"] == 119
