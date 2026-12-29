"""Tests for Phase 4 final locked-test evaluation.

Covers the 15 required evaluation/validation items: test ID alignment,
duplicate ID detection, missing-label detection, probability range validation,
fixed frozen lambda application, execution/abstention classification, coverage
formula, empirical joint-risk formula, conditional failure-rate formula,
group-level aggregation, no threshold optimization, no calibrator refitting, no
model retraining, frozen input hashes unchanged, and Phase 2/Phase 3 artifact
preservation. Also checks the produced Phase 4 artifacts and manifest hashes.
"""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import phase4_final_test_evaluation as p4  # noqa: E402
from phase3_common import (  # noqa: E402
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_SPLIT_METADATA_SHA256,
    EXPECTED_SPLIT_SHA256,
    assert_no_label_columns,
    load_split_roles,
    read_json,
    sha256_file,
)
from phase3_probability_calibration import (  # noqa: E402
    apply_calibrator,
)


def _ast_call_names(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def test_01_test_id_alignment_detects_order_and_membership_mismatch() -> None:
    ids = ["a", "b", "c"]
    assert p4.validate_test_id_alignment(ids, ids) is True
    with pytest.raises(ValueError, match="order does not align"):
        p4.validate_test_id_alignment(["b", "a", "c"], ids)
    with pytest.raises(ValueError, match="ID set mismatch"):
        p4.validate_test_id_alignment(["a", "b", "d"], ids)
    with pytest.raises(ValueError, match="prediction rows"):
        p4.validate_test_id_alignment(["a", "b"], ids)


def test_02_duplicate_id_detection() -> None:
    assert p4.find_duplicate_ids(["a", "b", "a", "c", "b", "b"]) == ["a", "b"]
    assert p4.find_duplicate_ids(["a", "b", "c"]) == []
    with pytest.raises(ValueError, match="duplicate IDs"):
        p4.assert_unique_ids(["a", "a"], context="test")
    frame = pd.DataFrame(
        {
            "id": ["a", "a", "b"],
            "raw_probability": [0.1, 0.2, 0.3],
            "calibrated_probability": [0.1, 0.2, 0.3],
        }
    )
    labels = pd.DataFrame({"id": ["a", "b"], "y_loss": [0, 1]})
    with pytest.raises(ValueError, match="duplicate IDs"):
        p4.join_predictions_with_labels(frame, labels, ["a", "a", "b"])


def test_03_missing_label_detection() -> None:
    with pytest.raises(ValueError, match="missing labels"):
        p4.validate_label_coverage(
            ["a", "b"], {"a": 0}, context="test label coverage"
        )
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "raw_probability": [0.1, 0.2, 0.3],
            "calibrated_probability": [0.1, 0.2, 0.3],
        }
    )
    missing_row_labels = pd.DataFrame({"id": ["a", "c"], "y_loss": [0, 1]})
    with pytest.raises(ValueError, match="missing labels"):
        p4.join_predictions_with_labels(
            frame, missing_row_labels, ["a", "b", "c"]
        )
    nan_labels = pd.DataFrame(
        {"id": ["a", "b", "c"], "y_loss": [0, np.nan, 1]}
    )
    with pytest.raises(ValueError, match="Missing locked-test labels"):
        p4.join_predictions_with_labels(frame, nan_labels, ["a", "b", "c"])
    with pytest.raises(FileNotFoundError, match="pre-flight"):
        p4.require_preflight_gate(ROOT / "does_not_exist_phase4_preflight.json")


def test_04_probability_range_validation() -> None:
    valid = p4.validate_probability_vector([0.0, 0.5, 1.0], context="test")
    assert np.allclose(valid, [0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="non-finite"):
        p4.validate_probability_vector([0.1, np.nan], context="test")
    with pytest.raises(ValueError, match="outside"):
        p4.validate_probability_vector([-0.01, 0.5], context="test")
    with pytest.raises(ValueError, match="outside"):
        p4.validate_probability_vector([0.5, 1.01], context="test")
    with pytest.raises(ValueError, match="empty"):
        p4.validate_probability_vector([], context="test")


def test_05_correct_fixed_lambda_application_no_rounding() -> None:
    frozen = p4.load_frozen_lambdas()
    for unit, expected_by_alpha in p4.EXPECTED_FROZEN_LAMBDAS.items():
        for alpha, expected_lambda in expected_by_alpha.items():
            assert frozen["lambdas"][unit][alpha] == expected_lambda
            assert p4.get_frozen_lambda(frozen, unit, alpha) == expected_lambda
    lam = p4.get_frozen_lambda(
        frozen, p4.GROUP_LOSS_UNIT, p4.PRIMARY_ALPHA
    )
    probs = np.array(
        [
            np.nextafter(lam, -np.inf),
            lam,
            np.nextafter(lam, np.inf),
        ]
    )
    executed = p4.apply_frozen_lambda(probs, lam)
    assert executed.tolist() == [True, True, False]
    # The exact frozen threshold is used, not a six-decimal rounded value.
    assert p4.apply_frozen_lambda([0.1750172365], 0.175017) is not None
    assert bool(p4.apply_frozen_lambda([0.1750172365], 0.175017)[0]) is False
    assert bool(p4.apply_frozen_lambda([0.1750172365], lam)[0]) is True
    all_execute = p4.apply_frozen_lambda([0.0, 0.5, 1.0], 1.0)
    assert all_execute.tolist() == [True, True, True]


def test_06_execution_and_abstention_classification() -> None:
    probs = np.array([0.0, 0.2, 0.2, 0.2000001, 1.0])
    executed, abstained = p4.classify_executions(probs, 0.2)
    assert executed.tolist() == [True, True, True, False, False]
    assert abstained.tolist() == [False, False, False, True, True]
    assert (executed & abstained).sum() == 0
    assert (executed | abstained).all()
    assert int(executed.sum()) == 3
    assert int(abstained.sum()) == 2


def test_07_coverage_formula() -> None:
    assert p4.compute_execution_coverage(350, 608) == pytest.approx(
        350 / 608, rel=0.0, abs=1e-15
    )
    assert p4.compute_execution_coverage(0, 608) == 0.0
    assert p4.compute_execution_coverage(608, 608) == 1.0
    with pytest.raises(ValueError):
        p4.compute_execution_coverage(0, 0)
    with pytest.raises(ValueError):
        p4.compute_execution_coverage(609, 608)
    with pytest.raises(ValueError):
        p4.compute_execution_coverage(-1, 608)


def test_08_empirical_joint_risk_formula() -> None:
    assert p4.compute_empirical_joint_risk(24, 608) == pytest.approx(
        24 / 608, rel=0.0, abs=1e-15
    )
    assert p4.compute_empirical_joint_risk(0, 608) == 0.0
    with pytest.raises(ValueError):
        p4.compute_empirical_joint_risk(1, 0)
    with pytest.raises(ValueError):
        p4.compute_empirical_joint_risk(-1, 608)
    with pytest.raises(ValueError):
        p4.compute_empirical_joint_risk(609, 608)


def test_09_conditional_failure_rate_formula() -> None:
    assert p4.compute_conditional_failure_rate(24, 350) == pytest.approx(
        24 / 350, rel=0.0, abs=1e-15
    )
    assert math.isnan(p4.compute_conditional_failure_rate(0, 0))
    with pytest.raises(ValueError):
        p4.compute_conditional_failure_rate(2, 1)
    with pytest.raises(ValueError):
        p4.compute_conditional_failure_rate(-1, 2)
    with pytest.raises(ValueError):
        p4.compute_conditional_failure_rate(1, -2)


def test_10_group_level_aggregation_distinct_from_row_joint_risk() -> None:
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    y = np.array([1, 0, 1, 1])
    groups = ["a", "a", "b", "c"]
    table = p4.group_aggregation_table(probs, y, 0.25, groups)
    assert table["group_id"].tolist() == ["a", "b", "c"]
    row_a = table.loc[table["group_id"].eq("a")].iloc[0]
    assert int(row_a["group_size"]) == 2
    assert int(row_a["executed_calls"]) == 2
    assert int(row_a["executed_failures"]) == 1
    assert float(row_a["group_bounded_loss"]) == pytest.approx(0.5)
    assert float(table["group_bounded_loss"].mean()) == pytest.approx(0.5 / 3)
    assert p4.group_level_mean_bounded_loss(probs, y, 0.25, groups) == pytest.approx(
        0.5 / 3
    )
    summary = p4.summarize_execution_policy(
        probs,
        y,
        0.25,
        groups,
        policy_id="synthetic",
        loss_unit=p4.GROUP_LOSS_UNIT,
        alpha=p4.PRIMARY_ALPHA,
        is_primary_policy=True,
    )
    assert summary["executed_calls"] == 2
    assert summary["empirical_joint_risk"] == pytest.approx(1 / 4)
    assert summary["group_level_mean_bounded_loss"] == pytest.approx(0.5 / 3)
    assert summary["n_test_groups"] == 3
    assert summary["groups_with_executed_calls"] == 1
    assert summary["groups_with_executed_failures"] == 1
    assert summary["executed_calls"] + summary["abstained_calls"] == 4


def test_11_no_threshold_optimization_and_frozen_sensitivity() -> None:
    banned = {
        "candidate_thresholds",
        "select_row_level_crc_threshold",
        "select_group_level_crc_threshold",
        "corrected_risk_bound",
    }
    calls = _ast_call_names(ROOT / "src" / "phase4_final_test_evaluation.py")
    assert calls.isdisjoint(banned)
    frozen = p4.load_frozen_lambdas()
    assert frozen["alpha_values"] == [0.01, 0.025, 0.05, 0.10]
    assert len(frozen["lambdas"][p4.GROUP_LOSS_UNIT]) == 4
    assert len(frozen["lambdas"][p4.ROW_LOSS_UNIT]) == 4
    sensitivity = pd.read_csv(
        p4.CRC_SENSITIVITY_CSV, float_precision="round_trip"
    )
    assert len(sensitivity) == 8
    assert set(sensitivity["loss_unit"]) == {
        p4.GROUP_LOSS_UNIT,
        p4.ROW_LOSS_UNIT,
    }
    for _, row in sensitivity.iterrows():
        expected = frozen["lambdas"][row["loss_unit"]][float(row["alpha"])]
        assert float(row["lambda_selected"]) == expected
    selective = pd.read_csv(
        p4.SELECTIVE_METRICS_CSV, float_precision="round_trip"
    )
    assert len(selective) == 2
    assert selective.columns.is_unique
    primary = selective.loc[selective["is_primary_policy"]].iloc[0]
    assert float(primary["lambda_selected"]) == pytest.approx(
        frozen["lambdas"][p4.GROUP_LOSS_UNIT][p4.PRIMARY_ALPHA],
        rel=0.0,
        abs=0.0,
    )
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    assert manifest["guarantees_and_prohibitions"]["no_threshold_tuning"] is True
    assert (
        manifest["guarantees_and_prohibitions"][
            "no_test_based_policy_selection"
        ]
        is True
    )


def test_12_no_calibrator_refitting() -> None:
    calls = _ast_call_names(ROOT / "src" / "phase4_final_test_evaluation.py")
    assert "fit" not in calls
    assert "fit_calibrator" not in calls
    assert "dump" not in calls
    assert sha256_file(p4.SELECTED_CALIBRATOR_MODEL) == (
        p4.EXPECTED_SELECTED_CALIBRATOR_SHA256
    )
    preds = pd.read_csv(p4.EVALUATION_PREDICTIONS_CSV, float_precision="round_trip")
    calibrator = joblib.load(p4.SELECTED_CALIBRATOR_MODEL)
    reapplied = apply_calibrator(
        calibrator, preds["raw_probability"].to_numpy(dtype=float)
    )
    assert np.allclose(
        reapplied,
        preds["calibrated_probability"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    assert manifest["selected_calibrator"]["refitted"] is False
    assert manifest["guarantees_and_prohibitions"]["no_calibrator_refitting"] is True


def test_13_no_model_retraining() -> None:
    calls = _ast_call_names(ROOT / "src" / "phase4_final_test_evaluation.py")
    assert "fit" not in calls
    assert "train" not in calls
    assert "dump" not in calls
    assert "LGBMClassifier" not in calls
    assert sha256_file(p4.LIGHTGBM_C_MODEL) == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    assert manifest["selected_model"]["retrained"] is False
    assert manifest["guarantees_and_prohibitions"]["no_model_retraining"] is True
    assert (
        manifest["guarantees_and_prohibitions"][
            "no_feature_or_hyperparameter_changes"
        ]
        is True
    )


def test_14_frozen_input_hashes_unchanged() -> None:
    frozen = p4.verify_frozen_model_and_calibrator()
    assert frozen["dataset_sha256"] == EXPECTED_DATASET_SHA256
    assert frozen["split_sha256"] == EXPECTED_SPLIT_SHA256
    assert frozen["split_metadata_sha256"] == EXPECTED_SPLIT_METADATA_SHA256
    assert frozen["fold_assignments_sha256"] == EXPECTED_FOLD_ASSIGNMENTS_SHA256
    assert frozen["model_sha256"] == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    assert frozen["calibrator_sha256"] == p4.EXPECTED_SELECTED_CALIBRATOR_SHA256
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    assert manifest["inputs"]["dataset"]["sha256"] == EXPECTED_DATASET_SHA256
    assert manifest["inputs"]["split"]["sha256"] == EXPECTED_SPLIT_SHA256
    assert (
        manifest["inputs"]["lightgbm_c_model"]["sha256"]
        == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    )
    assert (
        manifest["inputs"]["selected_platt_calibrator"]["sha256"]
        == p4.EXPECTED_SELECTED_CALIBRATOR_SHA256
    )
    assert manifest["guarantees_and_prohibitions"]["no_phase2_phase3_artifacts_modified"] is True


def test_15_phase2_and_phase3_artifacts_unchanged() -> None:
    phase3_check = p4.verify_phase3_manifest()
    assert phase3_check["all_manifest_artifacts_match"] is True
    assert phase3_check["manifest_sha256"] == p4.EXPECTED_PHASE3_MANIFEST_SHA256
    assert phase3_check["n_artifacts_checked"] == 28
    phase2_check = p4.verify_phase2_against_phase3_snapshot()
    assert phase2_check["unchanged"] is True
    assert phase2_check["n_files_checked"] == 71
    snapshot_before = p4.snapshot_phase2_and_phase3_artifacts()
    snapshot_after = p4.snapshot_phase2_and_phase3_artifacts()
    assert p4.compare_snapshots(snapshot_before, snapshot_after)["unchanged"] is True
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    assert manifest["phase2_phase3_preservation"]["unchanged"] is True
    assert manifest["phase2_preservation"]["unchanged"] is True
    assert manifest["phase3_manifest_verification"]["n_artifacts_checked"] == 28


# ---------------------------------------------------------------------------
# Additional artifact and consistency checks
# ---------------------------------------------------------------------------
def test_preflight_report_precedes_and_passes_all_checks() -> None:
    preflight = read_json(p4.PREFLIGHT_JSON)
    assert preflight["all_checks_passed"] is True
    assert preflight["test_labels_loaded"] is False
    assert preflight["test_labels_accessed_during_preflight"] is False
    assert all(preflight["checks"].values())
    required_checks = {
        "cohort_sha256_matches_frozen",
        "split_sha256_matches_frozen",
        "lightgbm_c_model_sha256_matches_frozen",
        "selected_platt_calibrator_sha256_matches_frozen",
        "phase3_manifest_sha256_and_artifacts_match",
        "phase2_artifacts_unchanged_vs_phase3_snapshot",
        "raw_test_prediction_ids_align_exactly",
        "calibrated_test_prediction_ids_align_exactly",
        "raw_test_prediction_columns_label_free",
        "calibrated_test_prediction_columns_label_free",
        "raw_test_probabilities_finite_unit_interval",
        "calibrated_test_probabilities_finite_unit_interval",
        "frozen_alpha_and_lambda_verification_passed",
    }
    assert required_checks <= set(preflight["checks"])
    assert p4.PREFLIGHT_MD.exists()
    assert p4.PREFLIGHT_MD.stat().st_size > 0


def test_required_artifacts_exist_and_manifest_hashes_verify() -> None:
    required = [
        p4.PREFLIGHT_JSON,
        p4.MODEL_METRICS_CSV,
        p4.CALIBRATION_METRICS_CSV,
        p4.SELECTIVE_METRICS_CSV,
        p4.CRC_SENSITIVITY_CSV,
        p4.CATEGORY_DIAGNOSTICS_CSV,
        p4.GROUP_DIAGNOSTICS_CSV,
        p4.EVALUATION_PREDICTIONS_CSV,
        p4.CONFUSION_MATRIX_CSV,
        p4.TEST_MANIFEST_JSON,
        p4.TEST_HASHES_JSON,
        p4.FINAL_REPORT_MD,
        p4.RAW_RELIABILITY_PNG,
        p4.CALIBRATED_RELIABILITY_PNG,
        p4.PR_CURVE_PNG,
        p4.ROC_CURVE_PNG,
        p4.PROB_DISTRIBUTION_PNG,
    ]
    for path in required:
        assert path.exists(), path
        assert path.stat().st_size > 0, path
    manifest = read_json(p4.TEST_MANIFEST_JSON)
    listed = {item["path"]: item for item in manifest["artifacts"]}
    assert p4._rel(p4.TEST_HASHES_JSON) in listed
    assert p4._rel(p4.FINAL_REPORT_MD) in listed
    for rel_path, entry in listed.items():
        path = ROOT / rel_path
        assert path.exists()
        assert sha256_file(path) == entry["sha256"], rel_path
        assert path.stat().st_size == entry["size_bytes"], rel_path
    hashes = read_json(p4.TEST_HASHES_JSON)
    for rel_path, expected_sha in hashes["generated_artifacts"].items():
        assert sha256_file(ROOT / rel_path) == expected_sha, rel_path
    assert manifest["artifact_count_including_hashes"] == len(listed)


def test_primary_policy_metrics_recompute_from_predictions() -> None:
    preds = pd.read_csv(p4.EVALUATION_PREDICTIONS_CSV, float_precision="round_trip")
    selective = pd.read_csv(p4.SELECTIVE_METRICS_CSV, float_precision="round_trip")
    primary = selective.loc[selective["is_primary_policy"]].iloc[0]
    assert len(preds) == 608
    assert preds.columns.is_unique
    assert_no_label_columns(
        pd.read_csv(
            p4.RAW_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
        ).columns,
        context="raw locked test",
    )
    y = preds["y_loss"].to_numpy(dtype=int)
    calibrated = preds["calibrated_probability"].to_numpy(dtype=float)
    groups = preds["group_id_near_0.9"].astype(str).to_numpy()
    frozen = p4.load_frozen_lambdas()
    lam = p4.get_frozen_lambda(
        frozen, p4.GROUP_LOSS_UNIT, p4.PRIMARY_ALPHA
    )
    recomputed = p4.summarize_execution_policy(
        calibrated,
        y,
        lam,
        groups,
        policy_id="recomputed_primary",
        loss_unit=p4.GROUP_LOSS_UNIT,
        alpha=p4.PRIMARY_ALPHA,
        is_primary_policy=True,
    )
    for key in (
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "correctly_executed_calls",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_level_mean_bounded_loss",
        "n_test_groups",
        "groups_with_executed_calls",
        "groups_with_executed_failures",
    ):
        assert float(recomputed[key]) == pytest.approx(
            float(primary[key]), rel=0.0, abs=1e-12
        )
    assert (preds["primary_group_crc_execute"].to_numpy(dtype=int) == (
        calibrated <= lam
    ).astype(int)).all()
    assert (preds["primary_group_crc_abstain"].to_numpy(dtype=int) == (
        calibrated > lam
    ).astype(int)).all()
    assert len(preds["id"].unique()) == 608
    test_ids = load_split_roles().query("role == 'test'")["id"].tolist()
    assert preds["id"].tolist() == test_ids


def test_category_group_and_report_outputs_have_required_content() -> None:
    categories = pd.read_csv(
        p4.CATEGORY_DIAGNOSTICS_CSV, float_precision="round_trip"
    )
    assert len(categories) == 10
    assert set(categories["category"]) == {
        "java",
        "javascript",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "live_simple",
        "multiple",
        "parallel",
        "parallel_multiple",
        "simple",
    }
    assert int(categories["n"].sum()) == 608
    for category in p4.SPECIAL_ATTENTION_CATEGORIES:
        row = categories.loc[categories["category"].eq(category)].iloc[0]
        assert bool(row["special_attention_flag"]) is True
    for category in ("javascript", "live_parallel", "live_parallel_multiple"):
        row = categories.loc[categories["category"].eq(category)].iloc[0]
        assert bool(row["diagnostic_metrics_computed"]) is False
        assert bool(row["small_sample_flag"]) is True
        assert bool(np.isnan(row["raw_average_precision"]))
    groups = pd.read_csv(p4.GROUP_DIAGNOSTICS_CSV, float_precision="round_trip")
    assert len(groups) == 578
    assert int(groups["group_size"].sum()) == 608
    assert groups["group_id"].is_unique
    selective = pd.read_csv(p4.SELECTIVE_METRICS_CSV, float_precision="round_trip")
    primary = selective.loc[selective["is_primary_policy"]].iloc[0]
    assert float(groups["primary_group_bounded_loss"].mean()) == pytest.approx(
        float(primary["group_level_mean_bounded_loss"]), rel=0.0, abs=1e-12
    )
    assert int(groups["primary_executed_calls"].sum()) == int(
        primary["executed_calls"]
    )
    assert int(groups["primary_executed_failures"].sum()) == int(
        primary["executed_failures"]
    )
    report = p4.FINAL_REPORT_MD.read_text(encoding="utf-8")
    for heading in ("### A.", "### B.", "### C.", "### D.", "### E.", "### F.", "### G.", "### H.", "### I.", "### J."):
        assert heading in report
    assert "does **not** guarantee or directly control the conditional failure rate" in report
    assert "not** proved by this test sample" in report or "not established by this test sample" in report
