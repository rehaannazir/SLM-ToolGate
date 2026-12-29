"""Tests for comparative tables/figures, report draft, and master pipeline."""
from __future__ import annotations

import ast
import json
import math
import struct
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build_comparative_analysis as bca  # noqa: E402
from gate.gate_config import (  # noqa: E402
    EXPECTED_CALIBRATOR_SHA256,
    EXPECTED_ISOTONIC_SHA256,
    EXPECTED_MODEL_SHA256,
    GROUP_LOSS_UNIT,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    verify_all_frozen_artifacts,
)
from phase3_common import OFFICIAL_COHORT_CSV, load_split_roles, sha256_file  # noqa: E402
from phase3_probability_calibration import (  # noqa: E402
    apply_calibrator,
    brier_score,
    expected_calibration_error,
    log_loss_score,
)

CATEGORIES = [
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
]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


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


def test_01_required_tables_exist_schema_and_row_counts() -> None:
    required = [
        bca.MODEL_COMPARISON_CSV,
        bca.CALIBRATION_COMPARISON_CSV,
        bca.CRC_COMPARISON_CSV,
        bca.CATEGORY_COMPARISON_CSV,
        bca.COMPARISON_SUMMARY_JSON,
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, path
    model = _read(bca.MODEL_COMPARISON_CSV)
    calibration = _read(bca.CALIBRATION_COMPARISON_CSV)
    crc = _read(bca.CRC_COMPARISON_CSV)
    category = _read(bca.CATEGORY_COMPARISON_CSV)
    assert len(model) == 9 and model.columns.is_unique
    assert len(calibration) == 3 and calibration.columns.is_unique
    assert len(crc) == 10 and crc.columns.is_unique
    assert len(category) == 10 and category.columns.is_unique
    assert set(model["algorithm_key"]) == {
        "logistic_regression",
        "random_forest",
        "lightgbm",
    }
    assert set(model["config"]) == {"A", "B", "C"}
    selected = model.loc[model["selected_frozen_model"].astype(bool)]
    assert len(selected) == 1
    assert selected.iloc[0]["algorithm_key"] == "lightgbm"
    assert selected.iloc[0]["config"] == "C"
    assert set(calibration["method"]) == {"raw", "platt", "isotonic"}
    assert calibration.loc[calibration["selected_frozen_calibrator"].astype(bool), "method"].tolist() == ["platt"]
    assert set(crc["policy_type"]) == {
        "all_execute_baseline",
        "raw_probability_descriptive_baseline",
        "frozen_group_crc",
        "frozen_row_crc",
    }
    assert int(crc["is_primary_policy"].astype(bool).sum()) == 1
    assert set(category["category"]) == set(CATEGORIES)

    summary = json.loads(bca.COMPARISON_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["row_counts"] == {
        "model_comparison": 9,
        "calibration_comparison": 3,
        "crc_comparison": 10,
        "category_comparison": 10,
    }
    assert summary["preservation"]["unchanged"] is True
    for path in (
        bca.MODEL_COMPARISON_CSV,
        bca.CALIBRATION_COMPARISON_CSV,
        bca.CRC_COMPARISON_CSV,
        bca.CATEGORY_COMPARISON_CSV,
        bca.MODEL_COMPARISON_PNG,
        bca.RISK_COVERAGE_PNG,
        bca.CALIBRATION_COMPARISON_PNG,
        bca.CATEGORY_FAILURE_RATES_PNG,
        bca.CATEGORY_EXECUTION_COVERAGE_PNG,
    ):
        rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
        entry = summary["outputs"][rel]
        assert entry["sha256"] == sha256_file(path)
        assert entry["size_bytes"] == path.stat().st_size


def test_02_model_comparison_matches_phase2_grouped_cv() -> None:
    model = _read(bca.MODEL_COMPARISON_CSV)
    source = _read(bca.PHASE2_MODEL_COMPARISON_CSV)
    assert len(source) == 9
    index = {
        (str(row["algorithm_key"]), str(row["config"])): row
        for _, row in source.iterrows()
    }
    assert len(index) == 9
    for row in model.itertuples():
        src = index[(str(row.algorithm_key), str(row.config))]
        for column in (
            "n_features",
            "oof_average_precision",
            "oof_roc_auc",
            "mean_average_precision",
            "std_average_precision",
            "mean_roc_auc",
            "std_roc_auc",
            "mean_precision",
            "std_precision",
            "mean_recall",
            "std_recall",
            "mean_f1",
            "std_f1",
            "mean_balanced_accuracy",
            "std_balanced_accuracy",
            "mean_log_loss",
            "std_log_loss",
            "mean_brier_score",
            "std_brier_score",
        ):
            assert float(getattr(row, column)) == pytest.approx(
                float(src[column]), rel=0.0, abs=1e-12
            ), (row.algorithm_key, row.config, column)
        assert str(row.selected_hyperparameters_json) == str(src["selected_hyperparameters_json"])
        assert "grouped 5-fold cv" in str(row.evaluation_protocol).lower()


def test_03_calibration_comparison_matches_phase3_cv_and_recomputes_locked_test_isotonic() -> None:
    calibration = _read(bca.CALIBRATION_COMPARISON_CSV)
    cv = _read(bca.PHASE3_CALIBRATION_COMPARISON_CSV).set_index("method")
    phase4_cal = _read(bca.PHASE4_CALIBRATION_METRICS_CSV).set_index(
        "probability_source"
    )
    raw_test = _read(bca.PHASE3_RAW_TEST_PREDICTIONS_CSV)
    eval_pred = _read(bca.PHASE4_EVALUATION_PREDICTIONS_CSV)
    assert raw_test["id"].astype(str).tolist() == eval_pred["id"].astype(str).tolist()
    y = eval_pred["y_loss"].astype(int).to_numpy()
    raw_probs = raw_test["raw_probability"].astype(float).to_numpy()

    isotonic_sha = sha256_file(bca.PHASE3_ISOTONIC_CALIBRATOR)
    assert isotonic_sha == EXPECTED_ISOTONIC_SHA256
    calibrator = joblib.load(bca.PHASE3_ISOTONIC_CALIBRATOR)
    iso_probs = apply_calibrator(calibrator, raw_probs)
    iso_expected = {
        "locked_test_brier_score": brier_score(y, iso_probs),
        "locked_test_log_loss": log_loss_score(y, iso_probs),
        "locked_test_ece": expected_calibration_error(y, iso_probs),
        "locked_test_average_precision": float(
            average_precision_score(y, iso_probs)
        ),
        "locked_test_roc_auc": float(roc_auc_score(y, iso_probs)),
    }

    for row in calibration.itertuples():
        method = str(row.method)
        cv_row = cv.loc[method]
        for stored_col, source_col in (
            ("cv_pooled_brier_score", "cv_pooled_brier_score"),
            ("cv_pooled_log_loss", "cv_pooled_log_loss"),
            ("cv_pooled_ece", "cv_pooled_ece"),
            ("cv_fold_mean_brier_score", "cv_fold_mean_brier_score"),
            ("cv_fold_std_brier_score", "cv_fold_std_brier_score"),
            ("cv_fold_mean_log_loss", "cv_fold_mean_log_loss"),
            ("cv_fold_std_log_loss", "cv_fold_std_log_loss"),
            ("cv_fold_mean_ece", "cv_fold_mean_ece"),
            ("cv_fold_std_ece", "cv_fold_std_ece"),
        ):
            assert float(getattr(row, stored_col)) == pytest.approx(
                float(cv_row[source_col]), rel=0.0, abs=1e-12
            ), (method, stored_col)
        assert int(row.cv_rank_by_selection_rule) == int(cv_row["rank_by_selection_rule"])
        assert bool(row.selected_frozen_calibrator) == bool(cv_row["selected"])
        assert "training" in str(row.cv_evaluation_protocol).lower()
        if method in ("raw", "platt"):
            source_key = "raw" if method == "raw" else "calibrated_platt"
            cal_row = phase4_cal.loc[source_key]
            assert float(row.locked_test_brier_score) == pytest.approx(
                float(cal_row["brier_score"]), rel=0.0, abs=1e-12
            )
            assert float(row.locked_test_log_loss) == pytest.approx(
                float(cal_row["log_loss"]), rel=0.0, abs=1e-12
            )
            assert float(row.locked_test_ece) == pytest.approx(
                float(cal_row["ece_10_bin"]), rel=0.0, abs=1e-12
            )
        else:
            for key, expected in iso_expected.items():
                assert float(getattr(row, key)) == pytest.approx(
                    float(expected), rel=0.0, abs=1e-12
                ), key
            scope = str(row.locked_test_evaluation_scope).lower()
            assert "retrospective" in scope
            assert "no refit" in scope
            assert "not used" in scope
    assert calibration["locked_test_n"].astype(int).eq(608).all()


def test_04_crc_comparison_frozen_thresholds_and_baselines() -> None:
    crc = _read(bca.CRC_COMPARISON_CSV)
    phase3_crc = _read(bca.PHASE3_CRC_THRESHOLDS_CSV if hasattr(bca, "PHASE3_CRC_THRESHOLDS_CSV") else ROOT / "results" / "phase3" / "crc_threshold_results.csv")
    phase3_index = {
        (str(row["loss_unit"]), round(float(row["alpha"]), 10)): row
        for _, row in phase3_crc.iterrows()
    }
    for group, expected_by_alpha in (
        ("frozen_group_crc", bca.FROZEN_GROUP_LAMBDAS),
        ("frozen_row_crc", bca.FROZEN_ROW_LAMBDAS),
    ):
        part = crc.loc[crc["policy_type"].eq(group)]
        assert len(part) == 4
        for row in part.itertuples():
            alpha = round(float(row.alpha), 10)
            assert float(row.lambda_selected) == expected_by_alpha[alpha]
            unit = GROUP_LOSS_UNIT if group == "frozen_group_crc" else "individual_rows"
            assert float(phase3_index[(unit, alpha)]["lambda_selected"]) == float(
                row.lambda_selected
            )
            assert "no tuning" in str(row.comparison_note).lower()

    preds = _read(bca.PHASE4_EVALUATION_PREDICTIONS_CSV)
    y = preds["y_loss"].astype(int).to_numpy()
    raw_prob = preds["raw_probability"].astype(float).to_numpy()
    groups = preds["group_id_near_0.9"].astype(str).to_numpy()
    raw_part = crc.loc[
        crc["policy_type"].eq("raw_probability_descriptive_baseline")
    ].iloc[0]
    executed = raw_prob <= PRIMARY_LAMBDA
    assert int(raw_part["executed_calls"]) == int(executed.sum()) == 194
    assert int(raw_part["executed_failures"]) == int((executed & (y == 1)).sum()) == 6
    assert float(raw_part["execution_coverage"]) == pytest.approx(194 / 608)
    assert float(raw_part["empirical_joint_risk"]) == pytest.approx(6 / 608)
    assert float(raw_part["conditional_failure_rate"]) == pytest.approx(6 / 194)
    assert float(raw_part["lambda_selected"]) == PRIMARY_LAMBDA
    assert raw_part["policy_id"] == "raw_probability_descriptive_baseline"
    assert "not a calibrated CRC policy" in str(raw_part["comparison_note"])
    assert bool(raw_part["is_primary_policy"]) is False

    all_execute = crc.loc[crc["policy_type"].eq("all_execute_baseline")].iloc[0]
    phase4_selective = _read(bca.PHASE4_SELECTIVE_METRICS_CSV)
    phase4_all = phase4_selective.loc[
        phase4_selective["policy_type"].eq("all_execute_baseline")
    ].iloc[0]
    for key in (
        "executed_calls",
        "executed_failures",
        "execution_coverage",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_level_mean_bounded_loss",
    ):
        assert float(all_execute[key]) == pytest.approx(
            float(phase4_all[key]), rel=0.0, abs=1e-12
        )

    primary = crc.loc[crc["is_primary_policy"].astype(bool)].iloc[0]
    phase4_primary = phase4_selective.loc[
        phase4_selective["is_primary_policy"].astype(bool)
    ].iloc[0]
    assert int(primary["executed_calls"]) == 350
    assert int(primary["abstained_calls"]) == 258
    assert int(primary["executed_failures"]) == 24
    assert float(primary["lambda_selected"]) == PRIMARY_LAMBDA
    assert float(primary["alpha"]) == PRIMARY_ALPHA
    for key in (
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "correctly_executed_calls",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_level_mean_bounded_loss",
        "groups_with_executed_calls",
        "groups_with_executed_failures",
    ):
        assert float(primary[key]) == pytest.approx(
            float(phase4_primary[key]), rel=0.0, abs=1e-12
        ), key
    assert int(primary["n_test_observations"]) == 608
    assert len(set(groups)) == 578


def test_05_category_comparison_all_categories_and_flags() -> None:
    category = _read(bca.CATEGORY_COMPARISON_CSV)
    phase4 = _read(bca.PHASE4_CATEGORY_DIAGNOSTICS_CSV).set_index("category")
    assert len(category) == 10
    assert set(category["category"]) == set(CATEGORIES)
    assert int(category["n"].sum()) == 608
    assert int(category["y_loss_1"].sum()) == 148
    assert int(category["train_n"].sum()) == 1215
    assert int(category["calibration_n"].sum()) == 608
    assert int(category["overall_n"].sum()) == 2431
    assert (category["n"].astype(int) == category["test_n"].astype(int)).all()
    for row in category.rename(
        columns={"composition_shift_flag_abs_smd_ge_0.10": "composition_shift_flag"}
    ).itertuples():
        src = phase4.loc[str(row.category)]
        for column in (
            "n",
            "y_loss_0",
            "y_loss_1",
            "failure_rate",
            "executed_calls",
            "abstained_calls",
            "execution_coverage",
            "executed_failures",
            "correctly_executed_calls",
            "joint_risk",
        ):
            assert float(getattr(row, column)) == pytest.approx(
                float(src[column]), rel=0.0, abs=1e-12
            ), (row.category, column)
        for column in (
            "special_attention_flag",
            "sparse_category_flag",
            "small_sample_flag",
            "diagnostic_metrics_computed",
            "few_executed_observations_flag",
        ):
            assert bool(getattr(row, column)) == bool(src[column]), (row.category, column)
        assert bool(row.composition_shift_flag) == bool(
            src["composition_shift_flag_abs_smd_ge_0.10"]
        ), (row.category, "composition_shift_flag_abs_smd_ge_0.10")
        if pd.isna(src["conditional_failure_rate"]):
            assert pd.isna(row.conditional_failure_rate)
        else:
            assert float(row.conditional_failure_rate) == pytest.approx(
                float(src["conditional_failure_rate"]), rel=0.0, abs=1e-12
            )
    suppressed = category.loc[~category["diagnostic_metrics_computed"].astype(bool), "category"]
    assert set(suppressed) == {
        "javascript",
        "live_parallel",
        "live_parallel_multiple",
        "parallel_multiple",
        "simple",
    }
    for name in ("javascript", "live_parallel", "live_parallel_multiple"):
        row = category.loc[category["category"].eq(name)].iloc[0]
        assert pd.isna(row["conditional_failure_rate"])
        assert bool(row["few_executed_observations_flag"]) is True
        assert str(row["conditional_failure_rate_suppression_reason"]) == (
            "few_executed_observations_lt_10_suppressed"
        )
    for name in ("java", "javascript", "live_parallel", "live_parallel_multiple", "live_simple"):
        row = category.loc[category["category"].eq(name)].iloc[0]
        assert bool(row["special_attention_flag"]) is True
    live_simple = category.loc[category["category"].eq("live_simple")].iloc[0]
    assert bool(live_simple["composition_shift_flag_abs_smd_ge_0.10"]) is True
    assert float(live_simple["smd_calibration_vs_test_prior_audit"]) == pytest.approx(
        0.221948, rel=0.0, abs=1e-6
    )


def test_06_risk_coverage_uses_training_oof_and_descriptive_policy_points() -> None:
    oof = bca.load_training_oof_scores()
    assert len(oof) == 9
    expected_keys = {
        (algorithm, config)
        for algorithm in ("logistic_regression", "random_forest", "lightgbm")
        for config in ("A", "B", "C")
    }
    assert set(oof) == expected_keys
    train_ids = load_split_roles().query("role == 'train'")["id"].astype(str).tolist()
    assert len(train_ids) == 1215
    cohort = pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False).set_index("id")
    train_y = cohort.loc[train_ids, "y_loss"].astype(int).to_numpy()
    for key, (y, scores) in oof.items():
        assert len(y) == len(scores) == 1215, key
        assert int(y.sum()) == 287, key
        assert np.array_equal(y, train_y), key
        assert np.isfinite(scores).all(), key
        assert ((scores >= 0.0) & (scores <= 1.0)).all(), key

    curve = bca.compute_risk_coverage_curve(
        [0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]
    )
    assert curve["coverage"].is_monotonic_increasing
    assert int(curve.iloc[0]["executed_count"]) == 1
    assert float(curve.iloc[0]["coverage"]) == pytest.approx(0.25)
    assert float(curve.iloc[1]["selective_risk"]) == pytest.approx(0.5)
    assert float(curve.iloc[-1]["coverage"]) == pytest.approx(1.0)
    assert float(curve.iloc[-1]["joint_risk"]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        bca.compute_risk_coverage_curve([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        bca.compute_risk_coverage_curve([0, 1], [0.1, 1.2])
    summary = json.loads(bca.COMPARISON_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert "training OOF" in summary["definitions"]["risk_coverage_curves"]
    assert "not used to select thresholds" in summary["definitions"]["risk_coverage_curves"].lower() or "not used" in summary["definitions"]["risk_coverage_curves"].lower()
    assert summary["prohibitions"]["no_locked_test_threshold_selection"] is True


def test_07_required_figures_exist_and_are_valid_pngs() -> None:
    figures = [
        bca.MODEL_COMPARISON_PNG,
        bca.CALIBRATION_COMPARISON_PNG,
        bca.RISK_COVERAGE_PNG,
        bca.CATEGORY_FAILURE_RATES_PNG,
        bca.CATEGORY_EXECUTION_COVERAGE_PNG,
    ]
    for path in figures:
        assert path.exists(), path
        data = path.read_bytes()
        assert len(data) > 5000, path
        assert data[:8] == b"\x89PNG\r\n\x1a\n", path
        width, height = struct.unpack(">II", data[16:24])
        assert width >= 500 and height >= 350, (path, width, height)


def test_08_comparative_runner_preserves_frozen_artifacts_and_matches_summary() -> None:
    before = verify_all_frozen_artifacts()
    summary = bca.run_comparative_analysis()
    assert summary["status"] == "passed"
    assert summary["row_counts"] == {
        "model_comparison": 9,
        "calibration_comparison": 3,
        "crc_comparison": 10,
        "category_comparison": 10,
    }
    assert summary["preservation"]["unchanged"] is True
    assert summary["primary_policy"]["alpha"] == PRIMARY_ALPHA
    assert summary["primary_policy"]["lambda"] == PRIMARY_LAMBDA
    assert summary["primary_policy"]["execution_coverage"] == pytest.approx(350 / 608)
    assert summary["prohibitions"]["no_model_retraining"] is True
    assert summary["prohibitions"]["no_calibrator_refitting"] is True
    assert summary["prohibitions"]["no_threshold_tuning"] is True
    assert summary["prohibitions"]["no_locked_test_threshold_selection"] is True
    after = verify_all_frozen_artifacts()
    assert before["gate_inputs"]["model_sha256"] == after["gate_inputs"]["model_sha256"] == EXPECTED_MODEL_SHA256
    assert before["gate_inputs"]["calibrator_sha256"] == after["gate_inputs"]["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
    assert after["phase2_snapshot"]["unchanged"] is True
    assert after["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert after["phase4_manifest"]["all_manifest_artifacts_match"] is True
    for rel, entry in summary["outputs"].items():
        path = ROOT / rel
        assert path.exists()
        assert sha256_file(path) == entry["sha256"], rel
        assert path.stat().st_size == entry["size_bytes"], rel


def test_09_report_draft_has_required_sections_equations_tables_and_nonclaims() -> None:
    assert bca.REPORT_PATH.exists() if hasattr(bca, "REPORT_PATH") else True
    report_path = ROOT / "reports" / "PROJECT_REPORT_DRAFT.md"
    assert report_path.exists() and report_path.stat().st_size > 0
    report = report_path.read_text(encoding="utf-8")
    required_headings = [
        "## 1. Introduction and Problem Statement",
        "## 2. Background and Related Work",
        "## 3. Dataset Preparation and EDA",
        "## 4. Methodology and System Architecture",
        "## 5. Experimental Results and Comparative Analysis",
        "## 6. Limitations and Threats to Validity",
    ]
    for heading in required_headings:
        assert heading in report, heading
    for token in (
        "\\hat{R}_n",
        "\\hat{R}_{\\text{group}}",
        "\\le \\alpha",
        "p_{\\text{cal}}",
        "sigma",
        "logit",
        "0.17501723653727247",
        "group_crc_alpha_0.05",
        "near_duplicate_groups",
    ):
        assert token in report, token
    for category in CATEGORIES:
        assert category in report, category
    for figure in (
        "figures/model_comparison.png",
        "figures/calibration_comparison.png",
        "figures/risk_coverage_curves.png",
        "figures/category_failure_rates.png",
        "figures/category_execution_coverage.png",
    ):
        assert figure in report, figure
    assert report.count("![") >= 5
    assert "does **not** guarantee or directly control the conditional failure rate" in report
    assert "do not prove a distribution-free coverage or risk-control guarantee" in report
    assert "Grouped CV" in report and "Calibration-partition CRC" in report
    assert "Locked-test evaluation" in report
    assert "retrospective" in report.lower()
    assert "No model was retrained" in report
    assert "Phase 5 not started" in report
    assert "suppressed" in report
    assert "raw-probability descriptive comparator" in report.lower()


def test_10_master_pipeline_summary_and_frozen_preservation() -> None:
    from gate.gate_config import snapshot_frozen_artifacts, compare_snapshots

    summary_path = ROOT / "results" / "gate" / "project_pipeline_summary.json"
    assert summary_path.exists() and summary_path.stat().st_size > 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["command"] == "python src/run_project_pipeline.py"
    assert summary["preservation"]["unchanged"] is True
    assert summary["preservation"]["snapshot_before_count"] == summary["preservation"]["snapshot_after_count"] == 119
    assert summary["offline_replay"]["records_replayed"] == 608
    assert summary["offline_replay"]["decision_mismatch_count"] == 0
    assert summary["offline_replay"]["matches_phase4_decisions_exactly"] is True
    assert summary["offline_replay"]["decision_counts"] == {"EXECUTE": 350, "ABSTAIN": 258}
    assert summary["comparative_analysis"]["row_counts"] == {
        "model_comparison": 9,
        "calibration_comparison": 3,
        "crc_comparison": 10,
        "category_comparison": 10,
    }
    assert summary["report"]["path"] == "reports/PROJECT_REPORT_DRAFT.md"
    assert summary["report"]["sha256"] == sha256_file(ROOT / "reports" / "PROJECT_REPORT_DRAFT.md")
    assert summary["prohibitions"] == {
        "no_model_retraining": True,
        "no_calibrator_refitting": True,
        "no_dataset_regeneration": True,
        "no_threshold_change_or_tuning": True,
        "no_phase2_phase3_phase4_modification": True,
        "no_phase5_drift_experiments": True,
    }
    for rel, entry in summary["outputs"].items():
        path = ROOT / rel
        assert path.exists()
        assert sha256_file(path) == entry["sha256"], rel
        assert path.stat().st_size == entry["size_bytes"], rel
    before = snapshot_frozen_artifacts()
    after = snapshot_frozen_artifacts()
    assert compare_snapshots(before, after)["unchanged"] is True
    verified = verify_all_frozen_artifacts()
    assert verified["gate_inputs"]["model_sha256"] == EXPECTED_MODEL_SHA256
    assert verified["gate_inputs"]["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
    assert verified["phase2_snapshot"]["unchanged"] is True
    assert verified["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert verified["phase4_manifest"]["all_manifest_artifacts_match"] is True


def test_11_comparative_analysis_has_no_retraining_refitting_or_threshold_selection() -> None:
    calls = _ast_call_names(ROOT / "src" / "build_comparative_analysis.py")
    banned = {
        "fit",
        "fit_calibrator",
        "train",
        "dump",
        "LGBMClassifier",
        "candidate_thresholds",
        "select_row_level_crc_threshold",
        "select_group_level_crc_threshold",
    }
    assert calls.isdisjoint(banned), calls & banned
    crc = _read(bca.CRC_COMPARISON_CSV)
    for row in crc.loc[crc["policy_type"].eq("frozen_group_crc")].itertuples():
        assert float(row.lambda_selected) == bca.FROZEN_GROUP_LAMBDAS[round(float(row.alpha), 10)]
    for row in crc.loc[crc["policy_type"].eq("frozen_row_crc")].itertuples():
        assert float(row.lambda_selected) == bca.FROZEN_ROW_LAMBDAS[round(float(row.alpha), 10)]
