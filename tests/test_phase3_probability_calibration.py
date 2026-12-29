"""Tests for Phase 3 pre-flight audit and probability calibration.

Covers frozen-input/model verification, safe label access (test labels never
loaded), exact reuse of shared grouped folds, metric/ECE correctness, stable
Platt scaling and isotonic calibration, training-only grouped CV selection,
frozen calibrator metadata/reload, label-free calibration/test outputs, group
exchangeability audit, unresolved adjudication audit, readiness report, and
artifact preservation. No locked-test labels or test performance are ever
computed.
"""
from __future__ import annotations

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

from phase3_common import (  # noqa: E402
    CALIBRATION_PARTITION_GROUPS,
    CALIBRATION_PARTITION_ROWS,
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256,
    EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_LIGHTGBM_C_OOF_SHA256,
    EXPECTED_SPLIT_METADATA_SHA256,
    EXPECTED_SPLIT_SHA256,
    FEATURE_CONFIG_C,
    GROUP_AUDIT_JSON,
    GROUP_COLUMN,
    LIGHTGBM_CALIBRATION_PREDICTIONS_CSV,
    LIGHTGBM_C_MODEL,
    LIGHTGBM_FOLD_ASSIGNMENTS_CSV,
    LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV,
    LIGHTGBM_OOF_CSV,
    MULTI_GROUP_CSV,
    PHASE2_SNAPSHOT_JSON,
    PREFLIGHT_AUDIT_JSON,
    READINESS_REPORT,
    TARGET_COLUMN,
    assert_no_label_columns,
    compare_snapshots,
    load_cohort_metadata,
    load_partition_labels_safe,
    load_split_roles,
    read_json,
    sha256_file,
    snapshot_phase2_artifacts,
    verify_frozen_hashes,
)
from phase3_probability_calibration import (  # noqa: E402
    CALIBRATED_CALIBRATION_PREDICTIONS_CSV,
    CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV,
    CALIBRATION_CV_FOLD_METRICS_CSV,
    CALIBRATION_CV_FOLDS_CSV,
    CALIBRATION_CV_PREDICTIONS_CSV,
    CALIBRATION_METHOD_COMPARISON_CSV,
    CALIBRATION_RELIABILITY_CURVES_CSV,
    CALIBRATOR_METADATA_JSON,
    ISOTONIC_CALIBRATOR_MODEL,
    PLATT_CALIBRATOR_MODEL,
    RAW_CALIBRATION_PREDICTIONS_CSV,
    RAW_CALIBRATOR_MODEL,
    RAW_LOCKED_TEST_PREDICTIONS_CSV,
    SELECTED_CALIBRATOR_MODEL,
    IsotonicCalibrator,
    RawCalibrator,
    StablePlattCalibrator,
    apply_calibrator,
    brier_score,
    build_group_exchangeability_audit,
    calibration_metrics,
    cross_validate_calibration_methods,
    expected_calibration_error,
    fit_calibrator,
    load_training_oof_for_calibration,
    log_loss_score,
    reliability_bins,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def metadata() -> dict[str, Any]:
    return _read_json(CALIBRATOR_METADATA_JSON)


@pytest.fixture(scope="module")
def comparison() -> pd.DataFrame:
    return pd.read_csv(CALIBRATION_METHOD_COMPARISON_CSV)


@pytest.fixture(scope="module")
def calibration_frame() -> pd.DataFrame:
    """Calibration partition frame using safe labels only (no test labels)."""
    split = load_split_roles()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    labels = load_partition_labels_safe("calibration")
    raw = pd.read_csv(
        LIGHTGBM_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    raw_c = raw[raw["config"].eq("C")].reset_index(drop=True)
    calibrated = pd.read_csv(
        CALIBRATED_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    meta = load_cohort_metadata().set_index("id").loc[cal_ids].reset_index()
    assert raw_c["id"].tolist() == cal_ids
    assert calibrated["id"].tolist() == cal_ids
    frame = pd.DataFrame(
        {
            "id": cal_ids,
            "raw_probability": raw_c["raw_probability"].to_numpy(dtype=float),
            "calibrated_probability": calibrated["calibrated_probability"].to_numpy(
                dtype=float
            ),
        }
    )
    frame[GROUP_COLUMN] = meta[GROUP_COLUMN].astype(str).to_numpy()
    frame["category_short"] = meta["category_short"].astype(str).to_numpy()
    frame[TARGET_COLUMN] = frame["id"].map(labels).astype(int)
    return frame


# ---------------------------------------------------------------------------
# 1. Pre-flight, frozen inputs, model and feature verification
# ---------------------------------------------------------------------------
def test_preflight_and_frozen_inputs_and_model_verification() -> None:
    hashes = verify_frozen_hashes()
    assert hashes["dataset_sha256"] == EXPECTED_DATASET_SHA256
    assert hashes["split_sha256"] == EXPECTED_SPLIT_SHA256
    assert hashes["split_metadata_sha256"] == EXPECTED_SPLIT_METADATA_SHA256
    assert hashes["fold_assignments_sha256"] == EXPECTED_FOLD_ASSIGNMENTS_SHA256

    assert sha256_file(LIGHTGBM_C_MODEL) == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    assert sha256_file(LIGHTGBM_OOF_CSV) == EXPECTED_LIGHTGBM_C_OOF_SHA256
    assert (
        sha256_file(LIGHTGBM_CALIBRATION_PREDICTIONS_CSV)
        == EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256
    )
    assert (
        sha256_file(LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV)
        == EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256
    )

    preflight = _read_json(PREFLIGHT_AUDIT_JSON)
    assert preflight["all_checks_passed"] is True
    assert preflight["test_labels_loaded_in_preflight"] is False
    assert preflight["test_performance_computed"] is False
    assert preflight["selected_model"]["retrained_in_phase3"] is False
    assert preflight["selected_model"]["sha256"] == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    assert preflight["selected_model"]["loads_successfully"] is True
    assert preflight["selected_model"]["estimator_class"] == "LGBMClassifier"
    assert preflight["feature_configuration_C"]["exact_match_all_sources"] is True
    assert preflight["feature_configuration_C"]["n_features"] == len(FEATURE_CONFIG_C)
    assert (
        preflight["feature_configuration_C"]["model_metadata_features"]
        == list(FEATURE_CONFIG_C)
    )
    assert preflight["predictions"]["oof_training"]["rows_config_C"] == 1215
    assert preflight["predictions"]["oof_training"]["actual_labels_present"] is True
    assert (
        preflight["predictions"]["oof_training"]["labels_match_training_partition"]
        is True
    )
    assert (
        preflight["predictions"]["oof_training"]["fold_ids_match_shared_folds"]
        is True
    )
    assert preflight["predictions"]["calibration"]["rows_config_C"] == 608
    assert preflight["predictions"]["calibration"]["label_columns_present"] is False
    assert (
        preflight["predictions"]["calibration"]["ids_align_partition_exactly"]
        is True
    )
    assert preflight["predictions"]["locked_test"]["rows_config_C"] == 608
    assert preflight["predictions"]["locked_test"]["label_columns_present"] is False
    assert (
        preflight["predictions"]["locked_test"]["ids_align_partition_exactly"] is True
    )
    assert preflight["predictions"]["locked_test"]["test_labels_loaded"] is False
    assert preflight["phase2_artifact_snapshot"]["n_files"] > 0


# ---------------------------------------------------------------------------
# 2. Safe label access and label-free calibration/test predictions
# ---------------------------------------------------------------------------
def test_safe_label_loader_never_exposes_test_labels() -> None:
    with pytest.raises(ValueError, match="test labels"):
        load_partition_labels_safe("test")
    with pytest.raises(ValueError):
        load_partition_labels_safe("validation")

    train = load_partition_labels_safe("train")
    calibration = load_partition_labels_safe("calibration")
    assert len(train) == 1215
    assert sum(train.values()) == 287
    assert len(calibration) == 608
    assert sum(calibration.values()) == 158
    assert set(calibration.values()) == {0, 1}

    split = load_split_roles()
    assert split["role"].value_counts().to_dict() == {
        "train": 1215,
        "calibration": 608,
        "test": 608,
    }


def test_prediction_files_are_label_free_and_ids_align() -> None:
    split = load_split_roles()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    test_ids = split.loc[split["role"].eq("test"), "id"].tolist()

    raw_cal = pd.read_csv(
        RAW_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    cal_cal = pd.read_csv(
        CALIBRATED_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    raw_test = pd.read_csv(
        RAW_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    cal_test = pd.read_csv(
        CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    for name, frame in (
        ("raw calibration", raw_cal),
        ("calibrated calibration", cal_cal),
        ("raw locked test", raw_test),
        ("calibrated locked test", cal_test),
    ):
        assert_no_label_columns(frame.columns, context=name)
    assert list(raw_cal.columns) == ["id", "raw_probability"]
    assert list(cal_cal.columns) == [
        "id",
        "raw_probability",
        "calibrated_probability",
        "calibrator_method",
    ]
    assert list(raw_test.columns) == ["id", "raw_probability"]
    assert list(cal_test.columns) == [
        "id",
        "raw_probability",
        "calibrated_probability",
        "calibrator_method",
    ]
    assert raw_cal["id"].tolist() == cal_ids
    assert cal_cal["id"].tolist() == cal_ids
    assert raw_test["id"].tolist() == test_ids
    assert cal_test["id"].tolist() == test_ids
    for frame in (raw_cal, cal_cal, raw_test, cal_test):
        prob = frame.select_dtypes(include=["float"]).to_numpy(dtype=float)
        assert np.isfinite(prob).all()
        assert ((prob >= 0.0) & (prob <= 1.0)).all()
    assert cal_cal["calibrator_method"].eq("platt").all()
    assert cal_test["calibrator_method"].eq("platt").all()


# ---------------------------------------------------------------------------
# 3. Grouped calibration CV reuses exact shared folds
# ---------------------------------------------------------------------------
def test_grouped_calibration_cv_reuses_exact_shared_folds_without_overlap() -> None:
    frame, folds = load_training_oof_for_calibration()
    assert len(frame) == 1215
    assert frame["id"].is_unique
    assert frame[TARGET_COLUMN].sum() == 287
    assert frame["fold_id"].nunique() == 5
    assert set(frame["fold_id"].unique()) == {0, 1, 2, 3, 4}

    phase2_folds = pd.read_csv(LIGHTGBM_FOLD_ASSIGNMENTS_CSV, dtype={"id": str})
    assert frame["id"].tolist() == phase2_folds["id"].tolist()
    assert frame["fold_id"].astype(int).tolist() == phase2_folds["fold"].tolist()
    assert (
        frame[GROUP_COLUMN].astype(str).tolist()
        == phase2_folds[GROUP_COLUMN].astype(str).tolist()
    )

    saved_folds = pd.read_csv(CALIBRATION_CV_FOLDS_CSV, dtype={"id": str})
    assert saved_folds["id"].tolist() == frame["id"].tolist()
    assert saved_folds["fold"].astype(int).tolist() == frame["fold_id"].tolist()
    assert saved_folds[TARGET_COLUMN].astype(int).tolist() == frame[
        TARGET_COLUMN
    ].tolist()

    fold_groups = frame.groupby("fold_id")[GROUP_COLUMN].apply(set)
    for fold_id in range(5):
        train_groups = set().union(
            *(fold_groups[f] for f in range(5) if f != fold_id)
        )
        assert fold_groups[fold_id].isdisjoint(train_groups)
        fold_slice = frame[frame["fold_id"].eq(fold_id)]
        assert len(fold_slice) == [243, 244, 242, 243, 243][fold_id]
        assert int(fold_slice[TARGET_COLUMN].sum()) == [57, 58, 57, 58, 57][fold_id]
        assert set(fold_slice[TARGET_COLUMN].unique()) == {0, 1}


# ---------------------------------------------------------------------------
# 4. Metrics and ECE binning correctness
# ---------------------------------------------------------------------------
def test_metric_implementations_and_reliability_binning() -> None:
    y = [0, 1]
    p = [0.2, 0.8]
    assert math.isclose(brier_score(y, p), 0.04, rel_tol=0, abs_tol=1e-15)
    expected_ll = -(math.log(0.8) + math.log(0.8)) / 2.0
    assert math.isclose(log_loss_score(y, p), expected_ll, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(
        expected_calibration_error(y, p), 0.2, rel_tol=0, abs_tol=1e-15
    )
    # Exact 0/1 probabilities are clipped only for log loss stability.
    ll_extreme = log_loss_score([0, 1], [0.0, 1.0])
    assert math.isfinite(ll_extreme)

    bins = reliability_bins([0, 1], [0.2, 0.8], n_bins=10)
    assert len(bins) == 10
    assert bins["n"].sum() == 2
    assert math.isclose(bins["fraction"].sum(), 1.0)
    assert bins.loc[2, "n"] == 1
    assert bins.loc[8, "n"] == 1
    assert math.isclose(bins.loc[2, "observed_failure_rate"], 0.0)
    assert math.isclose(bins.loc[8, "observed_failure_rate"], 1.0)
    assert math.isclose(bins.loc[2, "calibration_gap"], -0.2)
    assert math.isclose(bins.loc[8, "calibration_gap"], 0.2)
    assert math.isclose(bins["ece_contribution"].sum(), 0.2)

    # The final bin is closed on the right for probability exactly 1.0.
    edge_bins = reliability_bins([1], [1.0], n_bins=10)
    assert edge_bins.loc[9, "n"] == 1
    assert math.isclose(edge_bins.loc[9, "mean_predicted_probability"], 1.0)
    # Empty bins mark metrics as NaN and contribute zero ECE.
    empty = edge_bins[edge_bins["n"].eq(0)]
    assert empty["mean_predicted_probability"].isna().all()
    assert (empty["ece_contribution"] == 0.0).all()

    with pytest.raises(ValueError):
        brier_score([0, 1], [0.2])


# ---------------------------------------------------------------------------
# 5. Calibrator numerical stability and monotonicity
# ---------------------------------------------------------------------------
def test_platt_calibrator_is_stable_on_extreme_scores_and_monotone() -> None:
    raw = np.array([0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    calibrator = fit_calibrator("platt", raw, y)
    assert isinstance(calibrator, StablePlattCalibrator)
    grid = np.linspace(0.0, 1.0, 101)
    pred = apply_calibrator(calibrator, grid)
    assert pred.shape == (101,)
    assert np.isfinite(pred).all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all()
    assert (np.diff(pred) >= -1e-15).all()
    summary = calibrator.fitted_summary()
    assert summary["eps"] == 1e-6
    assert summary["n_fit_rows"] == len(raw)
    assert math.isfinite(summary["coefficient"])
    assert math.isfinite(summary["intercept"])
    with pytest.raises(ValueError):
        fit_calibrator("platt", raw, np.zeros_like(y))

    raw_calibrator = fit_calibrator("raw", raw, y)
    assert isinstance(raw_calibrator, RawCalibrator)
    np.testing.assert_allclose(apply_calibrator(raw_calibrator, grid), grid, atol=1e-15)


# ---------------------------------------------------------------------------
# 6. Isotonic calibration monotonicity and bounded output
# ---------------------------------------------------------------------------
def test_isotonic_calibrator_is_monotone_bounded_and_clips_extrapolation() -> None:
    raw = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    calibrator = fit_calibrator("isotonic", raw, y)
    assert isinstance(calibrator, IsotonicCalibrator)
    grid = np.linspace(0.0, 1.0, 201)
    pred = apply_calibrator(calibrator, grid)
    assert np.isfinite(pred).all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all()
    assert (np.diff(pred) >= -1e-15).all()
    summary = calibrator.fitted_summary()
    assert summary["out_of_bounds"] == "clip"
    assert summary["increasing"] is True
    assert summary["n_fit_rows"] == len(raw)
    # Inputs outside the fitted score range but still valid probabilities are
    # clipped by IsotonicRegression out_of_bounds="clip" and stay bounded.
    boundary = apply_calibrator(calibrator, np.array([0.0, 0.01, 0.99, 1.0]))
    assert np.isfinite(boundary).all()
    assert ((boundary >= 0.0) & (boundary <= 1.0)).all()
    # Non-probability inputs are rejected at the calibrator API.
    with pytest.raises(ValueError):
        calibrator.predict(np.array([-1.0, 2.0]))


# ---------------------------------------------------------------------------
# 7. Grouped CV selection uses only training folds and selects Platt
# ---------------------------------------------------------------------------
def test_cross_validation_selection_uses_training_folds_only(
    comparison: pd.DataFrame, metadata: dict[str, Any]
) -> None:
    frame, _ = load_training_oof_for_calibration()
    cv_preds, fold_metrics, computed = cross_validate_calibration_methods(frame)

    assert len(cv_preds) == 3 * 1215
    assert set(cv_preds["method"]) == {"raw", "platt", "isotonic"}
    assert np.isfinite(cv_preds["calibrated_probability"]).all()
    assert len(fold_metrics) == 15
    assert set(fold_metrics["fold_id"]) == {0, 1, 2, 3, 4}
    assert (fold_metrics.groupby("method")["n"].sum() == 1215).all()

    # Artifact comparison equals fresh computation and obeys the pre-specified
    # lexicographic selection rule (Brier, log loss, ECE, fixed method order).
    merged = comparison.merge(computed, on="method", suffixes=("_saved", "_new"))
    assert len(merged) == 3
    for column in (
        "cv_pooled_brier_score",
        "cv_pooled_log_loss",
        "cv_pooled_ece",
        "cv_fold_mean_brier_score",
        "cv_fold_mean_log_loss",
        "cv_fold_mean_ece",
    ):
        np.testing.assert_allclose(
            merged[f"{column}_saved"], merged[f"{column}_new"], rtol=0, atol=1e-12
        )
    assert comparison["selected"].sum() == 1
    assert comparison.loc[comparison["selected"], "method"].iloc[0] == "platt"
    assert comparison["rank_by_selection_rule"].tolist() == [1, 2, 3]
    assert comparison["cv_pooled_brier_score"].is_monotonic_increasing
    assert metadata["selected_method"] == "platt"

    # Validation-fold labels must not influence predictions for that fold:
    # alter labels only in fold 0 and verify fold 0 predictions are identical
    # for every method (fold-0 calibrators are fit only on folds 1-4).
    mutated = frame.copy()
    fold0 = mutated["fold_id"].eq(0)
    mutated.loc[fold0, TARGET_COLUMN] = 1 - mutated.loc[fold0, TARGET_COLUMN]
    mutated_preds, _, _ = cross_validate_calibration_methods(mutated)
    for method in ("raw", "platt", "isotonic"):
        orig_fold0 = cv_preds[
            cv_preds["method"].eq(method) & cv_preds["fold_id"].eq(0)
        ]
        mut_fold0 = mutated_preds[
            mutated_preds["method"].eq(method) & mutated_preds["fold_id"].eq(0)
        ]
        np.testing.assert_allclose(
            orig_fold0["calibrated_probability"].to_numpy(dtype=float),
            mut_fold0["calibrated_probability"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-15,
        )


def test_reliability_curves_and_fold_metric_aggregates(
    comparison: pd.DataFrame,
) -> None:
    curves = pd.read_csv(
        CALIBRATION_RELIABILITY_CURVES_CSV, float_precision="round_trip"
    )
    fold_metrics = pd.read_csv(
        CALIBRATION_CV_FOLD_METRICS_CSV, float_precision="round_trip"
    )
    cv_preds = pd.read_csv(
        CALIBRATION_CV_PREDICTIONS_CSV, float_precision="round_trip"
    )

    assert set(curves["method"]) == {"raw", "platt", "isotonic"}
    assert len(curves) == 30
    for method in ("raw", "platt", "isotonic"):
        sub = curves[curves["method"].eq(method)]
        assert len(sub) == 10
        assert int(sub["n"].sum()) == 1215
        assert math.isclose(float(sub["fraction"].sum()), 1.0, abs_tol=1e-12)
        row = comparison[comparison["method"].eq(method)].iloc[0]
        assert math.isclose(
            float(sub["ece_contribution"].sum()),
            float(row["cv_pooled_ece"]),
            abs_tol=1e-12,
        )
        nonempty = sub[sub["n"] > 0]
        expected_gap = (
            nonempty["observed_failure_rate"] - nonempty["mean_predicted_probability"]
        ).abs()
        np.testing.assert_allclose(
            nonempty["abs_calibration_gap"].to_numpy(dtype=float),
            expected_gap.to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        )
        assert (sub["bin_lower"].to_numpy()[0] == 0.0)
        assert (sub["bin_upper"].to_numpy()[-1] == 1.0)

        fold_sub = fold_metrics[fold_metrics["method"].eq(method)]
        assert len(fold_sub) == 5
        assert math.isclose(
            float(fold_sub["brier_score"].mean()),
            float(row["cv_fold_mean_brier_score"]),
            abs_tol=1e-12,
        )
        assert math.isclose(
            float(fold_sub["brier_score"].std(ddof=1)),
            float(row["cv_fold_std_brier_score"]),
            abs_tol=1e-12,
        )
        assert math.isclose(
            float(fold_sub["log_loss"].mean()),
            float(row["cv_fold_mean_log_loss"]),
            abs_tol=1e-12,
        )
        assert math.isclose(
            float(fold_sub["ece"].mean()),
            float(row["cv_fold_mean_ece"]),
            abs_tol=1e-12,
        )
        # Fold metrics match the saved OOF CV predictions.
        method_preds = cv_preds[cv_preds["method"].eq(method)]
        for fold_id in range(5):
            pred_slice = method_preds[method_preds["fold_id"].eq(fold_id)]
            recomputed = calibration_metrics(
                pred_slice[TARGET_COLUMN].to_numpy(dtype=int),
                pred_slice["calibrated_probability"].to_numpy(dtype=float),
            )
            metric_row = fold_sub[fold_sub["fold_id"].eq(fold_id)].iloc[0]
            for key in ("brier_score", "log_loss", "ece"):
                assert math.isclose(
                    float(metric_row[key]), recomputed[key], abs_tol=1e-12
                )


# ---------------------------------------------------------------------------
# 8. Frozen selected calibrator metadata and deterministic reload
# ---------------------------------------------------------------------------
def test_selected_calibrator_metadata_and_reload_reproducibility(
    metadata: dict[str, Any],
) -> None:
    assert metadata["selected_method"] == "platt"
    assert metadata["selected_method_display"] == "Platt Scaling"
    training = metadata["training_data"]
    assert training["n_rows"] == 1215
    assert training["n_positive"] == 287
    assert training["n_negative"] == 928
    assert training["calibration_labels_used_for_fitting_or_selection"] is False
    assert training["test_labels_used_for_fitting_or_selection"] is False
    cv = metadata["internal_grouped_cv"]
    assert cv["n_folds"] == 5
    assert cv["group_key"] == GROUP_COLUMN
    assert cv["ece_binning"]["n_bins"] == 10
    assert cv["ece_binning"]["type"] == "equal_width"
    assert len(cv["comparison"]) == 3
    assert metadata["no_calibration_or_test_label_leakage"] is True

    selected = metadata["selected_calibrator"]
    assert selected["frozen"] is True
    assert selected["class"] == "StablePlattCalibrator"
    assert selected["model_path"] == "models/phase3/selected_calibrator.joblib"
    assert sha256_file(SELECTED_CALIBRATOR_MODEL) == selected["model_sha256"]
    params = selected["fitted_parameters"]
    assert params["n_fit_rows"] == 1215
    assert params["n_fit_positive"] == 287
    assert params["C"] == 1.0
    assert params["eps"] == 1e-6
    assert "logit" in params["input_transform"]
    assert math.isclose(params["coefficient"], 0.9580771180610369, abs_tol=1e-10)
    assert math.isclose(params["intercept"], -0.9690575522028142, abs_tol=1e-10)

    for path, expected in (
        (RAW_CALIBRATOR_MODEL, "raw"),
        (PLATT_CALIBRATOR_MODEL, "platt"),
        (ISOTONIC_CALIBRATOR_MODEL, "isotonic"),
    ):
        assert path.exists()
        entry = metadata["candidate_calibrator_models"][expected]
        assert sha256_file(path) == entry["sha256"]
        assert entry["selected"] == (expected == "platt")
        assert entry["fitted_parameters"]["n_fit_rows"] == 1215

    loaded = joblib.load(SELECTED_CALIBRATOR_MODEL)
    assert isinstance(loaded, StablePlattCalibrator)
    raw_cal = pd.read_csv(
        RAW_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    cal_cal = pd.read_csv(
        CALIBRATED_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    raw_test = pd.read_csv(
        RAW_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    cal_test = pd.read_csv(
        CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    np.testing.assert_allclose(
        apply_calibrator(loaded, raw_cal["raw_probability"]),
        cal_cal["calibrated_probability"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        apply_calibrator(loaded, raw_test["raw_probability"]),
        cal_test["calibrated_probability"],
        rtol=0,
        atol=1e-12,
    )
    app = metadata["application"]
    assert app["calibration"]["n_rows"] == 608
    assert app["calibration"]["labels_in_output_files"] is False
    assert app["calibration"]["calibration_labels_loaded_for_application"] is False
    assert (
        sha256_file(CALIBRATED_CALIBRATION_PREDICTIONS_CSV)
        == app["calibration"]["calibrated_output_sha256"]
    )
    assert app["locked_test"]["n_rows"] == 608
    assert app["locked_test"]["labels_in_output_files"] is False
    assert app["locked_test"]["test_labels_loaded_for_application"] is False
    assert app["locked_test"]["test_performance_computed"] is False
    assert (
        sha256_file(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV)
        == app["locked_test"]["calibrated_output_sha256"]
    )
    for key in _all_keys(metadata):
        assert not any(
            token in key.lower()
            for token in (
                "test_brier",
                "test_log_loss",
                "test_ece",
                "test_roc",
                "test_ap",
                "test_precision",
                "test_recall",
                "test_f1",
            )
        )


def _all_keys(payload: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.append(str(key))
            keys.extend(_all_keys(value))
    elif isinstance(payload, list):
        for item in payload:
            keys.extend(_all_keys(item))
    return keys


# ---------------------------------------------------------------------------
# 9. Group-level exchangeability audit and readiness report
# ---------------------------------------------------------------------------
def test_group_exchangeability_audit_counts_and_variation(
    calibration_frame: pd.DataFrame,
) -> None:
    audit = _read_json(GROUP_AUDIT_JSON)
    assert audit["partition"] == "calibration"
    assert audit["group_key"] == GROUP_COLUMN
    assert audit["n_rows"] == CALIBRATION_PARTITION_ROWS == 608
    assert audit["n_unique_groups"] == CALIBRATION_PARTITION_GROUPS == 573
    assert audit["n_singleton_groups"] == 541
    assert audit["n_multi_member_groups"] == 32
    assert audit["n_rows_in_multi_member_groups"] == 67
    assert audit["max_group_size"] == 3
    assert audit["group_size_distribution"] == {"1": 541, "2": 29, "3": 3}
    assert audit["n_groups_with_mixed_y_loss_labels"] == 5
    assert len(audit["mixed_label_group_ids"]) == 5
    assert audit["calibrated_scores_included"] is True
    assert audit["score_and_loss_vary_within_groups"] is True
    raw_multi = audit["within_group_raw_score_range"]["multi_member_groups"]
    cal_multi = audit["within_group_calibrated_score_range"]["multi_member_groups"]
    assert raw_multi["n"] == 32 and raw_multi["n_gt_0"] == 32
    assert cal_multi["n"] == 32 and cal_multi["n_gt_0"] == 32
    assert math.isclose(raw_multi["median"], 0.08666824563823725, abs_tol=1e-10)
    assert math.isclose(raw_multi["max"], 0.4898772259886285, abs_tol=1e-10)
    assessment = audit["exchangeability_assessment"]
    assert assessment["row_level_exchangeability_established"] is False
    assert assessment["defensible_alternative_unit"] == "near_duplicate_groups"
    assert "group-level" in assessment["group_level_alternative"].lower()
    assert audit["within_group_loss_variation"]["n_groups_with_mixed_labels"] == 5

    multi = pd.read_csv(MULTI_GROUP_CSV)
    assert len(multi) == 32
    assert int(multi["n_rows"].sum()) == 67
    assert sorted(multi["n_rows"].tolist()) == [2] * 29 + [3] * 3
    assert multi["mixed_y_loss_labels"].sum() == 5
    # Independently recompute group counts from calibration frame.
    summary = pd.read_csv(ROOT / "results" / "phase3" / "calibration_group_summary.csv")
    assert len(summary) == 573
    assert summary["n_rows"].sum() == 608
    frame_groups = calibration_frame.groupby(GROUP_COLUMN)
    assert frame_groups.ngroups == 573
    manual_mixed = sum(
        1 for _, grp in frame_groups if grp[TARGET_COLUMN].nunique() > 1
    )
    assert manual_mixed == 5
    # Direct audit helper reproduces the computed-scale summary structure.
    rebuilt, rebuilt_summary = build_group_exchangeability_audit(
        calibration_frame, include_calibrated=True
    )
    assert rebuilt["n_rows"] == 608
    assert rebuilt["n_unique_groups"] == 573
    assert rebuilt["n_groups_with_mixed_y_loss_labels"] == 5
    assert len(rebuilt_summary) == 573


def test_readiness_report_and_unresolved_adjudication_audit() -> None:
    preflight = _read_json(PREFLIGHT_AUDIT_JSON)
    unresolved = preflight["unresolved_adjudications"]
    assert unresolved["n_queue_records"] == 13
    assert unresolved["n_unresolved_queue_records"] == 13
    assert unresolved["n_queue_records"] == len(unresolved["queue_ids"])
    assert unresolved["intersection_with_primary_cohort"] == []
    assert unresolved["intersection_with_locked_split"] == []
    assert unresolved["simple_363_in_primary_cohort"] is False
    assert unresolved["unresolved_intersect_primary_cohort"] is False
    assert unresolved["crc_results_provisional_due_to_label_intersection"] is False
    assert all(unresolved["human_decision_columns_all_blank"].values())

    assert READINESS_REPORT.exists()
    text = READINESS_REPORT.read_text(encoding="utf-8")
    for needle in (
        "Phase 3 Methodology Readiness and Pre-Flight Audit",
        "13",
        "0 intersections with the primary cohort",
        "not marked provisional",
        "Calibration rows: **608**",
        "Unique calibration groups",
        "**573**",
        "Groups with multiple observations: **32**",
        "mixed `y_loss` labels: **5**",
        "row_level_exchangeability_established = False",
        "group-level alternative",
        "Conditional failure rate among executed calls",
    ):
        assert needle in text
    # The readiness report must not present test metrics.
    for forbidden in ("test ROC-AUC:", "test AP:", "test Brier:", "test log loss:"):
        assert forbidden not in text


# ---------------------------------------------------------------------------
# 10. Phase 2 artifact preservation at calibration-writing time
# ---------------------------------------------------------------------------
def test_phase2_snapshot_is_preserved_and_current() -> None:
    snapshot = _read_json(PHASE2_SNAPSHOT_JSON)
    assert len(snapshot) > 0
    current = snapshot_phase2_artifacts()
    comparison = compare_snapshots(snapshot, current)
    assert comparison["unchanged"] is True
    assert comparison["missing"] == []
    assert comparison["added"] == []
    assert comparison["changed"] == []
    assert sha256_file(LIGHTGBM_C_MODEL) == EXPECTED_LIGHTGBM_C_MODEL_SHA256
    assert sha256_file(LIGHTGBM_OOF_CSV) == EXPECTED_LIGHTGBM_C_OOF_SHA256
    assert sha256_file(LIGHTGBM_FOLD_ASSIGNMENTS_CSV) == EXPECTED_FOLD_ASSIGNMENTS_SHA256
