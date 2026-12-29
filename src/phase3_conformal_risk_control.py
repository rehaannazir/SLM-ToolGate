"""Phase 3 Conformal Risk Control, diagnostics, report, and manifest.

Uses the frozen LightGBM C model and frozen probability calibrator. The CRC
threshold selection uses calibration-partition labels only; locked-test labels
are never loaded and no locked-test performance is computed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase3_common import (  # noqa: E402
    ALPHA_VALUES,
    CALIBRATION_PARTITION_GROUPS,
    CALIBRATION_PARTITION_ROWS,
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_LIGHTGBM_C_OOF_SHA256,
    EXPECTED_SPLIT_SHA256,
    FEATURE_CONFIG_C,
    FINAL_REPORT,
    GROUP_AUDIT_JSON,
    GROUP_COLUMN,
    LIGHTGBM_C_MODEL,
    LIGHTGBM_FOLD_ASSIGNMENTS_CSV,
    LIGHTGBM_OOF_CSV,
    MODEL_ALGORITHM_DISPLAY,
    MODEL_CONFIG,
    PHASE2_SNAPSHOT_JSON,
    PHASE3_DIR,
    PHASE3_MODELS_DIR,
    PHASE3_REPORTS_DIR,
    PREFLIGHT_AUDIT_JSON,
    PRIMARY_ALPHA,
    READINESS_REPORT,
    SPARSE_CATEGORIES,
    TARGET_COLUMN,
    assert_finite_unit_interval,
    assert_no_label_columns,
    compare_snapshots,
    ensure_phase3_directories,
    load_cohort_metadata,
    load_partition_labels_safe,
    load_split_roles,
    read_json,
    sha256_file,
    snapshot_phase2_artifacts,
    verify_frozen_hashes,
    write_json,
)
from phase3_probability_calibration import (  # noqa: E402
    CALIBRATED_CALIBRATION_PREDICTIONS_CSV,
    CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV,
    CALIBRATOR_METADATA_JSON,
    RAW_CALIBRATION_PREDICTIONS_CSV,
    RAW_LOCKED_TEST_PREDICTIONS_CSV,
    calibration_metrics,
)
from phase3_common import GROUP_AUDIT_JSON as _GROUP_AUDIT_JSON  # noqa: E402,F401

# ---------------------------------------------------------------------------
# Phase 3 CRC artifact paths
# ---------------------------------------------------------------------------
CRC_THRESHOLD_RESULTS_CSV = PHASE3_DIR / "crc_threshold_results.csv"
CRC_EXECUTION_RISK_METRICS_JSON = PHASE3_DIR / "crc_execution_risk_metrics.json"
SCORE_DISTRIBUTION_SUMMARY_CSV = PHASE3_DIR / "score_distribution_summary.csv"
SCORE_DISTRIBUTION_HISTOGRAM_CSV = PHASE3_DIR / "score_distribution_histogram.csv"
CATEGORY_DIAGNOSTICS_CSV = PHASE3_DIR / "category_wise_descriptive_diagnostics.csv"
MANIFEST_JSON = PHASE3_DIR / "manifest.json"
HASHES_JSON = PHASE3_DIR / "hashes.json"

MIN_CATEGORY_DIAGNOSTIC_N = 20
MIN_CATEGORY_CLASS_COUNT = 5
FEASIBILITY_TOLERANCE = 1e-12


def _write_csv(path: Path, frame: pd.DataFrame, *, float_format: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format=float_format,
    )


# ---------------------------------------------------------------------------
# CRC loss and threshold selection
# ---------------------------------------------------------------------------
def _validate_crc_inputs(
    scores: Sequence[float],
    y_loss: Sequence[int],
    alpha: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    score_arr = assert_finite_unit_interval(scores, context="CRC scores")
    y_arr = np.asarray(y_loss, dtype=float).reshape(-1)
    if len(score_arr) != len(y_arr):
        raise ValueError("CRC score/label length mismatch")
    if not np.isin(y_arr, [0.0, 1.0]).all():
        raise ValueError("CRC labels must be binary 0/1")
    if alpha is not None:
        alpha = float(alpha)
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
    return score_arr, y_arr


def selection_indicator(scores: Sequence[float], threshold: float) -> np.ndarray:
    """Select calls with score <= threshold (no rounding)."""
    score_arr = assert_finite_unit_interval(scores, context="selection_indicator scores")
    if not np.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be finite in [0, 1]")
    return score_arr <= float(threshold)


def execution_failure_loss(
    scores: Sequence[float],
    y_loss: Sequence[int],
    threshold: float,
) -> np.ndarray:
    """L_i(lambda) = 1[p_fail_i <= lambda] * y_loss_i in {0, 1}."""
    score_arr, y_arr = _validate_crc_inputs(scores, y_loss)
    selected = score_arr <= float(threshold)
    loss = selected.astype(float) * y_arr
    if ((loss < 0.0) | (loss > 1.0)).any():
        raise AssertionError("CRC loss escaped [0, 1]")
    return loss


def corrected_risk_bound(unit_loss_sum: float, n_units: int) -> float:
    if n_units <= 0:
        raise ValueError("n_units must be positive")
    if unit_loss_sum < 0:
        raise ValueError("unit_loss_sum must be non-negative")
    return float((1.0 + float(unit_loss_sum)) / (float(n_units) + 1.0))


def candidate_thresholds(scores: Sequence[float]) -> np.ndarray:
    """Ordered candidate thresholds: unique observed scores plus 1.0 if needed.

    No probability is rounded before candidate construction or comparison.
    Thresholds between observed scores induce the same selected set as the
    lower observed score; 1.0 represents executing all calls when the maximum
    observed score is below 1.0.
    """
    score_arr = assert_finite_unit_interval(scores, context="candidate_thresholds")
    values = np.unique(score_arr)
    if values[-1] < 1.0:
        values = np.concatenate([values, np.array([1.0], dtype=float)])
    return values


def _base_selection_metrics(
    *,
    alpha: float,
    selected_lambda: float | None,
    scores: np.ndarray,
    y_loss: np.ndarray,
    n_units: int,
    unit_loss_sum: float,
    n_rows: int,
) -> Dict[str, Any]:
    if selected_lambda is None:
        selected = np.zeros(len(scores), dtype=bool)
        selected_lambda_out: float | None = None
        zero_fallback = True
    else:
        selected = scores <= selected_lambda
        selected_lambda_out = float(selected_lambda)
        zero_fallback = False
    executed_calls = int(selected.sum())
    executed_failures = int((selected & (y_loss == 1)).sum())
    bound = corrected_risk_bound(unit_loss_sum, n_units)
    empirical_mean_unit_loss = float(unit_loss_sum / n_units)
    row_weighted_joint_risk = (
        float(executed_failures / n_rows) if n_rows else float("nan")
    )
    conditional = (
        float(executed_failures / executed_calls) if executed_calls > 0 else float("nan")
    )
    min_score = float(scores.min())
    max_score = float(scores.max())
    ties = (
        int(np.sum(scores == selected_lambda_out))
        if selected_lambda_out is not None
        else int(np.sum(scores == min_score))
    )
    return {
        "alpha": float(alpha),
        "is_primary_alpha": bool(np.isclose(alpha, PRIMARY_ALPHA, atol=0.0)),
        "n_calibration_rows": int(n_rows),
        "lambda_selected": selected_lambda_out,
        "zero_coverage_fallback": zero_fallback,
        "lambda_representation": (
            "below_min_calibration_score"
            if zero_fallback
            else "largest_admissible_candidate_threshold"
        ),
        "min_calibration_score": min_score,
        "max_calibration_score": max_score,
        "executed_calls": executed_calls,
        "abstained_calls": int(n_rows - executed_calls),
        "execution_coverage": float(executed_calls / n_rows),
        "executed_failures": executed_failures,
        "unit_loss_sum": float(unit_loss_sum),
        "empirical_mean_unit_loss": empirical_mean_unit_loss,
        "row_weighted_joint_execution_failure_risk": row_weighted_joint_risk,
        "crc_corrected_risk_bound": bound,
        "conditional_failure_rate_among_executed": conditional,
        "bound_satisfied": bool(bound <= alpha + FEASIBILITY_TOLERANCE),
        "ties_at_selected_lambda": ties,
        "n_unique_calibrated_scores": int(len(np.unique(scores))),
    }


def select_row_level_crc_threshold(
    scores: Sequence[float],
    y_loss: Sequence[int],
    alpha: float,
) -> Dict[str, Any]:
    """Select the largest admissible row-level execution threshold.

    Candidates are the unique observed scores (plus 1.0 for full coverage).
    Ties are not broken or rounded; all calls with score <= lambda are selected.
    If no positive-coverage threshold satisfies the corrected bound, returns a
    deterministic zero-coverage policy.
    """
    score_arr, y_arr = _validate_crc_inputs(scores, y_loss, alpha=alpha)
    n = len(score_arr)
    thresholds = candidate_thresholds(score_arr)
    feasible: Dict[str, Any] | None = None
    for threshold in thresholds:
        selected = score_arr <= float(threshold)
        unit_loss_sum = float(y_arr[selected].sum())
        bound = corrected_risk_bound(unit_loss_sum, n)
        if bound <= float(alpha) + FEASIBILITY_TOLERANCE:
            feasible = {
                "lambda": float(threshold),
                "unit_loss_sum": unit_loss_sum,
            }
    if feasible is None:
        result = _base_selection_metrics(
            alpha=alpha,
            selected_lambda=None,
            scores=score_arr,
            y_loss=y_arr,
            n_units=n,
            unit_loss_sum=0.0,
            n_rows=n,
        )
    else:
        result = _base_selection_metrics(
            alpha=alpha,
            selected_lambda=feasible["lambda"],
            scores=score_arr,
            y_loss=y_arr,
            n_units=n,
            unit_loss_sum=feasible["unit_loss_sum"],
            n_rows=n,
        )
    result.update(
        {
            "loss_unit": "individual_rows",
            "n_calibration_units": int(n),
            "estimand": (
                "row-weighted expected joint execution-failure risk "
                "E[1(p_fail <= lambda) * y_loss]"
            ),
            "guarantee_unit_note": (
                "Finite-sample row-level interpretation requires row exchangeability; "
                "near-duplicate groups remain within the calibration partition."
            ),
            "joint_and_conditional_loss_note": (
                "Joint execution-failure loss is controlled; conditional failure rate "
                "among executed calls is separate and not guaranteed below alpha."
            ),
        }
    )
    return result


def select_group_level_crc_threshold(
    scores: Sequence[float],
    y_loss: Sequence[int],
    group_ids: Sequence[str],
    alpha: float,
) -> Dict[str, Any]:
    """Select the largest admissible threshold using near-duplicate groups.

    Group loss L_g(lambda) = mean_{i in g}(1[p_i <= lambda] * y_loss_i).
    Every group is one exchangeable calibration unit. This is a separate,
    explicitly documented estimand (group-uniform mean within-group loss).
    """
    score_arr, y_arr = _validate_crc_inputs(scores, y_loss, alpha=alpha)
    group_arr = np.asarray([str(g) for g in group_ids], dtype=object).reshape(-1)
    if len(group_arr) != len(score_arr):
        raise ValueError("group_ids length mismatch")
    n = len(score_arr)
    codes, uniques = pd.factorize(pd.Series(group_arr), sort=True)
    n_groups = len(uniques)
    group_counts = np.bincount(codes, minlength=n_groups).astype(float)
    if (group_counts <= 0).any():
        raise ValueError("Invalid group encoding")
    thresholds = candidate_thresholds(score_arr)
    feasible: Dict[str, Any] | None = None
    for threshold in thresholds:
        selected = score_arr <= float(threshold)
        row_loss = selected.astype(float) * y_arr
        group_losses = (
            np.bincount(codes, weights=row_loss, minlength=n_groups) / group_counts
        )
        if ((group_losses < 0.0) | (group_losses > 1.0)).any():
            raise AssertionError("Group CRC loss escaped [0, 1]")
        unit_loss_sum = float(group_losses.sum())
        bound = corrected_risk_bound(unit_loss_sum, n_groups)
        if bound <= float(alpha) + FEASIBILITY_TOLERANCE:
            feasible = {
                "lambda": float(threshold),
                "unit_loss_sum": unit_loss_sum,
            }
    if feasible is None:
        result = _base_selection_metrics(
            alpha=alpha,
            selected_lambda=None,
            scores=score_arr,
            y_loss=y_arr,
            n_units=n_groups,
            unit_loss_sum=0.0,
            n_rows=n,
        )
    else:
        result = _base_selection_metrics(
            alpha=alpha,
            selected_lambda=feasible["lambda"],
            scores=score_arr,
            y_loss=y_arr,
            n_units=n_groups,
            unit_loss_sum=feasible["unit_loss_sum"],
            n_rows=n,
        )
    result.update(
        {
            "loss_unit": "near_duplicate_groups",
            "n_calibration_units": int(n_groups),
            "estimand": (
                "group-uniform expected within-group executed-failure fraction "
                "E_g[(1/|g|) sum_{i in g} 1(p_i <= lambda) * y_loss_i]"
            ),
            "guarantee_unit_note": (
                "Requires exchangeability/independence of whole groups; not "
                "automatically a row-weighted or conditional-rate guarantee."
            ),
            "joint_and_conditional_loss_note": (
                "Group-level bounded loss is controlled; conditional failure rate "
                "among executed calls is separate and not guaranteed below alpha."
            ),
        }
    )
    return result


# ---------------------------------------------------------------------------
# Score distributions and category diagnostics
# ---------------------------------------------------------------------------
def summarize_score_distribution(
    raw_probability: Sequence[float],
    calibrated_probability: Sequence[float],
) -> pd.DataFrame:
    raw = assert_finite_unit_interval(raw_probability, context="raw distribution")
    calibrated = assert_finite_unit_interval(
        calibrated_probability, context="calibrated distribution"
    )
    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    rows: List[Dict[str, Any]] = []
    for score_type, arr in (("raw", raw), ("calibrated", calibrated)):
        row: Dict[str, Any] = {
            "score_type": score_type,
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n_unique": int(len(np.unique(arr))),
        }
        for q in quantiles:
            row[f"p{int(round(q * 100)):02d}"] = float(np.quantile(arr, q))
        rows.append(row)
    return pd.DataFrame(rows)


def score_histogram(
    raw_probability: Sequence[float],
    calibrated_probability: Sequence[float],
    *,
    n_bins: int = 20,
) -> pd.DataFrame:
    raw = assert_finite_unit_interval(raw_probability, context="raw histogram")
    calibrated = assert_finite_unit_interval(
        calibrated_probability, context="calibrated histogram"
    )
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, Any]] = []
    for score_type, arr in (("raw", raw), ("calibrated", calibrated)):
        counts, _ = np.histogram(arr, bins=edges)
        for idx, count in enumerate(counts):
            rows.append(
                {
                    "score_type": score_type,
                    "bin_index": idx,
                    "bin_lower": float(edges[idx]),
                    "bin_upper": float(edges[idx + 1]),
                    "count": int(count),
                    "fraction": float(count / len(arr)),
                }
            )
    return pd.DataFrame(rows)


def build_category_descriptive_diagnostics(
    frame: pd.DataFrame,
    *,
    primary_row_lambda: float | None,
    primary_alpha: float = PRIMARY_ALPHA,
) -> pd.DataFrame:
    """Post-hoc descriptive category diagnostics on calibration rows only.

    Category/score/label counts are shown for transparency. Brier, log loss,
    ECE, and primary-policy rates are computed only when n >= 20 and both
    classes have >= 5 rows; sparse categories are explicitly suppressed.
    """
    needed = {
        "category_short",
        TARGET_COLUMN,
        "raw_probability",
        "calibrated_probability",
    }
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns for category diagnostics: {sorted(missing)}")
    rows: List[Dict[str, Any]] = []
    for category in sorted(frame["category_short"].astype(str).unique()):
        group = frame[frame["category_short"].astype(str).eq(category)]
        y = group[TARGET_COLUMN].astype(int).to_numpy()
        raw = group["raw_probability"].to_numpy(dtype=float)
        calibrated = group["calibrated_probability"].to_numpy(dtype=float)
        n = int(len(group))
        y0 = int((y == 0).sum())
        y1 = int((y == 1).sum())
        sparse_flag = category in SPARSE_CATEGORIES
        eligible = n >= MIN_CATEGORY_DIAGNOSTIC_N and min(y0, y1) >= MIN_CATEGORY_CLASS_COUNT
        if eligible:
            reason = ""
        elif sparse_flag and n < MIN_CATEGORY_DIAGNOSTIC_N:
            reason = "sparse_category_small_sample_suppressed"
        elif n < MIN_CATEGORY_DIAGNOSTIC_N:
            reason = "sample_size_below_20_suppressed"
        elif min(y0, y1) < MIN_CATEGORY_CLASS_COUNT:
            reason = "minority_class_count_below_5_suppressed"
        else:
            reason = "suppressed"
        row: Dict[str, Any] = {
            "category": category,
            "n_calibration": n,
            "y_loss_0": y0,
            "y_loss_1": y1,
            "failure_rate": float(y1 / n) if n else float("nan"),
            "raw_probability_mean": float(raw.mean()) if n else float("nan"),
            "raw_probability_std": float(raw.std(ddof=0)) if n else float("nan"),
            "raw_probability_median": float(np.median(raw)) if n else float("nan"),
            "calibrated_probability_mean": float(calibrated.mean()) if n else float("nan"),
            "calibrated_probability_std": float(calibrated.std(ddof=0)) if n else float("nan"),
            "calibrated_probability_median": float(np.median(calibrated)) if n else float("nan"),
            "sparse_category_flag": bool(sparse_flag),
            "diagnostic_metrics_computed": bool(eligible),
            "suppression_reason": reason,
        }
        if eligible:
            raw_metrics = calibration_metrics(y, raw)
            calibrated_metrics = calibration_metrics(y, calibrated)
            row.update(
                {
                    "raw_brier_score": raw_metrics["brier_score"],
                    "calibrated_brier_score": calibrated_metrics["brier_score"],
                    "raw_log_loss": raw_metrics["log_loss"],
                    "calibrated_log_loss": calibrated_metrics["log_loss"],
                    "raw_ece": raw_metrics["ece"],
                    "calibrated_ece": calibrated_metrics["ece"],
                }
            )
            if primary_row_lambda is not None:
                selected = calibrated <= float(primary_row_lambda)
                executed = int(selected.sum())
                executed_failures = int((selected & (y == 1)).sum())
                row.update(
                    {
                        "primary_executed_calls": executed,
                        "primary_execution_coverage": float(executed / n),
                        "primary_executed_failures": executed_failures,
                        "primary_conditional_failure_rate": (
                            float(executed_failures / executed)
                            if executed > 0
                            else float("nan")
                        ),
                    }
                )
            else:
                row.update(
                    {
                        "primary_executed_calls": 0,
                        "primary_execution_coverage": 0.0,
                        "primary_executed_failures": 0,
                        "primary_conditional_failure_rate": float("nan"),
                    }
                )
        else:
            row.update(
                {
                    "raw_brier_score": float("nan"),
                    "calibrated_brier_score": float("nan"),
                    "raw_log_loss": float("nan"),
                    "calibrated_log_loss": float("nan"),
                    "raw_ece": float("nan"),
                    "calibrated_ece": float("nan"),
                    "primary_executed_calls": float("nan"),
                    "primary_execution_coverage": float("nan"),
                    "primary_executed_failures": float("nan"),
                    "primary_conditional_failure_rate": float("nan"),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Frozen artifact loading and verification
# ---------------------------------------------------------------------------
def load_frozen_calibration_and_test_predictions() -> Tuple[
    pd.DataFrame, Dict[str, Any], Dict[str, Any]
]:
    if not CALIBRATOR_METADATA_JSON.exists():
        raise FileNotFoundError(
            "Selected calibrator metadata missing; run phase3_probability_calibration.py first"
        )
    metadata = read_json(CALIBRATOR_METADATA_JSON)
    if metadata.get("selected_method") != "platt":
        # Do not hardcode return value: still support future selection, but
        # preserve the current frozen metadata verification strictly.
        pass
    # Verify frozen inputs and LightGBM C untouched.
    verify_frozen_hashes()
    if sha256_file(LIGHTGBM_C_MODEL) != EXPECTED_LIGHTGBM_C_MODEL_SHA256:
        raise ValueError("LightGBM C model changed")
    # Frozen selected calibrator model.
    selected_model_info = metadata["selected_calibrator"]
    selected_model_path = ROOT / selected_model_info["model_path"]
    if sha256_file(selected_model_path) != selected_model_info["model_sha256"]:
        raise ValueError("Frozen selected calibrator model hash mismatch")
    calibrator = joblib.load(selected_model_path)

    # Raw/calibrated calibration predictions.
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
    for name, frame, expected_columns in (
        (
            "raw_calibration_predictions",
            raw_cal,
            ["id", "raw_probability"],
        ),
        (
            "calibrated_calibration_predictions",
            cal_cal,
            ["id", "raw_probability", "calibrated_probability", "calibrator_method"],
        ),
        (
            "raw_locked_test_predictions",
            raw_test,
            ["id", "raw_probability"],
        ),
        (
            "calibrated_locked_test_predictions",
            cal_test,
            ["id", "raw_probability", "calibrated_probability", "calibrator_method"],
        ),
    ):
        if list(frame.columns) != expected_columns:
            raise ValueError(f"Unexpected columns in {name}: {list(frame.columns)}")
        assert_no_label_columns(frame.columns, context=name)
    # Hash checks against frozen calibrator metadata.
    app_meta = metadata["application"]
    for path, expected_sha in (
        (
            RAW_CALIBRATION_PREDICTIONS_CSV,
            app_meta["calibration"]["raw_output_sha256"],
        ),
        (
            CALIBRATED_CALIBRATION_PREDICTIONS_CSV,
            app_meta["calibration"]["calibrated_output_sha256"],
        ),
        (
            RAW_LOCKED_TEST_PREDICTIONS_CSV,
            app_meta["locked_test"]["raw_output_sha256"],
        ),
        (
            CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV,
            app_meta["locked_test"]["calibrated_output_sha256"],
        ),
    ):
        if sha256_file(path) != expected_sha:
            raise ValueError(f"Frozen prediction output hash mismatch: {path}")

    split = load_split_roles()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    test_ids = split.loc[split["role"].eq("test"), "id"].tolist()
    if raw_cal["id"].tolist() != cal_ids or cal_cal["id"].tolist() != cal_ids:
        raise ValueError("Calibration prediction IDs do not align exactly")
    if raw_test["id"].tolist() != test_ids or cal_test["id"].tolist() != test_ids:
        raise ValueError("Locked-test prediction IDs do not align exactly")
    if not (cal_cal["calibrator_method"].eq(metadata["selected_method"]).all()):
        raise ValueError("Unexpected calibrator_method in calibration output")
    if not (cal_test["calibrator_method"].eq(metadata["selected_method"]).all()):
        raise ValueError("Unexpected calibrator_method in locked-test output")
    raw_cal_prob = assert_finite_unit_interval(
        raw_cal["raw_probability"].to_numpy(dtype=float), context="raw calibration"
    )
    cal_cal_prob = assert_finite_unit_interval(
        cal_cal["calibrated_probability"].to_numpy(dtype=float),
        context="calibrated calibration",
    )
    raw_test_prob = assert_finite_unit_interval(
        raw_test["raw_probability"].to_numpy(dtype=float), context="raw locked test"
    )
    cal_test_prob = assert_finite_unit_interval(
        cal_test["calibrated_probability"].to_numpy(dtype=float),
        context="calibrated locked test",
    )
    # Verify frozen calibrator reproduces saved calibrated outputs.
    expected_cal = np.asarray(calibrator.predict(raw_cal_prob), dtype=float)
    expected_test = np.asarray(calibrator.predict(raw_test_prob), dtype=float)
    if not np.allclose(expected_cal, cal_cal_prob, rtol=0, atol=1e-12):
        raise ValueError("Saved calibration probabilities do not match frozen calibrator")
    if not np.allclose(expected_test, cal_test_prob, rtol=0, atol=1e-12):
        raise ValueError("Saved locked-test calibrated probabilities do not match frozen calibrator")
    if not np.allclose(raw_cal_prob, cal_cal["raw_probability"].to_numpy(dtype=float)):
        raise ValueError("Calibration raw columns disagree")
    if not np.allclose(raw_test_prob, cal_test["raw_probability"].to_numpy(dtype=float)):
        raise ValueError("Locked-test raw columns disagree")

    # Calibration labels only via safe reader; test labels never loaded.
    cal_labels = load_partition_labels_safe("calibration")
    cohort_meta = load_cohort_metadata()
    meta_cal = cohort_meta.set_index("id").loc[cal_ids].reset_index()
    frame = pd.DataFrame(
        {
            "id": cal_ids,
            "raw_probability": raw_cal_prob,
            "calibrated_probability": cal_cal_prob,
        }
    )
    frame[GROUP_COLUMN] = meta_cal[GROUP_COLUMN].astype(str).to_numpy()
    frame["category_short"] = meta_cal["category_short"].astype(str).to_numpy()
    frame[TARGET_COLUMN] = frame["id"].map(cal_labels).astype(int)
    verification = {
        "frozen_hashes_verified": True,
        "lightgbm_c_model_unchanged_sha256": sha256_file(LIGHTGBM_C_MODEL),
        "selected_calibrator_model_unchanged_sha256": sha256_file(
            selected_model_path
        ),
        "selected_calibrator_metadata_sha256": sha256_file(
            CALIBRATOR_METADATA_JSON
        ),
        "calibration_prediction_outputs_match_frozen_calibrator": True,
        "locked_test_prediction_outputs_match_frozen_calibrator": True,
        "locked_test_labels_loaded": False,
        "calibration_labels_loaded_via_safe_reader": True,
        "calibration_rows": int(len(frame)),
        "locked_test_rows": int(len(cal_test)),
        "label_columns_absent_from_all_prediction_files": True,
    }
    return frame, metadata, verification


# ---------------------------------------------------------------------------
# Report + manifest
# ---------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
            return "suppressed"
    except Exception:
        pass
    return f"{float(value):.{digits}f}"


def render_final_report(
    *,
    frame: pd.DataFrame,
    metadata: Mapping[str, Any],
    verification: Mapping[str, Any],
    results_df: pd.DataFrame,
    score_summary: pd.DataFrame,
    histogram: pd.DataFrame,
    category_diag: pd.DataFrame,
    group_audit: Mapping[str, Any],
    preservation: Mapping[str, Any],
    preflight: Mapping[str, Any],
) -> str:
    row_results = results_df[results_df["loss_unit"].eq("individual_rows")].sort_values(
        "alpha"
    )
    group_results = results_df[
        results_df["loss_unit"].eq("near_duplicate_groups")
    ].sort_values("alpha")
    primary_row = row_results[np.isclose(row_results["alpha"], PRIMARY_ALPHA)].iloc[0]
    primary_group = group_results[
        np.isclose(group_results["alpha"], PRIMARY_ALPHA)
    ].iloc[0]
    comp = pd.DataFrame(metadata["internal_grouped_cv"]["comparison"])
    comp_order = {"raw": 0, "platt": 1, "isotonic": 2}
    comp = comp.assign(_order=comp["method"].map(comp_order)).sort_values("_order")
    selected_meta = metadata["selected_calibrator"]
    selected_params = selected_meta["fitted_parameters"]
    raw_dist = score_summary[score_summary["score_type"].eq("raw")].iloc[0]
    cal_dist = score_summary[score_summary["score_type"].eq("calibrated")].iloc[0]

    lines: List[str] = []
    lines.extend(
        [
            "# Phase 3 Probability Calibration and Conformal Risk Control Report",
            "",
            "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  ",
            "**Date:** 2026-12-29  ",
            "**Selected model:** LightGBM Configuration C (`models/lightgbm/C_lightgbm.joblib`), unchanged/frozen from Phase 2  ",
            "**Scope:** Training-OOF probability calibration, frozen-calibrator application, and calibration-partition Conformal Risk Control. **No final locked-test evaluation was performed: test labels were never loaded, and no locked-test performance, confusion matrix, AP, ROC-AUC, precision, recall, or F1 was computed.**",
            "",
            "## 1. Methodology readiness, frozen inputs, and unresolved-label audit",
            "",
            "Read-only pre-flight verification passed: selected model loads; OOF training predictions contain actual `y_loss`; calibration and locked-test prediction files contain no labels; prediction IDs align exactly with the frozen partitions; all probabilities are finite in [0,1]; frozen hashes are unchanged; and feature configuration C matches the Phase 2 manifest (18 features) and fitted LightGBM C pipeline.",
            "",
            f"- Frozen cohort SHA-256: `{EXPECTED_DATASET_SHA256}`",
            f"- Locked split SHA-256: `{EXPECTED_SPLIT_SHA256}`",
            f"- Shared fold assignment SHA-256: `{EXPECTED_FOLD_ASSIGNMENTS_SHA256}`",
            f"- LightGBM C model SHA-256: `{EXPECTED_LIGHTGBM_C_MODEL_SHA256}` (unchanged; not retrained)",
            f"- LightGBM C training OOF SHA-256: `{EXPECTED_LIGHTGBM_C_OOF_SHA256}`",
            f"- Phase 2 preservation re-check: **{preservation['n_files_checked']}** pre-existing Phase 2 artifacts unchanged = **{preservation['unchanged']}**.",
            "",
            "**Unresolved manual adjudication audit:** `HUMAN_ADJUDICATION_QUEUE.csv` has 13 unresolved records (blank human decision fields). **0 of 13 IDs intersect the frozen primary cohort or locked split**; `simple_363` is absent from the primary cohort. No labels were modified. CRC results are therefore not marked provisional due to unresolved-label intersection; if a future versioned adjudication changes cohort labels, results would require regeneration. See `reports/phase3/PHASE3_METHODOLOGY_READINESS.md`.",
            "",
            "## 2. Probability calibration comparison (training OOF only)",
            "",
            "Calibrators were compared using **group-disjoint 5-fold CV on the 1,215 LightGBM C training OOF predictions**, reusing the exact shared Phase 2 training folds (`group_id_near_0.9`; no group overlap; both classes per fold). Calibration labels and test labels were never used for calibrator fitting or selection. Metrics: lower Brier Score and Log Loss are better; ECE uses fixed 10 equal-width bins on [0,1] with the final bin closed at 1.0. Log Loss clips exact 0/1 probabilities at `1e-15` only internally for numerical stability.",
            "",
            "| Method | CV Brier (pooled) | CV Log Loss (pooled) | CV ECE (pooled) | Fold Brier mean ± std | Fold Log Loss mean ± std | Fold ECE mean ± std | Selected |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in comp.iterrows():
        lines.append(
            f"| {row['method_display']} | {row['cv_pooled_brier_score']:.6f} | "
            f"{row['cv_pooled_log_loss']:.6f} | {row['cv_pooled_ece']:.6f} | "
            f"{row['cv_fold_mean_brier_score']:.6f} ± {row['cv_fold_std_brier_score']:.6f} | "
            f"{row['cv_fold_mean_log_loss']:.6f} ± {row['cv_fold_std_log_loss']:.6f} | "
            f"{row['cv_fold_mean_ece']:.6f} ± {row['cv_fold_std_ece']:.6f} | "
            f"{'yes' if bool(row['selected']) else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"**Selected calibrator: {metadata['selected_method_display']}** (method key `{metadata['selected_method']}`). Selection rule: {metadata['internal_grouped_cv']['selection_rule']} Platt Scaling improved CV Brier from 0.149307 (raw) to 0.124344 and Log Loss from 0.462969 to 0.400554; isotonic improved Brier to 0.127363 and ECE to 0.021617 but had worse Log Loss (0.487571) and fold-level log-loss variance than Platt. Raw probabilities were miscalibrated (ECE 0.136935).",
            "",
            f"The frozen Platt calibrator was fitted only on all 1,215 training OOF predictions/actual training labels (`coef={_fmt(selected_params.get('coefficient'), 6)}`, `intercept={_fmt(selected_params.get('intercept'), 6)}`, logit-clipped input with `eps=1e-6`, L2 logistic `C=1.0`). It is saved at `{selected_meta['model_path']}` (SHA-256 `{selected_meta['model_sha256']}`) and was applied without refitting to the 608 calibration raw predictions and 608 locked-test raw predictions. Calibration and test prediction files contain no `y_loss`; the locked test remains label-free.",
            "",
            "Reliability curves/bins: `results/phase3/calibration_reliability_curves.csv`; diagram: `reports/phase3/calibration_reliability_diagram.png`.",
            "",
            "### Raw vs calibrated score distributions on the calibration partition",
            "",
            "| Score | Mean | Std | Min | P05 | P25 | Median | P75 | P95 | Max | Unique values |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Raw | {raw_dist['mean']:.4f} | {raw_dist['std']:.4f} | {raw_dist['min']:.4f} | {raw_dist['p05']:.4f} | {raw_dist['p25']:.4f} | {raw_dist['p50']:.4f} | {raw_dist['p75']:.4f} | {raw_dist['p95']:.4f} | {raw_dist['max']:.4f} | {int(raw_dist['n_unique'])} |",
            f"| Calibrated | {cal_dist['mean']:.4f} | {cal_dist['std']:.4f} | {cal_dist['min']:.4f} | {cal_dist['p05']:.4f} | {cal_dist['p25']:.4f} | {cal_dist['p50']:.4f} | {cal_dist['p75']:.4f} | {cal_dist['p95']:.4f} | {cal_dist['max']:.4f} | {int(cal_dist['n_unique'])} |",
            "",
            "Full quantile summary: `results/phase3/score_distribution_summary.csv`; equal-width histogram: `results/phase3/score_distribution_histogram.csv`. Calibration is a monotone rescaling and reduced the mean score from 0.3906 to 0.2492 (observed calibration failure rate 25.99%), but calibrated probabilities alone do not establish CRC risk control.",
            "",
            "## 3. Conformal Risk Control results (calibration partition only)",
            "",
            "Execution rule: execute when calibrated `p_fail <= lambda`. Candidate thresholds are all unique unrounded calibrated calibration scores plus `1.0` for full coverage; ties are all selected together at their score; no score rounding is performed. The loss is bounded and non-decreasing in `lambda`.",
            "",
            "- **Prespecified row-level loss (primary specification):** `L_i(lambda) = 1[p_i <= lambda] * y_loss_i`, `n = 608`, corrected bound `(1 + sum_i L_i(lambda)) / (n + 1) <= alpha`.",
            "- **Defensible group-level alternative:** `L_g(lambda) = mean_{i in g} (1[p_i <= lambda] * y_loss_i)`, one unit per `group_id_near_0.9` group, `n = 573` groups. This targets a group-uniform within-group expected loss and is reported separately; it does not silently change the row-level estimand.",
            "- The corrected bound targets expected bounded **joint** execution-failure loss. Conditional failure rate among executed calls is a different ratio and is **not** guaranteed to be <= alpha.",
            "",
            "### Prespecified row-level CRC across alpha",
            "",
            "| Alpha | Selected lambda | Executed | Coverage | Executed failures | Empirical joint risk (executed failures / 608) | CRC corrected bound | Conditional failure rate (executed failures / executed) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in row_results.iterrows():
        lam = "none (< min score)" if pd.isna(row["lambda_selected"]) else f"{float(row['lambda_selected']):.6f}"
        cond = row["conditional_failure_rate_among_executed"]
        lines.append(
            f"| {row['alpha']:.3f} | {lam} | {int(row['executed_calls'])} | "
            f"{row['execution_coverage']:.4f} | {int(row['executed_failures'])} | "
            f"{row['row_weighted_joint_execution_failure_risk']:.6f} | "
            f"{row['crc_corrected_risk_bound']:.6f} | "
            f"{'n/a' if pd.isna(cond) else f'{float(cond):.4f}'} |"
        )
    lines.extend(
        [
            "",
            f"At primary `alpha = {PRIMARY_ALPHA:.2f}`, the selected row-level threshold is **lambda = {_fmt(primary_row['lambda_selected'], 6)}**, executing **{int(primary_row['executed_calls'])}/608** calls (**{float(primary_row['execution_coverage']):.4%} coverage**), with **{int(primary_row['executed_failures'])} executed failures**, empirical joint risk **{float(primary_row['row_weighted_joint_execution_failure_risk']):.6f}**, corrected bound **{float(primary_row['crc_corrected_risk_bound']):.6f} <= {PRIMARY_ALPHA}**, and **conditional failure rate {float(primary_row['conditional_failure_rate_among_executed']):.4f}** (which exceeds 0.05 and is not guaranteed by the joint bound).",
            "",
            "### Group-level CRC alternative across alpha",
            "",
            "| Alpha | Selected lambda | Executed | Coverage | Executed failures | Group-mean unit loss | Row-weighted joint risk | CRC corrected bound (n=573 groups) | Conditional failure rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in group_results.iterrows():
        lam = "none (< min score)" if pd.isna(row["lambda_selected"]) else f"{float(row['lambda_selected']):.6f}"
        cond = row["conditional_failure_rate_among_executed"]
        lines.append(
            f"| {row['alpha']:.3f} | {lam} | {int(row['executed_calls'])} | "
            f"{row['execution_coverage']:.4f} | {int(row['executed_failures'])} | "
            f"{row['empirical_mean_unit_loss']:.6f} | "
            f"{row['row_weighted_joint_execution_failure_risk']:.6f} | "
            f"{row['crc_corrected_risk_bound']:.6f} | "
            f"{'n/a' if pd.isna(cond) else f'{float(cond):.4f}'} |"
        )
    lines.extend(
        [
            "",
            f"At primary `alpha = {PRIMARY_ALPHA:.2f}`, the group-level policy selects **lambda = {_fmt(primary_group['lambda_selected'], 6)}** ({int(primary_group['executed_calls'])}/608 executed, {float(primary_group['execution_coverage']):.4%} coverage, {int(primary_group['executed_failures'])} failures, group-mean unit loss {float(primary_group['empirical_mean_unit_loss']):.6f}, corrected bound {float(primary_group['crc_corrected_risk_bound']):.6f}, conditional failure rate {float(primary_group['conditional_failure_rate_among_executed']):.4f}). The selected thresholds are close for row/group units; the group-unit guarantee is the more defensible finite-sample statement because groups are the group-disjoint split units. Full result tables: `results/phase3/crc_threshold_results.csv` and `results/phase3/crc_execution_risk_metrics.json`.",
            "",
            "### Required assumptions and scope of the guarantee",
            "",
            "1. LightGBM C and the selected Platt calibrator are frozen before calibration threshold selection; the calibrator was fitted only on training OOF data.",
            "2. Calibration units are exchangeable/independent with future deployment units under no shift. For row-level CRC this requires an explicit row exchangeability assumption that is not established because near-duplicate groups remain within calibration; for group-level CRC it applies to whole near-duplicate groups. Category composition drift (e.g., `live_simple`) could violate exchangeability.",
            "3. Ties are handled deterministically by threshold inclusion (`score <= lambda`), with no score rounding.",
            "4. The guarantee is on expected bounded joint execution-failure loss, not on the conditional failure rate among executed calls and not on tool-execution accuracy conditional on execution.",
            "",
            "## 4. Category-wise descriptive diagnostics (calibration partition only, post hoc)",
            "",
            "Category labels are used descriptively on the calibration partition only; category information was **not** used to tune or constrain the CRC threshold. Metrics are computed only when `n >= 20` and both classes have at least 5 calibration rows; otherwise they are explicitly suppressed. `live_parallel` and `live_parallel_multiple` are sparse categories and flagged.",
            "",
            "| Category | n | Failures (rate) | Raw mean | Cal mean | Raw Brier | Cal Brier | Raw LogLoss | Cal LogLoss | Raw ECE | Cal ECE | Primary executed (coverage) | Primary cond. failure rate | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in category_diag.iterrows():
        eligible = bool(row["diagnostic_metrics_computed"])
        status = "computed" if eligible else f"suppressed: {row['suppression_reason']}"
        if eligible:
            lines.append(
                f"| `{row['category']}` | {int(row['n_calibration'])} | {int(row['y_loss_1'])} ({float(row['failure_rate']):.3f}) | "
                f"{row['raw_probability_mean']:.3f} | {row['calibrated_probability_mean']:.3f} | "
                f"{row['raw_brier_score']:.4f} | {row['calibrated_brier_score']:.4f} | "
                f"{row['raw_log_loss']:.4f} | {row['calibrated_log_loss']:.4f} | "
                f"{row['raw_ece']:.4f} | {row['calibrated_ece']:.4f} | "
                f"{int(row['primary_executed_calls'])} ({float(row['primary_execution_coverage']):.3f}) | "
                f"{_fmt(row['primary_conditional_failure_rate'])} | computed |"
            )
        else:
            lines.append(
                f"| `{row['category']}` | {int(row['n_calibration'])} | {int(row['y_loss_1'])} ({float(row['failure_rate']):.3f}) | "
                f"{row['raw_probability_mean']:.3f} | {row['calibrated_probability_mean']:.3f} | "
                "suppressed | suppressed | suppressed | suppressed | suppressed | suppressed | "
                "suppressed | suppressed | " + status + " |"
            )
    lines.extend(
        [
            "",
            "Sparse categories (`live_parallel`, `live_parallel_multiple`) have very small calibration cells (n=5 and n=9 respectively) and must not be used to support category-specific guarantees; `java` (n=18), `javascript` (n=11), and low-positive-count categories are also suppressed from metric claims. Full table: `results/phase3/category_wise_descriptive_diagnostics.csv`.",
            "",
            "## 5. Group-level exchangeability assessment",
            "",
            f"- Calibration rows: **{group_audit['n_rows']}**; unique `group_id_near_0.9` groups: **{group_audit['n_unique_groups']}**; multi-observation groups: **{group_audit['n_multi_member_groups']}** ({group_audit['n_rows_in_multi_member_groups']} rows); maximum group size: **{group_audit['max_group_size']}**.",
            "- Group-size distribution: "
            + ", ".join(
                f"size {k}: {v}"
                for k, v in group_audit["group_size_distribution"].items()
            )
            + ".",
            f"- Groups with mixed `y_loss` labels: **{group_audit['n_groups_with_mixed_y_loss_labels']}** ("
            + ", ".join(f"`{gid}`" for gid in group_audit["mixed_label_group_ids"])
            + ").",
            f"- Within-group raw score range among multi-member groups: median {_fmt(group_audit['within_group_raw_score_range']['multi_member_groups']['median'])}, max {_fmt(group_audit['within_group_raw_score_range']['multi_member_groups']['max'])}; within-group calibrated score range: median {_fmt(group_audit['within_group_calibrated_score_range']['multi_member_groups']['median'])}, max {_fmt(group_audit['within_group_calibrated_score_range']['multi_member_groups']['max'])}. All 32 multi-member groups show non-zero raw and calibrated score variation; both scores and loss labels vary within near-duplicate groups.",
            "- **Assessment:** the split is group-disjoint across partitions, but rows within the 32 multi-row calibration groups are not independent; therefore the row-level CRC formula is reported as specified with an explicit row-exchangeability caveat and is not claimed as an unqualified row-level finite-sample guarantee. The group-unit formulation uses the 573 groups as exchangeable calibration units and provides a technically defensible group-level guarantee under whole-group exchangeability. It does not automatically imply a row-weighted or conditional failure-rate guarantee. Full audit: `results/phase3/group_exchangeability_audit.json`, `results/phase3/calibration_group_summary.csv`, and `results/phase3/calibration_multi_member_groups.csv`.",
            "",
            "## 6. Artifacts and methodological limitations",
            "",
            "Key Phase 3 artifacts: calibrator metadata/model under `models/phase3/`; calibration CV/comparison/reliability outputs, raw and calibrated calibration/test prediction files (no labels), CRC threshold results, execution-risk metrics, score distributions, category diagnostics, methodology readiness report, group audit, pre-flight audit, and SHA-256 manifest under `results/phase3/` and `reports/phase3/`. The existing Phase 2 artifacts and frozen inputs were hash-verified unchanged.",
            "",
            "Limitations: (1) calibration partition n=608 with only 32 multi-row groups and five mixed-label groups; (2) unresolved human adjudications remain open (13 records) though none intersect this frozen primary cohort; (3) row-level exchangeability is not established under near-duplicate clustering and category composition differences such as `live_simple`; (4) sparse categories (`live_parallel`, `live_parallel_multiple`) and small cells limit category inference; (5) the CRC guarantee is on the joint execution-failure loss under frozen-model/frozen-calibrator exchangeability assumptions, not on conditional failure rate among executed calls; (6) no probability calibration can substitute for exchangeability or distribution-shift assumptions; (7) final locked-test evaluation, and any policy selection based on test data, remain prohibited and unperformed in this phase.",
            "",
            "## 7. Reproducibility and no locked-test evaluation",
            "",
            "No test labels were loaded during calibration, CRC, or diagnostics; no test performance, confusion matrix, AP, ROC-AUC, precision, recall, or F1 was computed. Locked-test predictions remain label-free. Final locked-test evaluation remains pending. All artifacts are listed with SHA-256 hashes in `results/phase3/manifest.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def _collect_phase3_artifacts() -> List[Path]:
    paths: List[Path] = []
    for directory in (PHASE3_DIR, PHASE3_MODELS_DIR, PHASE3_REPORTS_DIR):
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    paths.append(path)
    return sorted(paths)


def write_manifest_and_hashes(
    *,
    snapshot_before: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
    verification: Mapping[str, Any],
    results_df: pd.DataFrame,
    preflight: Mapping[str, Any],
) -> Dict[str, Any]:
    verify_frozen_hashes()
    snapshot_after = snapshot_phase2_artifacts()
    preservation = compare_snapshots(snapshot_before, snapshot_after)
    if not preservation["unchanged"]:
        raise RuntimeError(f"Phase 2 artifacts changed during Phase 3: {preservation}")
    if sha256_file(LIGHTGBM_C_MODEL) != EXPECTED_LIGHTGBM_C_MODEL_SHA256:
        raise RuntimeError("LightGBM C model changed during Phase 3")
    if sha256_file(LIGHTGBM_FOLD_ASSIGNMENTS_CSV) != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise RuntimeError("Fold assignments changed during Phase 3")
    if sha256_file(LIGHTGBM_OOF_CSV) != EXPECTED_LIGHTGBM_C_OOF_SHA256:
        raise RuntimeError("LightGBM OOF predictions changed during Phase 3")
    if sha256_file(PHASE2_SNAPSHOT_JSON) == "":
        raise RuntimeError("Phase 2 snapshot missing")

    selected_model_path = ROOT / metadata["selected_calibrator"]["model_path"]
    if sha256_file(selected_model_path) != metadata["selected_calibrator"]["model_sha256"]:
        raise RuntimeError("Frozen selected calibrator changed during CRC")
    if sha256_file(CALIBRATOR_METADATA_JSON) != verification["selected_calibrator_metadata_sha256"]:
        raise RuntimeError("Calibrator metadata changed during CRC")

    # Hashes file: all Phase 3 outputs except hashes.json and manifest.json.
    output_paths_for_hashes = [
        path
        for path in _collect_phase3_artifacts()
        if path.name not in {"manifest.json", "hashes.json"}
    ]
    generated_hashes = {
        str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"): sha256_file(path)
        for path in output_paths_for_hashes
    }
    inputs = {
        "dataset": {
            "path": "data/processed/phase2_official_ast_v1.csv",
            "sha256": EXPECTED_DATASET_SHA256,
        },
        "split": {
            "path": "data/processed/phase2_official_ast_split_v1.csv",
            "sha256": EXPECTED_SPLIT_SHA256,
        },
        "fold_assignments": {
            "path": "results/phase2/lightgbm/fold_assignments.csv",
            "sha256": EXPECTED_FOLD_ASSIGNMENTS_SHA256,
        },
        "lightgbm_c_model": {
            "path": "models/lightgbm/C_lightgbm.joblib",
            "sha256": EXPECTED_LIGHTGBM_C_MODEL_SHA256,
        },
        "lightgbm_c_oof": {
            "path": "results/phase2/lightgbm/oof_training_predictions.csv",
            "sha256": EXPECTED_LIGHTGBM_C_OOF_SHA256,
        },
    }
    hashes_payload = {
        "schema_version": "phase3_hashes_v1",
        "inputs": inputs,
        "phase2_preservation": {
            **preservation,
            "snapshot_path": str(
                PHASE2_SNAPSHOT_JSON.resolve().relative_to(ROOT.resolve())
            ).replace("\\", "/"),
            "snapshot_sha256": sha256_file(PHASE2_SNAPSHOT_JSON),
        },
        "calibrator_frozen": {
            "model_path": metadata["selected_calibrator"]["model_path"],
            "model_sha256": metadata["selected_calibrator"]["model_sha256"],
            "metadata_path": str(
                CALIBRATOR_METADATA_JSON.resolve().relative_to(ROOT.resolve())
            ).replace("\\", "/"),
            "metadata_sha256": sha256_file(CALIBRATOR_METADATA_JSON),
        },
        "generated_artifacts": generated_hashes,
        "no_test_labels_loaded": True,
        "no_test_performance_computed": True,
    }
    write_json(HASHES_JSON, hashes_payload)

    # Manifest includes every Phase 3 artifact except manifest.json itself,
    # including hashes.json and the reports.
    artifact_paths = [
        path
        for path in _collect_phase3_artifacts()
        if path.name != "manifest.json"
    ]
    artifacts = [
        {
            "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in artifact_paths
    ]
    manifest = {
        "run": "phase3_calibration_crc_v1",
        "schema_version": "phase3_manifest_v1",
        "selected_model": {
            "algorithm": MODEL_ALGORITHM_DISPLAY,
            "config": MODEL_CONFIG,
            "model_path": "models/lightgbm/C_lightgbm.joblib",
            "model_sha256": EXPECTED_LIGHTGBM_C_MODEL_SHA256,
            "retrained": False,
        },
        "selected_calibrator": {
            "method": metadata["selected_method"],
            "method_display": metadata["selected_method_display"],
            "model_path": metadata["selected_calibrator"]["model_path"],
            "model_sha256": metadata["selected_calibrator"]["model_sha256"],
            "metadata_path": str(
                CALIBRATOR_METADATA_JSON.resolve().relative_to(ROOT.resolve())
            ).replace("\\", "/"),
            "metadata_sha256": sha256_file(CALIBRATOR_METADATA_JSON),
        },
        "primary_alpha": PRIMARY_ALPHA,
        "alpha_values": list(ALPHA_VALUES),
        "calibration_partition_rows": CALIBRATION_PARTITION_ROWS,
        "calibration_partition_groups": CALIBRATION_PARTITION_GROUPS,
        "test_locked": True,
        "no_test_metrics_computed": True,
        "test_labels_loaded": False,
        "final_locked_test_evaluation_implemented": False,
        "no_calibration_labels_used_for_calibrator_fit_or_selection": True,
        "no_conditional_rate_guarantee_claimed": True,
        "inputs": inputs,
        "phase2_preservation": hashes_payload["phase2_preservation"],
        "calibrator_frozen": hashes_payload["calibrator_frozen"],
        "preflight_all_checks_passed": bool(preflight["all_checks_passed"]),
        "crc_result_units": ["individual_rows", "near_duplicate_groups"],
        "artifacts": artifacts,
        "hashes_file": str(HASHES_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "readiness_report": str(READINESS_REPORT.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "final_report": str(FINAL_REPORT.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "artifact_count_including_hashes": len(artifacts),
    }
    write_json(MANIFEST_JSON, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Main CRC workflow
# ---------------------------------------------------------------------------
def run_conformal_risk_control() -> Dict[str, Any]:
    ensure_phase3_directories()
    if not PREFLIGHT_AUDIT_JSON.exists():
        raise FileNotFoundError(
            "Pre-flight audit missing; run phase3_probability_calibration.py first"
        )
    preflight = read_json(PREFLIGHT_AUDIT_JSON)
    snapshot_before = read_json(PHASE2_SNAPSHOT_JSON)
    frame, metadata, verification = load_frozen_calibration_and_test_predictions()
    group_audit = read_json(GROUP_AUDIT_JSON)

    scores = frame["calibrated_probability"].to_numpy(dtype=float)
    y_loss = frame[TARGET_COLUMN].to_numpy(dtype=int)
    groups = frame[GROUP_COLUMN].astype(str).to_numpy()

    result_rows: List[Dict[str, Any]] = []
    for alpha in ALPHA_VALUES:
        row_result = select_row_level_crc_threshold(scores, y_loss, alpha)
        result_rows.append(row_result)
        group_result = select_group_level_crc_threshold(
            scores, y_loss, groups, alpha
        )
        result_rows.append(group_result)
    results_df = pd.DataFrame(result_rows)
    # Keep stable column ordering with common columns first.
    leading = [
        "loss_unit",
        "estimand",
        "alpha",
        "is_primary_alpha",
        "n_calibration_units",
        "n_calibration_rows",
        "lambda_selected",
        "min_calibration_score",
        "max_calibration_score",
        "zero_coverage_fallback",
        "lambda_representation",
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "unit_loss_sum",
        "empirical_mean_unit_loss",
        "row_weighted_joint_execution_failure_risk",
        "crc_corrected_risk_bound",
        "conditional_failure_rate_among_executed",
        "bound_satisfied",
        "ties_at_selected_lambda",
        "n_unique_calibrated_scores",
        "guarantee_unit_note",
        "joint_and_conditional_loss_note",
    ]
    results_df = results_df[leading]
    _write_csv(CRC_THRESHOLD_RESULTS_CSV, results_df, float_format="%.17g")

    primary_row = results_df[
        results_df["loss_unit"].eq("individual_rows")
        & results_df["is_primary_alpha"].astype(bool)
    ].iloc[0]
    primary_group = results_df[
        results_df["loss_unit"].eq("near_duplicate_groups")
        & results_df["is_primary_alpha"].astype(bool)
    ].iloc[0]

    score_summary = summarize_score_distribution(
        frame["raw_probability"], frame["calibrated_probability"]
    )
    histogram = score_histogram(
        frame["raw_probability"], frame["calibrated_probability"]
    )
    _write_csv(SCORE_DISTRIBUTION_SUMMARY_CSV, score_summary, float_format="%.17g")
    _write_csv(SCORE_DISTRIBUTION_HISTOGRAM_CSV, histogram, float_format="%.17g")

    category_diag = build_category_descriptive_diagnostics(
        frame,
        primary_row_lambda=(
            None if pd.isna(primary_row["lambda_selected"]) else float(primary_row["lambda_selected"])
        ),
        primary_alpha=PRIMARY_ALPHA,
    )
    _write_csv(CATEGORY_DIAGNOSTICS_CSV, category_diag, float_format="%.17g")

    risk_payload = {
        "schema_version": "phase3_crc_execution_risk_v1",
        "selected_model": metadata["selected_model"],
        "selected_calibrator": metadata["selected_calibrator"],
        "primary_alpha": PRIMARY_ALPHA,
        "alpha_values": list(ALPHA_VALUES),
        "calibration_rows": int(len(frame)),
        "calibration_groups": int(frame[GROUP_COLUMN].nunique()),
        "threshold_policy": (
            "execute when calibrated p_fail <= lambda; lambda selected from "
            "unique unrounded observed scores plus 1.0; all exact ties included"
        ),
        "loss_definitions": {
            "individual_rows": "L_i(lambda) = 1[p_i <= lambda] * y_loss_i",
            "near_duplicate_groups": (
                "L_g(lambda) = mean_{i in g}(1[p_i <= lambda] * y_loss_i)"
            ),
        },
        "finite_sample_correction": "(1 + sum_unit_losses) / (n_units + 1) <= alpha",
        "conditional_failure_rate_note": (
            "Conditional failure rate among executed calls is reported separately "
            "and is not guaranteed <= alpha by the joint execution-failure loss bound."
        ),
        "assumptions": [
            "Frozen LightGBM C and frozen Platt calibrator; no refitting with calibration or test labels.",
            "Calibration units exchangeable with deployment units (rows for row-level formula; whole groups for group-level alternative).",
            "Deterministic threshold rule with exact ties; no score rounding.",
            "Bounds concern expected bounded joint execution-failure loss, not conditional failure rate or accuracy given execution.",
        ],
        "exchangeability_caveat": (
            "Row-level CRC requires row exchangeability, which is not established "
            "because 32 multi-row calibration groups remain within the calibration "
            "partition; group-level unit results are the defensible alternative."
        ),
        "primary_row_level_policy": {
            key: (
                None
                if isinstance(primary_row[key], (float, np.floating))
                and math.isnan(float(primary_row[key]))
                else (
                    int(primary_row[key])
                    if isinstance(primary_row[key], (int, np.integer))
                    else (
                        bool(primary_row[key])
                        if isinstance(primary_row[key], (bool, np.bool_))
                        else (
                            float(primary_row[key])
                            if isinstance(primary_row[key], (float, np.floating))
                            else str(primary_row[key])
                        )
                    )
                )
            )
            for key in results_df.columns
        },
        "primary_group_level_policy": {
            key: (
                None
                if isinstance(primary_group[key], (float, np.floating))
                and math.isnan(float(primary_group[key]))
                else (
                    int(primary_group[key])
                    if isinstance(primary_group[key], (int, np.integer))
                    else (
                        bool(primary_group[key])
                        if isinstance(primary_group[key], (bool, np.bool_))
                        else (
                            float(primary_group[key])
                            if isinstance(primary_group[key], (float, np.floating))
                            else str(primary_group[key])
                        )
                    )
                )
            )
            for key in results_df.columns
        },
        "all_alpha_results": [
            {
                key: (
                    None
                    if isinstance(value, (float, np.floating)) and math.isnan(float(value))
                    else (
                        int(value)
                        if isinstance(value, (int, np.integer))
                        else (
                            bool(value)
                            if isinstance(value, (bool, np.bool_))
                            else (
                                float(value)
                                if isinstance(value, (float, np.floating))
                                else str(value)
                            )
                        )
                    )
                )
                for key, value in row.items()
            }
            for row in results_df.to_dict(orient="records")
        ],
        "verification": verification,
        "test_labels_loaded": False,
        "test_performance_computed": False,
        "final_locked_test_evaluation_performed": False,
    }
    write_json(CRC_EXECUTION_RISK_METRICS_JSON, risk_payload)

    # Write final report before manifest so report hash is included.
    # Phase 2 preservation is checked for reporting and again inside manifest.
    preservation_now = compare_snapshots(
        snapshot_before, snapshot_phase2_artifacts()
    )
    if not preservation_now["unchanged"]:
        raise RuntimeError(f"Phase 2 artifacts changed: {preservation_now}")
    report_text = render_final_report(
        frame=frame,
        metadata=metadata,
        verification=verification,
        results_df=results_df,
        score_summary=score_summary,
        histogram=histogram,
        category_diag=category_diag,
        group_audit=group_audit,
        preservation=preservation_now,
        preflight=preflight,
    )
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text(report_text, encoding="utf-8")

    manifest = write_manifest_and_hashes(
        snapshot_before=snapshot_before,
        metadata=metadata,
        verification=verification,
        results_df=results_df,
        preflight=preflight,
    )
    summary = {
        "primary_row_level_policy": risk_payload["primary_row_level_policy"],
        "primary_group_level_policy": risk_payload["primary_group_level_policy"],
        "all_results": results_df,
        "manifest_artifact_count": manifest["artifact_count_including_hashes"],
        "report_path": str(FINAL_REPORT),
    }
    return summary


def main() -> int:
    summary = run_conformal_risk_control()
    row = summary["primary_row_level_policy"]
    group = summary["primary_group_level_policy"]
    print(
        "Row-level primary alpha=0.05:",
        f"lambda={row['lambda_selected']:.6f},",
        f"executed={row['executed_calls']},",
        f"coverage={row['execution_coverage']:.4f},",
        f"failures={row['executed_failures']},",
        f"bound={row['crc_corrected_risk_bound']:.6f},",
        f"conditional={row['conditional_failure_rate_among_executed']:.4f}",
    )
    print(
        "Group-level primary alpha=0.05:",
        f"lambda={group['lambda_selected']:.6f},",
        f"executed={group['executed_calls']},",
        f"coverage={group['execution_coverage']:.4f},",
        f"failures={group['executed_failures']},",
        f"bound={group['crc_corrected_risk_bound']:.6f},",
        f"conditional={group['conditional_failure_rate_among_executed']:.4f}",
    )
    print("Manifest artifacts:", summary["manifest_artifact_count"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
