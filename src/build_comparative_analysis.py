"""Consolidate comparative analyses and figures from frozen Phase 2/3/4 artifacts.

This module only reads frozen artifacts.  It never retrains a model, refits a
calibrator, changes a threshold, or selects a policy using locked-test labels.
It writes:
- results/comparison/model_comparison.csv
- results/comparison/calibration_comparison.csv
- results/comparison/crc_comparison.csv
- results/comparison/category_comparison.csv
- results/comparison/comparative_analysis_summary.json
- reports/figures/model_comparison.png
- reports/figures/risk_coverage_curves.png
- reports/figures/calibration_comparison.png
- reports/figures/category_failure_rates.png
- reports/figures/category_execution_coverage.png
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import (  # noqa: E402
    EXPECTED_ISOTONIC_SHA256,
    GROUP_LOSS_UNIT,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    compare_snapshots,
    snapshot_frozen_artifacts,
    verify_all_frozen_artifacts,
    write_json,
)
from phase2_common import sha256_file  # noqa: E402
from phase3_common import (  # noqa: E402
    LIGHTGBM_C_MODEL,
    PHASE2_SNAPSHOT_JSON,
    read_json,
)
from phase3_probability_calibration import (  # noqa: E402
    apply_calibrator,
    brier_score,
    expected_calibration_error,
    log_loss_score,
)

COMPARISON_DIR = ROOT / "results" / "comparison"
FIGURES_DIR = ROOT / "reports" / "figures"

MODEL_COMPARISON_CSV = COMPARISON_DIR / "model_comparison.csv"
CALIBRATION_COMPARISON_CSV = COMPARISON_DIR / "calibration_comparison.csv"
CRC_COMPARISON_CSV = COMPARISON_DIR / "crc_comparison.csv"
CATEGORY_COMPARISON_CSV = COMPARISON_DIR / "category_comparison.csv"
COMPARISON_SUMMARY_JSON = COMPARISON_DIR / "comparative_analysis_summary.json"

MODEL_COMPARISON_PNG = FIGURES_DIR / "model_comparison.png"
RISK_COVERAGE_PNG = FIGURES_DIR / "risk_coverage_curves.png"
CALIBRATION_COMPARISON_PNG = FIGURES_DIR / "calibration_comparison.png"
CATEGORY_FAILURE_RATES_PNG = FIGURES_DIR / "category_failure_rates.png"
CATEGORY_EXECUTION_COVERAGE_PNG = FIGURES_DIR / "category_execution_coverage.png"

PHASE2_MODEL_COMPARISON_CSV = (
    ROOT / "results" / "phase2" / "tree_models_comparison.csv"
)
PHASE2_CATEGORY_COUNTS_CSV = (
    ROOT / "results" / "phase2" / "tree_models_category_counts.csv"
)
PHASE3_CALIBRATION_COMPARISON_CSV = (
    ROOT / "results" / "phase3" / "calibration_method_comparison.csv"
)
PHASE3_CATEGORY_DIAGNOSTICS_CSV = (
    ROOT / "results" / "phase3" / "category_wise_descriptive_diagnostics.csv"
)
PHASE3_RAW_TEST_PREDICTIONS_CSV = (
    ROOT / "results" / "phase3" / "raw_locked_test_predictions.csv"
)
PHASE3_CALIBRATED_TEST_PREDICTIONS_CSV = (
    ROOT / "results" / "phase3" / "calibrated_locked_test_predictions.csv"
)
PHASE3_ISOTONIC_CALIBRATOR = (
    ROOT / "models" / "phase3" / "isotonic_calibrator.joblib"
)
PHASE4_EVALUATION_PREDICTIONS_CSV = (
    ROOT / "results" / "phase4" / "test_evaluation_predictions.csv"
)
PHASE4_CALIBRATION_METRICS_CSV = (
    ROOT / "results" / "phase4" / "test_calibration_metrics.csv"
)
PHASE4_MODEL_METRICS_CSV = ROOT / "results" / "phase4" / "test_model_metrics.csv"
PHASE4_SELECTIVE_METRICS_CSV = (
    ROOT / "results" / "phase4" / "test_selective_execution_metrics.csv"
)
PHASE4_CRC_SENSITIVITY_CSV = (
    ROOT / "results" / "phase4" / "test_crc_sensitivity.csv"
)
PHASE4_CATEGORY_DIAGNOSTICS_CSV = (
    ROOT / "results" / "phase4" / "test_category_diagnostics.csv"
)
PHASE4_GROUP_DIAGNOSTICS_CSV = (
    ROOT / "results" / "phase4" / "test_group_diagnostics.csv"
)

FROZEN_GROUP_LAMBDAS = {
    0.01: 0.0601242551539541,
    0.025: 0.08173550105716777,
    0.05: 0.17501723653727247,
    0.10: 0.3527215431272501,
}
FROZEN_ROW_LAMBDAS = {
    0.01: 0.0601242551539541,
    0.025: 0.09311609928322627,
    0.05: 0.17855899685240623,
    0.10: 0.3678612114982178,
}
CATEGORY_ORDER = [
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

plt.rcParams["axes.unicode_minus"] = False


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.17g",
    )


def _validate_alg_config_grid(frame: pd.DataFrame, *, context: str) -> None:
    expected = {
        (algorithm, config)
        for algorithm in ("logistic_regression", "random_forest", "lightgbm")
        for config in ("A", "B", "C")
    }
    actual = set(zip(frame["algorithm_key"].astype(str), frame["config"].astype(str)))
    if actual != expected or len(frame) != 9:
        raise ValueError(f"{context}: expected 9 algorithm/config rows, got {actual}")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_model_comparison() -> pd.DataFrame:
    source = _read_csv(PHASE2_MODEL_COMPARISON_CSV)
    _validate_alg_config_grid(source, context="Phase 2 tree model comparison")
    order = [
        (algorithm, config)
        for algorithm in ("logistic_regression", "random_forest", "lightgbm")
        for config in ("A", "B", "C")
    ]
    index = {
        (str(row["algorithm_key"]), str(row["config"])): row
        for _, row in source.iterrows()
    }
    records: List[Dict[str, Any]] = []
    for algorithm, config in order:
        row = index[(algorithm, config)].to_dict()
        row["selected_frozen_model"] = bool(
            algorithm == "lightgbm" and config == "C"
        )
        row["evaluation_protocol"] = (
            "Grouped 5-fold CV on the training partition using the shared "
            "Phase 2 fold assignment (StratifiedGroupKFold); metrics are "
            "out-of-fold predictions."
        )
        records.append(row)
    result = pd.DataFrame(records)
    # Put protocol/selection metadata near the front while preserving all source columns.
    front = [
        "algorithm",
        "algorithm_key",
        "config",
        "n_features",
        "selected_frozen_model",
        "evaluation_protocol",
    ]
    remaining = [column for column in result.columns if column not in front]
    return result[front + remaining]


def build_calibration_comparison() -> pd.DataFrame:
    cv_source = _read_csv(PHASE3_CALIBRATION_COMPARISON_CSV)
    phase4_cal = _read_csv(PHASE4_CALIBRATION_METRICS_CSV)
    phase4_model = _read_csv(PHASE4_MODEL_METRICS_CSV)
    raw_test = _read_csv(PHASE3_RAW_TEST_PREDICTIONS_CSV)
    cal_test = _read_csv(PHASE3_CALIBRATED_TEST_PREDICTIONS_CSV)
    eval_pred = _read_csv(PHASE4_EVALUATION_PREDICTIONS_CSV)
    if not (
        raw_test["id"].astype(str).tolist()
        == cal_test["id"].astype(str).tolist()
        == eval_pred["id"].astype(str).tolist()
    ):
        raise ValueError("Locked-test prediction ID/order alignment failed")

    y_test = eval_pred["y_loss"].astype(int).to_numpy()
    raw_probabilities = raw_test["raw_probability"].astype(float).to_numpy()
    test_n = int(len(y_test))

    isotonic_sha = sha256_file(PHASE3_ISOTONIC_CALIBRATOR)
    if isotonic_sha != EXPECTED_ISOTONIC_SHA256:
        raise ValueError(
            f"Frozen isotonic candidate hash mismatch: {isotonic_sha} != "
            f"{EXPECTED_ISOTONIC_SHA256}"
        )
    isotonic_calibrator = joblib.load(PHASE3_ISOTONIC_CALIBRATOR)
    isotonic_probabilities = apply_calibrator(isotonic_calibrator, raw_probabilities)
    isotonic_test = {
        "brier": brier_score(y_test, isotonic_probabilities),
        "log_loss": log_loss_score(y_test, isotonic_probabilities),
        "ece": expected_calibration_error(y_test, isotonic_probabilities),
        "ap": float(average_precision_score(y_test, isotonic_probabilities)),
        "auc": float(roc_auc_score(y_test, isotonic_probabilities)),
    }

    # Cross-check raw and Platt locked-test metrics against recomputation.
    cal_row = phase4_cal.loc[
        phase4_cal["probability_source"].eq("calibrated_platt")
    ].iloc[0]
    raw_row = phase4_cal.loc[phase4_cal["probability_source"].eq("raw")].iloc[0]
    recomputed_platt = {
        "brier": brier_score(y_test, cal_test["calibrated_probability"].astype(float)),
        "log_loss": log_loss_score(
            y_test, cal_test["calibrated_probability"].astype(float)
        ),
        "ece": expected_calibration_error(
            y_test, cal_test["calibrated_probability"].astype(float)
        ),
    }
    recomputed_raw = {
        "brier": brier_score(y_test, raw_probabilities),
        "log_loss": log_loss_score(y_test, raw_probabilities),
        "ece": expected_calibration_error(y_test, raw_probabilities),
    }
    for label, values, row in (
        ("raw", recomputed_raw, raw_row),
        ("platt", recomputed_platt, cal_row),
    ):
        for metric, value in values.items():
            if not math.isclose(
                float(value), float(row[f"{metric}_score" if metric == "brier" else _metric_col(metric)]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(f"Phase 4 {label} {metric} metric mismatch with recomputation")

    test_model_raw = phase4_model.loc[phase4_model["probability_source"].eq("raw")].iloc[0]
    test_model_cal = phase4_model.loc[
        phase4_model["probability_source"].eq("calibrated_platt")
    ].iloc[0]

    locked_test_metrics = {
        "raw": {
            "brier": float(raw_row["brier_score"]),
            "log_loss": float(raw_row["log_loss"]),
            "ece": float(raw_row["ece_10_bin"]),
            "ap": float(test_model_raw["average_precision"]),
            "auc": float(test_model_raw["roc_auc"]),
            "scope": (
                "Phase 4 frozen locked-test evaluation of raw LightGBM C "
                "probabilities (no refit)."
            ),
            "source": _rel(PHASE4_CALIBRATION_METRICS_CSV),
        },
        "platt": {
            "brier": float(cal_row["brier_score"]),
            "log_loss": float(cal_row["log_loss"]),
            "ece": float(cal_row["ece_10_bin"]),
            "ap": float(test_model_cal["average_precision"]),
            "auc": float(test_model_cal["roc_auc"]),
            "scope": (
                "Phase 4 frozen locked-test evaluation of the frozen selected "
                "Platt calibrator (no refit)."
            ),
            "source": _rel(PHASE4_CALIBRATION_METRICS_CSV),
        },
        "isotonic": {
            "brier": float(isotonic_test["brier"]),
            "log_loss": float(isotonic_test["log_loss"]),
            "ece": float(isotonic_test["ece"]),
            "ap": float(isotonic_test["ap"]),
            "auc": float(isotonic_test["auc"]),
            "scope": (
                "Retrospective descriptive application of the frozen Phase 3 "
                "isotonic candidate to frozen raw locked-test probabilities; "
                "the candidate was not selected and was not used for threshold "
                "selection or policy changes; no refit."
            ),
            "source": (
                f"{_rel(PHASE3_ISOTONIC_CALIBRATOR)} applied to "
                f"{_rel(PHASE3_RAW_TEST_PREDICTIONS_CSV)}"
            ),
        },
    }

    cv_index = cv_source.set_index(cv_source["method"].astype(str))
    records: List[Dict[str, Any]] = []
    for method in ("raw", "platt", "isotonic"):
        if method not in cv_index.index:
            raise ValueError(f"Missing Phase 3 CV calibration row for {method}")
        cv_row = cv_index.loc[method]
        if isinstance(cv_row, pd.DataFrame):
            raise ValueError(f"Duplicate Phase 3 CV rows for {method}")
        test_metrics = locked_test_metrics[method]
        records.append(
            {
                "method": method,
                "method_display": str(cv_row["method_display"]),
                "selected_frozen_calibrator": bool(method == "platt"),
                "cv_pooled_brier_score": float(cv_row["cv_pooled_brier_score"]),
                "cv_pooled_log_loss": float(cv_row["cv_pooled_log_loss"]),
                "cv_pooled_ece": float(cv_row["cv_pooled_ece"]),
                "cv_fold_mean_brier_score": float(cv_row["cv_fold_mean_brier_score"]),
                "cv_fold_std_brier_score": float(cv_row["cv_fold_std_brier_score"]),
                "cv_fold_mean_log_loss": float(cv_row["cv_fold_mean_log_loss"]),
                "cv_fold_std_log_loss": float(cv_row["cv_fold_std_log_loss"]),
                "cv_fold_mean_ece": float(cv_row["cv_fold_mean_ece"]),
                "cv_fold_std_ece": float(cv_row["cv_fold_std_ece"]),
                "cv_rank_by_selection_rule": int(cv_row["rank_by_selection_rule"]),
                "cv_evaluation_protocol": (
                    "Phase 3 grouped 5-fold CV on the training partition using "
                    "the shared Phase 2 folds (training OOF predictions)."
                ),
                "locked_test_brier_score": test_metrics["brier"],
                "locked_test_log_loss": test_metrics["log_loss"],
                "locked_test_ece": test_metrics["ece"],
                "locked_test_average_precision": test_metrics["ap"],
                "locked_test_roc_auc": test_metrics["auc"],
                "locked_test_n": test_n,
                "locked_test_evaluation_scope": test_metrics["scope"],
                "locked_test_source": test_metrics["source"],
            }
        )
    return pd.DataFrame(records)


def _metric_col(metric: str) -> str:
    return {"log_loss": "log_loss", "ece": "ece_10_bin"}[metric]


def _policy_metrics(
    probabilities: Sequence[float] | np.ndarray,
    y_loss: Sequence[int] | np.ndarray,
    group_ids: Sequence[str],
    threshold: float,
    *,
    total_failures: int,
) -> Dict[str, Any]:
    scores = np.asarray(probabilities, dtype=float)
    y = np.asarray(y_loss, dtype=int)
    groups = np.asarray([str(value) for value in group_ids])
    if not (len(scores) == len(y) == len(groups)):
        raise ValueError("Policy metric input length mismatch")
    executed = scores <= float(threshold)
    executed_calls = int(executed.sum())
    executed_failures = int((executed & (y == 1)).sum())
    n = int(len(scores))
    coverage = float(executed_calls / n) if n else float("nan")
    group_losses = []
    groups_with_executed = 0
    groups_with_failures = 0
    for group_id in sorted(set(groups)):
        mask = groups == group_id
        size = int(mask.sum())
        group_executed = int((executed & mask).sum())
        group_failures = int((executed & mask & (y == 1)).sum())
        if group_executed:
            groups_with_executed += 1
        if group_failures:
            groups_with_failures += 1
        group_losses.append(float(group_failures / size))
    reduction = int(total_failures - executed_failures)
    return {
        "n_test_observations": n,
        "total_failures": int(total_failures),
        "overall_failure_rate": float(total_failures / n) if n else float("nan"),
        "executed_calls": executed_calls,
        "abstained_calls": int(n - executed_calls),
        "execution_coverage": coverage,
        "executed_failures": executed_failures,
        "correctly_executed_calls": int((executed & (y == 0)).sum()),
        "empirical_joint_risk": float(executed_failures / n) if n else float("nan"),
        "conditional_failure_rate": (
            float(executed_failures / executed_calls)
            if executed_calls
            else float("nan")
        ),
        "group_level_mean_bounded_loss": (
            float(np.mean(group_losses)) if group_losses else float("nan")
        ),
        "n_test_groups": int(len(set(groups))),
        "groups_with_executed_calls": groups_with_executed,
        "groups_with_executed_failures": groups_with_failures,
        "executed_failure_reduction_vs_all_execute": reduction,
        "executed_failure_reduction_fraction_vs_all_execute": (
            float(reduction / total_failures) if total_failures else float("nan")
        ),
        "coverage_change_vs_all_execute": float(coverage - 1.0),
    }


def build_crc_comparison() -> pd.DataFrame:
    sensitivity = _read_csv(PHASE4_CRC_SENSITIVITY_CSV)
    selective = _read_csv(PHASE4_SELECTIVE_METRICS_CSV)
    preds = _read_csv(PHASE4_EVALUATION_PREDICTIONS_CSV)
    if len(sensitivity) != 8:
        raise ValueError(f"Expected 8 Phase 4 CRC sensitivity rows, found {len(sensitivity)}")
    expected_units = {GROUP_LOSS_UNIT, "individual_rows"}
    if set(sensitivity["loss_unit"].astype(str)) != expected_units:
        raise ValueError("Unexpected CRC sensitivity loss units")
    for _, row in sensitivity.iterrows():
        alpha = float(row["alpha"])
        unit = str(row["loss_unit"])
        expected_map = (
            FROZEN_GROUP_LAMBDAS
            if unit == GROUP_LOSS_UNIT
            else FROZEN_ROW_LAMBDAS
        )
        matches = [a for a in expected_map if math.isclose(alpha, a, abs_tol=1e-12, rel_tol=0.0)]
        if len(matches) != 1:
            raise ValueError(f"Unexpected CRC alpha in sensitivity table: {alpha}")
        if float(row["lambda_selected"]) != expected_map[matches[0]]:
            raise ValueError(
                f"CRC lambda mismatch for {unit} alpha={alpha}: "
                f"{row['lambda_selected']} != {expected_map[matches[0]]}"
            )

    primary_rows = selective.loc[selective["is_primary_policy"].astype(bool)]
    all_execute_rows = selective.loc[
        selective["policy_type"].astype(str).eq("all_execute_baseline")
    ]
    if len(primary_rows) != 1 or len(all_execute_rows) != 1:
        raise ValueError("Expected one primary row and one all-execute row in Phase 4 metrics")
    primary = primary_rows.iloc[0]
    all_execute = all_execute_rows.iloc[0]

    raw_baseline_metrics = _policy_metrics(
        preds["raw_probability"].astype(float).to_numpy(),
        preds["y_loss"].astype(int).to_numpy(),
        preds["group_id_near_0.9"].astype(str).to_numpy(),
        PRIMARY_LAMBDA,
        total_failures=int(preds["y_loss"].astype(int).sum()),
    )

    columns = [
        "policy_id",
        "policy_type",
        "loss_unit",
        "estimand",
        "alpha",
        "is_primary_alpha",
        "is_primary_policy",
        "lambda_selected",
        "threshold_source",
        "decision_rule",
        "n_test_observations",
        "total_failures",
        "overall_failure_rate",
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
        "phase3_calibration_corrected_risk_bound",
        "executed_failure_reduction_vs_all_execute",
        "executed_failure_reduction_fraction_vs_all_execute",
        "coverage_change_vs_all_execute",
        "comparison_note",
    ]
    records: List[Dict[str, Any]] = []

    # 1) All-execute baseline (Phase 4 authoritative row).
    ae = all_execute.to_dict()
    ae.update(
        {
            "threshold_source": "always_execute_baseline",
            "decision_rule": "execute all observations (lambda = 1.0 baseline)",
            "comparison_note": (
                "All-execute baseline from Phase 4 locked-test selective metrics; "
                "provided as the coverage-risk reference."
            ),
            "phase3_calibration_corrected_risk_bound": float("nan"),
        }
    )
    records.append({key: ae.get(key, float("nan")) for key in columns})

    # 2) Raw-probability descriptive baseline (frozen group lambda applied to
    #    uncalibrated probabilities; descriptive only, never used for tuning).
    raw_record = {
        "policy_id": "raw_probability_descriptive_baseline",
        "policy_type": "raw_probability_descriptive_baseline",
        "loss_unit": "raw_probability_descriptive",
        "estimand": (
            "Descriptive only: execute iff raw uncalibrated LightGBM C "
            "probability <= frozen primary group-CRC lambda (the same numeric "
            "threshold as the calibrated primary policy; not a CRC-valid "
            "calibrated policy and not used for threshold selection)."
        ),
        "alpha": PRIMARY_ALPHA,
        "is_primary_alpha": False,
        "is_primary_policy": False,
        "lambda_selected": PRIMARY_LAMBDA,
        "threshold_source": "frozen_primary_group_crc_lambda_applied_to_raw_probabilities",
        "decision_rule": "execute iff raw_probability <= 0.17501723653727247 (descriptive)",
        "phase3_calibration_corrected_risk_bound": float("nan"),
        "comparison_note": (
            "Uncalibrated descriptive comparator applying the frozen primary "
            "group-CRC lambda to raw LightGBM C probabilities; not a calibrated "
            "CRC policy and not used for threshold selection."
        ),
        **raw_baseline_metrics,
    }
    records.append({key: raw_record.get(key, float("nan")) for key in columns})

    # 3) Frozen group CRC (all four alphas).
    for alpha in (0.01, 0.025, 0.05, 0.10):
        row = sensitivity.loc[
            sensitivity["loss_unit"].astype(str).eq(GROUP_LOSS_UNIT)
            & (sensitivity["alpha"].astype(float) - alpha).abs().le(1e-12)
        ]
        if len(row) != 1:
            raise ValueError(f"Missing group CRC row for alpha={alpha}")
        record = row.iloc[0].to_dict()
        record.update(
            {
                "threshold_source": "phase3_frozen_group_crc_threshold",
                "decision_rule": "execute iff calibrated p_fail <= frozen lambda",
                "comparison_note": (
                    "Frozen Phase 3 group-level CRC threshold applied to the "
                    "frozen Platt-calibrated locked-test probabilities; no "
                    "tuning on test labels."
                ),
            }
        )
        records.append({key: record.get(key, float("nan")) for key in columns})

    # 4) Frozen row CRC (all four alphas).
    for alpha in (0.01, 0.025, 0.05, 0.10):
        row = sensitivity.loc[
            sensitivity["loss_unit"].astype(str).eq("individual_rows")
            & (sensitivity["alpha"].astype(float) - alpha).abs().le(1e-12)
        ]
        if len(row) != 1:
            raise ValueError(f"Missing row CRC row for alpha={alpha}")
        record = row.iloc[0].to_dict()
        record.update(
            {
                "threshold_source": "phase3_frozen_row_crc_threshold",
                "decision_rule": "execute iff calibrated p_fail <= frozen lambda",
                "comparison_note": (
                    "Frozen Phase 3 row-level CRC threshold applied to the "
                    "frozen Platt-calibrated locked-test probabilities; no "
                    "tuning on test labels."
                ),
            }
        )
        records.append({key: record.get(key, float("nan")) for key in columns})

    result = pd.DataFrame(records, columns=columns)
    primary_out = result.loc[result["is_primary_policy"].astype(bool)]
    if len(primary_out) != 1:
        raise ValueError("CRC comparison must contain exactly one primary row")
    primary_out = primary_out.iloc[0]
    if float(primary_out["lambda_selected"]) != PRIMARY_LAMBDA:
        raise ValueError("Primary CRC comparison row lambda differs from frozen threshold")
    for key in (
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_level_mean_bounded_loss",
    ):
        if not math.isclose(
            float(primary_out[key]), float(primary[key]), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"Primary CRC comparison mismatch for {key}")
    return result


def build_category_comparison() -> pd.DataFrame:
    phase4_cat = _read_csv(PHASE4_CATEGORY_DIAGNOSTICS_CSV)
    phase2_counts = _read_csv(PHASE2_CATEGORY_COUNTS_CSV)
    phase3_cat = _read_csv(PHASE3_CATEGORY_DIAGNOSTICS_CSV)
    if len(phase4_cat) != 10 or set(phase4_cat["category"]) != set(CATEGORY_ORDER):
        raise ValueError("Expected all 10 benchmark categories in Phase 4 diagnostics")
    if set(phase2_counts["category"]) != set(CATEGORY_ORDER):
        raise ValueError("Expected all 10 categories in Phase 2 category counts")

    counts = phase2_counts.rename(
        columns={
            "train_count": "train_n",
            "calibration_count": "calibration_n",
            "test_count": "test_n",
            "total_count": "overall_n",
        }
    )
    counts = counts[
        ["category", "train_n", "calibration_n", "test_n", "overall_n"]
    ]
    phase3_small = phase3_cat[
        ["category", "n_calibration", "failure_rate"]
    ].rename(
        columns={
            "n_calibration": "calibration_n_from_phase3",
            "failure_rate": "calibration_failure_rate",
        }
    )
    merged = phase4_cat.merge(counts, on="category", how="left", validate="one_to_one")
    merged = merged.merge(phase3_small, on="category", how="left", validate="one_to_one")
    if merged[["train_n", "calibration_n", "test_n", "overall_n"]].isna().any().any():
        raise ValueError("Category split counts missing after merge")
    if not (merged["test_n"].astype(int) == merged["n"].astype(int)).all():
        raise ValueError("Category test counts disagree between Phase 2 and Phase 4")
    if int(merged["n"].sum()) != 608 or int(merged["y_loss_1"].sum()) != 148:
        raise ValueError("Category totals do not match 608 test rows / 148 failures")
    merged["category"] = pd.Categorical(
        merged["category"], categories=CATEGORY_ORDER, ordered=True
    )
    merged = merged.sort_values("category").reset_index(drop=True)
    merged["category"] = merged["category"].astype(str)

    front = [
        "category",
        "train_n",
        "calibration_n",
        "test_n",
        "overall_n",
        "n",
        "y_loss_0",
        "y_loss_1",
        "failure_rate",
        "calibration_failure_rate",
        "raw_probability_mean",
        "calibrated_probability_mean",
        "raw_average_precision",
        "calibrated_average_precision",
        "raw_roc_auc",
        "calibrated_roc_auc",
        "raw_brier_score",
        "calibrated_brier_score",
        "raw_log_loss",
        "calibrated_log_loss",
        "raw_ece",
        "calibrated_ece",
        "primary_group_policy_alpha",
        "primary_group_policy_lambda",
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "correctly_executed_calls",
        "joint_risk",
        "conditional_failure_rate",
        "special_attention_flag",
        "sparse_category_flag",
        "small_sample_flag",
        "diagnostic_metrics_computed",
        "diagnostic_suppression_reason",
        "few_executed_observations_flag",
        "conditional_failure_rate_suppression_reason",
        "composition_shift_flag_abs_smd_ge_0.10",
        "smd_calibration_vs_test_prior_audit",
        "calibration_minus_test_share_diff_pp_prior_audit",
    ]
    remaining = [column for column in merged.columns if column not in front]
    return merged[front + remaining]


# ---------------------------------------------------------------------------
# Risk-coverage helper and figures
# ---------------------------------------------------------------------------
def compute_risk_coverage_curve(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Compute threshold-based coverage/selective-risk curve from scores.

    The rule is execute iff score <= threshold, matching the gate convention.
    Ties are handled by evaluating all observations at each unique score.  This
    helper is for descriptive curves only; it never selects a threshold.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(scores, dtype=float).reshape(-1)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Risk-coverage inputs must be non-empty and same length")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y_true must be binary {0,1}")
    if not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("scores must be finite in [0,1]")
    unique_thresholds = np.sort(np.unique(p))
    rows: List[Dict[str, float]] = []
    n = len(y)
    for threshold in unique_thresholds:
        executed = p <= threshold
        executed_count = int(executed.sum())
        failures = int((executed & (y == 1)).sum())
        rows.append(
            {
                "threshold": float(threshold),
                "executed_count": executed_count,
                "coverage": float(executed_count / n),
                "selective_risk": float(failures / executed_count),
                "joint_risk": float(failures / n),
            }
        )
    return pd.DataFrame(rows)


def load_training_oof_scores() -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]:
    """Load the nine training-OOF score/label vectors in a consistent schema."""
    data: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for config in ("A", "B", "C"):
        lr = _read_csv(
            ROOT
            / "results"
            / "phase2"
            / "logistic_regression"
            / f"{config}_training_oof_predictions.csv"
        )
        data[("logistic_regression", config)] = (
            lr["y_loss"].astype(int).to_numpy(),
            lr["oof_risk_score"].astype(float).to_numpy(),
        )
    for algorithm in ("random_forest", "lightgbm"):
        source = _read_csv(
            ROOT
            / "results"
            / "phase2"
            / algorithm
            / "oof_training_predictions.csv"
        )
        for config in ("A", "B", "C"):
            frame = source.loc[source["config"].astype(str).eq(config)]
            if len(frame) != 1215:
                raise ValueError(f"Unexpected OOF row count for {algorithm} {config}")
            data[(algorithm, config)] = (
                frame["y_loss"].astype(int).to_numpy(),
                frame["raw_probability"].astype(float).to_numpy(),
            )
    return data


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_comparison(frame: pd.DataFrame, path: Path) -> None:
    labels = [
        f"{'LR' if row.algorithm_key == 'logistic_regression' else 'RF' if row.algorithm_key == 'random_forest' else 'LGBM'}-{row.config}"
        for row in frame.itertuples()
    ]
    colors = {
        "logistic_regression": "#1f77b4",
        "random_forest": "#2ca02c",
        "lightgbm": "#d62728",
    }
    bar_colors = [colors[key] for key in frame["algorithm_key"]]
    panels = [
        ("mean_average_precision", "std_average_precision", "Average Precision (grouped CV mean ± std)"),
        ("mean_roc_auc", "std_roc_auc", "ROC-AUC (grouped CV mean ± std)"),
        ("mean_brier_score", "std_brier_score", "Brier Score (grouped CV mean ± std; lower is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    x = np.arange(len(frame))
    for ax, (mean_col, std_col, title) in zip(axes, panels):
        values = frame[mean_col].astype(float).to_numpy()
        errors = frame[std_col].astype(float).to_numpy()
        ax.bar(x, values, yerr=errors, capsize=3, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=colors["logistic_regression"], edgecolor="black", label="Logistic Regression"),
        Patch(facecolor=colors["random_forest"], edgecolor="black", label="Random Forest"),
        Patch(facecolor=colors["lightgbm"], edgecolor="black", label="LightGBM"),
    ]
    axes[0].legend(handles=handles, title="Algorithm", fontsize=8, loc="lower left")
    fig.suptitle(
        "Model comparison across 3 algorithms × 3 feature configurations (Phase 2 grouped 5-fold CV)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(fig, path)


def plot_calibration_comparison(frame: pd.DataFrame, path: Path) -> None:
    method_order = ["raw", "platt", "isotonic"]
    display = {"raw": "Raw", "platt": "Platt", "isotonic": "Isotonic"}
    frame = frame.set_index("method").loc[method_order].reset_index()
    metrics = [
        ("Brier score", "cv_pooled_brier_score", "locked_test_brier_score"),
        ("Log loss", "cv_pooled_log_loss", "locked_test_log_loss"),
        ("ECE (10-bin)", "cv_pooled_ece", "locked_test_ece"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    x = np.arange(len(method_order))
    width = 0.36
    cv_color = "#4c78a8"
    test_color = "#f58518"
    for ax, (title, cv_col, test_col) in zip(axes, metrics):
        cv_vals = frame[cv_col].astype(float).to_numpy()
        test_vals = frame[test_col].astype(float).to_numpy()
        bars_cv = ax.bar(x - width / 2, cv_vals, width, color=cv_color, edgecolor="black", linewidth=0.5, label="Phase 3 grouped CV (training OOF, pooled)")
        bars_test = ax.bar(x + width / 2, test_vals, width, color=test_color, edgecolor="black", linewidth=0.5, label="Locked test (descriptive)")
        for bars in (bars_cv, bars_test):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([display[m] for m in method_order])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Score (lower is better)")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, max(max(cv_vals), max(test_vals)) * 1.25 + 0.02)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Calibration method comparison: Phase 3 grouped CV vs locked-test descriptive metrics",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.01,
        "Platt is the frozen selected calibrator. Locked-test isotonic is a retrospective "
        "application of the frozen Phase 3 candidate (no refit, not selected).",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    _save_figure(fig, path)


def plot_risk_coverage_curves(
    oof_data: Mapping[Tuple[str, str], Tuple[np.ndarray, np.ndarray]],
    crc_comparison: pd.DataFrame,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    colors = {
        "logistic_regression": "#1f77b4",
        "random_forest": "#2ca02c",
        "lightgbm": "#d62728",
    }
    display = {
        "logistic_regression": "LR",
        "random_forest": "RF",
        "lightgbm": "LGBM",
    }
    linestyles = {"A": ":", "B": "--", "C": "-"}
    linewidths = {"A": 1.1, "B": 1.3, "C": 2.0}
    for (algorithm, config), (y, scores) in oof_data.items():
        curve = compute_risk_coverage_curve(y, scores)
        ax.plot(
            curve["coverage"],
            curve["selective_risk"],
            color=colors[algorithm],
            linestyle=linestyles[config],
            linewidth=linewidths[config],
            alpha=0.88,
            label=f"{display[algorithm]} config {config} (training OOF)",
        )
    primary = crc_comparison.loc[crc_comparison["is_primary_policy"].astype(bool)].iloc[0]
    all_exec = crc_comparison.loc[
        crc_comparison["policy_type"].astype(str).eq("all_execute_baseline")
    ].iloc[0]
    ax.scatter(
        [float(primary["execution_coverage"])],
        [float(primary["conditional_failure_rate"])],
        marker="*",
        s=230,
        color="black",
        zorder=10,
        label="Locked test descriptive: primary group CRC α=0.05",
    )
    ax.annotate(
        f"primary group CRC\n({float(primary['execution_coverage']):.3f}, {float(primary['conditional_failure_rate']):.3f})",
        xy=(float(primary["execution_coverage"]), float(primary["conditional_failure_rate"])),
        xytext=(0.34, 0.16),
        textcoords="data",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax.scatter(
        [float(all_exec["execution_coverage"])],
        [float(all_exec["conditional_failure_rate"])],
        marker="s",
        s=110,
        color="#f58518",
        edgecolor="black",
        zorder=10,
        label="Locked test descriptive: all-execute baseline",
    )
    ax.annotate(
        f"all-execute\n({float(all_exec['execution_coverage']):.3f}, {float(all_exec['conditional_failure_rate']):.3f})",
        xy=(float(all_exec["execution_coverage"]), float(all_exec["conditional_failure_rate"])),
        xytext=(0.72, 0.34),
        textcoords="data",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Execution coverage (fraction of observations executed)")
    ax.set_ylabel("Empirical failure rate among executed calls (selective risk)")
    ax.set_title(
        "Risk–coverage curves: training-OOF model comparisons and locked-test descriptive points"
    )
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
    fig.text(
        0.5,
        0.01,
        "Training-OOF curves vary the threshold only for descriptive comparison; no threshold was "
        "selected on the locked test. Locked-test points are descriptive only.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 0.78, 1))
    _save_figure(fig, path)


def plot_category_failure_rates(frame: pd.DataFrame, path: Path) -> None:
    ordered = frame.sort_values("failure_rate", ascending=False).reset_index(drop=True)
    colors = [
        "#f58518" if bool(flag) else "#4c78a8"
        for flag in ordered["special_attention_flag"]
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(ordered))
    bars = ax.bar(x, ordered["failure_rate"].astype(float), color=colors, edgecolor="black", linewidth=0.5)
    overall_rate = float(ordered["y_loss_1"].sum() / ordered["n"].sum())
    ax.axhline(overall_rate, color="black", linestyle="--", linewidth=1.0, label=f"Overall locked-test failure rate ({overall_rate:.3f})")
    for bar, row in zip(bars, ordered.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{row.failure_rate:.3f}\n(n={int(row.n)}, fail={int(row.y_loss_1)})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["category"], rotation=30, ha="right")
    ax.set_ylim(0, min(1.0, float(ordered["failure_rate"].max()) + 0.18))
    ax.set_xlabel("Benchmark category")
    ax.set_ylabel("Failure rate (y_loss = 1)")
    ax.set_title("Locked-test failure rate by benchmark category (all 10 categories)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="#f58518", edgecolor="black", label="Special-attention category"),
        Patch(facecolor="#4c78a8", edgecolor="black", label="Other category"),
    ]
    handles.append(
        plt.Line2D([0], [0], color="black", linestyle="--", label=f"Overall failure rate ({overall_rate:.3f})")
    )
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    fig.tight_layout()
    _save_figure(fig, path)


def plot_category_execution_coverage(
    frame: pd.DataFrame,
    primary_overall_coverage: float,
    path: Path,
) -> None:
    categorical = frame.copy()
    categorical["category"] = pd.Categorical(
        categorical["category"], categories=CATEGORY_ORDER, ordered=True
    )
    ordered = categorical.sort_values("category").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(ordered))
    bars = ax.bar(
        x,
        ordered["execution_coverage"].astype(float),
        color="#4c78a8",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axhline(
        primary_overall_coverage,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"Overall primary-policy coverage ({primary_overall_coverage:.3f})",
    )
    for bar, row in zip(bars, ordered.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{row.execution_coverage:.3f}\n({int(row.executed_calls)}/{int(row.n)})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["category"], rotation=30, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Benchmark category")
    ax.set_ylabel("Execution coverage under primary group CRC (α = 0.05)")
    ax.set_title("Locked-test primary group-CRC execution coverage by category (all 10 categories)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    _save_figure(fig, path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_comparative_analysis() -> Dict[str, Any]:
    """Generate all comparison tables and figures from frozen artifacts."""
    before = snapshot_frozen_artifacts()
    verify_all_frozen_artifacts()

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_df = build_model_comparison()
    calibration_df = build_calibration_comparison()
    crc_df = build_crc_comparison()
    category_df = build_category_comparison()

    _write_csv(MODEL_COMPARISON_CSV, model_df)
    _write_csv(CALIBRATION_COMPARISON_CSV, calibration_df)
    _write_csv(CRC_COMPARISON_CSV, crc_df)
    _write_csv(CATEGORY_COMPARISON_CSV, category_df)

    oof_data = load_training_oof_scores()
    plot_model_comparison(model_df, MODEL_COMPARISON_PNG)
    plot_calibration_comparison(calibration_df, CALIBRATION_COMPARISON_PNG)
    plot_risk_coverage_curves(oof_data, crc_df, RISK_COVERAGE_PNG)
    plot_category_failure_rates(category_df, CATEGORY_FAILURE_RATES_PNG)
    primary = crc_df.loc[crc_df["is_primary_policy"].astype(bool)].iloc[0]
    plot_category_execution_coverage(
        category_df, float(primary["execution_coverage"]), CATEGORY_EXECUTION_COVERAGE_PNG
    )

    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError(
            f"Frozen Phase 2/3/4 artifacts changed during comparative analysis: {preservation}"
        )
    frozen_check = verify_all_frozen_artifacts()

    outputs = {
        "model_comparison_csv": _rel(MODEL_COMPARISON_CSV),
        "calibration_comparison_csv": _rel(CALIBRATION_COMPARISON_CSV),
        "crc_comparison_csv": _rel(CRC_COMPARISON_CSV),
        "category_comparison_csv": _rel(CATEGORY_COMPARISON_CSV),
        "model_comparison_png": _rel(MODEL_COMPARISON_PNG),
        "risk_coverage_curves_png": _rel(RISK_COVERAGE_PNG),
        "calibration_comparison_png": _rel(CALIBRATION_COMPARISON_PNG),
        "category_failure_rates_png": _rel(CATEGORY_FAILURE_RATES_PNG),
        "category_execution_coverage_png": _rel(CATEGORY_EXECUTION_COVERAGE_PNG),
    }
    summary: Dict[str, Any] = {
        "schema_version": "comparative_analysis_summary_v1",
        "run": "comparative_analysis_v1",
        "status": "passed",
        "row_counts": {
            "model_comparison": int(len(model_df)),
            "calibration_comparison": int(len(calibration_df)),
            "crc_comparison": int(len(crc_df)),
            "category_comparison": int(len(category_df)),
        },
        "definitions": {
            "model_comparison": (
                "Phase 2 grouped 5-fold CV on the training partition for LR/RF/LightGBM "
                "configurations A/B/C (9 rows)."
            ),
            "calibration_comparison": (
                "Phase 3 grouped-CV calibration metrics (raw/Platt/isotonic) plus "
                "locked-test descriptive metrics; raw and Platt from Phase 4 frozen "
                "evaluation, isotonic from retrospective application of the frozen "
                "Phase 3 isotonic candidate to frozen raw test probabilities."
            ),
            "raw_probability_descriptive_baseline": (
                "Descriptive comparator: execute iff raw uncalibrated LightGBM C "
                "probability <= the frozen primary group-CRC lambda. Not a "
                "calibrated CRC policy and not used for threshold selection."
            ),
            "crc_comparison": (
                "All-execute baseline, raw-probability descriptive baseline, and all "
                "four frozen group-level and row-level CRC thresholds from Phase 3/4; "
                "no threshold tuning on locked-test labels."
            ),
            "category_comparison": (
                "All 10 benchmark categories with split counts, locked-test failure "
                "rate, probability diagnostics (suppressed where flagged), and "
                "primary group-CRC coverage/failure diagnostics."
            ),
            "risk_coverage_curves": (
                "Curves for model comparisons use training OOF predictions only; "
                "locked-test primary-policy and all-execute points are descriptive "
                "and were not used to select thresholds."
            ),
        },
        "primary_policy": {
            "alpha": PRIMARY_ALPHA,
            "lambda": PRIMARY_LAMBDA,
            "loss_unit": GROUP_LOSS_UNIT,
            "execution_coverage": float(primary["execution_coverage"]),
            "executed_calls": int(primary["executed_calls"]),
            "executed_failures": int(primary["executed_failures"]),
        },
        "sources": {
            "model_comparison_source": _rel(PHASE2_MODEL_COMPARISON_CSV),
            "calibration_cv_source": _rel(PHASE3_CALIBRATION_COMPARISON_CSV),
            "phase4_calibration_source": _rel(PHASE4_CALIBRATION_METRICS_CSV),
            "phase4_crc_source": _rel(PHASE4_CRC_SENSITIVITY_CSV),
            "phase4_category_source": _rel(PHASE4_CATEGORY_DIAGNOSTICS_CSV),
            "isotonic_candidate_source": _rel(PHASE3_ISOTONIC_CALIBRATOR),
        },
        "outputs": {
            path: {
                "sha256": sha256_file(ROOT / path),
                "size_bytes": (ROOT / path).stat().st_size,
            }
            for path in outputs.values()
        },
        "preservation": {
            **preservation,
            "snapshot_before_count": len(before),
            "snapshot_after_count": len(after),
            "phase2_snapshot_files_checked": frozen_check["phase2_snapshot"][
                "n_files_checked"
            ],
            "phase3_manifest_artifacts_checked": frozen_check["phase3_manifest"][
                "n_artifacts_checked"
            ],
            "phase4_manifest_artifacts_checked": frozen_check["phase4_manifest"][
                "n_artifacts_checked"
            ],
            "frozen_files_snapshot_count": frozen_check[
                "frozen_files_snapshot_count"
            ],
        },
        "prohibitions": {
            "no_model_retraining": True,
            "no_calibrator_refitting": True,
            "no_threshold_tuning": True,
            "no_locked_test_threshold_selection": True,
            "no_phase2_phase3_phase4_modification": True,
        },
    }
    write_json(COMPARISON_SUMMARY_JSON, summary)
    return summary


def main() -> None:
    summary = run_comparative_analysis()
    print(
        "Comparative analysis passed: "
        f"model={summary['row_counts']['model_comparison']} rows, "
        f"calibration={summary['row_counts']['calibration_comparison']} rows, "
        f"crc={summary['row_counts']['crc_comparison']} rows, "
        f"category={summary['row_counts']['category_comparison']} rows, "
        f"frozen unchanged={summary['preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
