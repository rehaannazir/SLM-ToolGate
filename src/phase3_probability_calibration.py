"""Phase 3 pre-flight audit and probability calibration for LightGBM C.

The script is strictly training-OOF based for calibrator fitting/selection and
never uses calibration or locked-test labels for calibration. It also writes a
read-only methodological readiness audit covering frozen-input hashes, model
and prediction integrity, unresolved human adjudications, and the calibration
group-level exchangeability audit.
"""
from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sklearn_log_loss

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase3_common import (  # noqa: E402
    ADJUDICATION_QUEUE_CSV,
    CALIBRATION_PARTITION_GROUPS,
    CALIBRATION_PARTITION_ROWS,
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256,
    EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_LIGHTGBM_C_OOF_SHA256,
    EXPECTED_SPLIT_SHA256,
    FEATURE_CONFIG_C,
    FEATURE_CONFIGS_MANIFEST_JSON,
    GROUP_AUDIT_JSON,
    GROUP_COLUMN,
    GROUP_SUMMARY_CSV,
    LABEL_POLICY_DECISIONS_MD,
    LIGHTGBM_CALIBRATION_PREDICTIONS_CSV,
    LIGHTGBM_C_MODEL,
    LIGHTGBM_DIR,
    LIGHTGBM_FEATURE_LISTS_JSON,
    LIGHTGBM_FOLD_ASSIGNMENTS_CSV,
    LIGHTGBM_HASHES_JSON,
    LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV,
    LIGHTGBM_MODEL_METADATA_JSON,
    LIGHTGBM_OOF_CSV,
    LIGHTGBM_SELECTED_HYPERPARAMS_JSON,
    LOG_LOSS_EPS,
    MODEL_ALGORITHM,
    MODEL_ALGORITHM_DISPLAY,
    MODEL_CONFIG,
    MULTI_GROUP_CSV,
    OFFICIAL_COHORT_CSV,
    PHASE2_SNAPSHOT_JSON,
    PHASE3_DIR,
    PHASE3_MODELS_DIR,
    PHASE3_REPORTS_DIR,
    PREFLIGHT_AUDIT_JSON,
    READINESS_REPORT,
    SPARSE_CATEGORIES,
    SPLIT_CSV,
    TARGET_COLUMN,
    TRAIN_PARTITION_ROWS,
    assert_finite_unit_interval,
    assert_no_label_columns,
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

# ---------------------------------------------------------------------------
# Phase 3 calibration artifact paths
# ---------------------------------------------------------------------------
CALIBRATOR_METADATA_JSON = PHASE3_DIR / "selected_calibrator_metadata.json"
CALIBRATION_CV_FOLDS_CSV = PHASE3_DIR / "calibration_cv_fold_assignments.csv"
CALIBRATION_CV_PREDICTIONS_CSV = PHASE3_DIR / "calibration_cv_predictions.csv"
CALIBRATION_CV_FOLD_METRICS_CSV = PHASE3_DIR / "calibration_cv_fold_metrics.csv"
CALIBRATION_METHOD_COMPARISON_CSV = PHASE3_DIR / "calibration_method_comparison.csv"
CALIBRATION_RELIABILITY_CURVES_CSV = PHASE3_DIR / "calibration_reliability_curves.csv"
RAW_CALIBRATION_PREDICTIONS_CSV = PHASE3_DIR / "raw_calibration_predictions.csv"
CALIBRATED_CALIBRATION_PREDICTIONS_CSV = (
    PHASE3_DIR / "calibrated_calibration_predictions.csv"
)
RAW_LOCKED_TEST_PREDICTIONS_CSV = PHASE3_DIR / "raw_locked_test_predictions.csv"
CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV = (
    PHASE3_DIR / "calibrated_locked_test_predictions.csv"
)
CALIBRATION_RELIABILITY_PNG = (
    PHASE3_REPORTS_DIR / "calibration_reliability_diagram.png"
)
SELECTED_CALIBRATOR_MODEL = PHASE3_MODELS_DIR / "selected_calibrator.joblib"
RAW_CALIBRATOR_MODEL = PHASE3_MODELS_DIR / "raw_calibrator.joblib"
PLATT_CALIBRATOR_MODEL = PHASE3_MODELS_DIR / "platt_calibrator.joblib"
ISOTONIC_CALIBRATOR_MODEL = PHASE3_MODELS_DIR / "isotonic_calibrator.joblib"

METHOD_KEYS: List[str] = ["raw", "platt", "isotonic"]
METHOD_DISPLAY: Dict[str, str] = {
    "raw": "Raw predicted probabilities (no calibration)",
    "platt": "Platt Scaling",
    "isotonic": "Isotonic Regression",
}
ECE_N_BINS = 10
SELECTION_RULE_TEXT = (
    "Lowest grouped-CV pooled Brier score; tie-break lower pooled log loss, "
    "then lower pooled ECE, then fixed method order raw < platt < isotonic."
)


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
# Calibrator implementations
# ---------------------------------------------------------------------------
class RawCalibrator:
    """Identity calibrator that only verifies/clips probabilities to [0, 1]."""

    def __init__(self, clip_min: float = 0.0, clip_max: float = 1.0) -> None:
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)

    def fit(self, raw_probabilities: Sequence[float], y: Sequence[int]) -> "RawCalibrator":
        raw = assert_finite_unit_interval(
            raw_probabilities, context="RawCalibrator.fit raw_probabilities"
        )
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        if len(raw) != len(y_arr):
            raise ValueError("RawCalibrator.fit length mismatch")
        if len(raw) == 0:
            raise ValueError("RawCalibrator.fit requires non-empty data")
        self.n_fit_rows_ = int(len(raw))
        return self

    def predict(self, raw_probabilities: Sequence[float]) -> np.ndarray:
        raw = assert_finite_unit_interval(
            raw_probabilities, context="RawCalibrator.predict raw_probabilities"
        )
        out = np.clip(raw, self.clip_min, self.clip_max)
        return assert_finite_unit_interval(out, context="RawCalibrator output")

    def fitted_summary(self) -> Dict[str, Any]:
        return {
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "n_fit_rows": int(getattr(self, "n_fit_rows_", 0)),
        }


class StablePlattCalibrator:
    """Numerically stable Platt scaling via logistic regression on log-odds.

    Raw probabilities are clipped to ``[eps, 1 - eps]`` before the logit
    transform to prevent infinities at 0/1. The logistic model is fitted on
    the training OOF data only and maps scores monotonically into [0, 1].
    """

    def __init__(
        self,
        *,
        eps: float = 1e-6,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < eps < 0.5):
            raise ValueError("eps must lie in (0, 0.5)")
        if C <= 0:
            raise ValueError("C must be positive")
        self.eps = float(eps)
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def _clip(self, values: Sequence[float]) -> np.ndarray:
        arr = assert_finite_unit_interval(values, context="StablePlattCalibrator input")
        return np.clip(arr, self.eps, 1.0 - self.eps)

    def _logit(self, values: Sequence[float]) -> np.ndarray:
        clipped = self._clip(values)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, raw_probabilities: Sequence[float], y: Sequence[int]) -> "StablePlattCalibrator":
        raw = assert_finite_unit_interval(
            raw_probabilities, context="StablePlattCalibrator.fit raw_probabilities"
        )
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        if len(raw) != len(y_arr):
            raise ValueError("StablePlattCalibrator.fit length mismatch")
        if set(np.unique(y_arr)) != {0, 1}:
            raise ValueError("StablePlattCalibrator.fit requires both classes")
        z = self._logit(raw).reshape(-1, 1)
        self.model_ = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model_.fit(z, y_arr)
        self.coef_ = float(self.model_.coef_[0, 0])
        self.intercept_ = float(self.model_.intercept_[0])
        self.n_fit_rows_ = int(len(raw))
        self.n_positive_ = int(y_arr.sum())
        return self

    def predict(self, raw_probabilities: Sequence[float]) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("StablePlattCalibrator must be fitted before predict")
        z = self._logit(raw_probabilities).reshape(-1, 1)
        out = self.model_.predict_proba(z)[:, 1]
        out = np.clip(np.asarray(out, dtype=float), 0.0, 1.0)
        return assert_finite_unit_interval(out, context="StablePlattCalibrator output")

    def fitted_summary(self) -> Dict[str, Any]:
        return {
            "input_transform": "logit(clip(p, eps, 1-eps))",
            "link": "logistic",
            "eps": self.eps,
            "C": self.C,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "coefficient": float(getattr(self, "coef_", np.nan)),
            "intercept": float(getattr(self, "intercept_", np.nan)),
            "n_fit_rows": int(getattr(self, "n_fit_rows_", 0)),
            "n_fit_positive": int(getattr(self, "n_positive_", 0)),
        }


class IsotonicCalibrator:
    """Isotonic regression with explicit out-of-range clipping."""

    def __init__(self, clip_min: float = 0.0, clip_max: float = 1.0) -> None:
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)

    def fit(self, raw_probabilities: Sequence[float], y: Sequence[int]) -> "IsotonicCalibrator":
        raw = assert_finite_unit_interval(
            raw_probabilities, context="IsotonicCalibrator.fit raw_probabilities"
        )
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        if len(raw) != len(y_arr):
            raise ValueError("IsotonicCalibrator.fit length mismatch")
        if len(raw) == 0:
            raise ValueError("IsotonicCalibrator.fit requires non-empty data")
        self.model_ = IsotonicRegression(
            y_min=self.clip_min,
            y_max=self.clip_max,
            increasing=True,
            out_of_bounds="clip",
        )
        self.model_.fit(raw, y_arr)
        self.n_fit_rows_ = int(len(raw))
        return self

    def predict(self, raw_probabilities: Sequence[float]) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("IsotonicCalibrator must be fitted before predict")
        raw = assert_finite_unit_interval(raw_probabilities, context="IsotonicCalibrator input")
        # Explicitly clip inputs into the calibration score range before
        # applying the monotone map; unsafe/extrapolated values saturate.
        clipped_input = np.clip(raw, self.clip_min, self.clip_max)
        out = np.asarray(self.model_.predict(clipped_input), dtype=float)
        out = np.clip(out, self.clip_min, self.clip_max)
        return assert_finite_unit_interval(out, context="IsotonicCalibrator output")

    def fitted_summary(self) -> Dict[str, Any]:
        model = getattr(self, "model_", None)
        x_thresholds = (
            np.asarray(model.X_thresholds_, dtype=float)
            if model is not None and hasattr(model, "X_thresholds_")
            else np.asarray([], dtype=float)
        )
        y_thresholds = (
            np.asarray(model.y_thresholds_, dtype=float)
            if model is not None and hasattr(model, "y_thresholds_")
            else np.asarray([], dtype=float)
        )
        return {
            "out_of_bounds": "clip",
            "input_clip_min": self.clip_min,
            "input_clip_max": self.clip_max,
            "output_clip_min": self.clip_min,
            "output_clip_max": self.clip_max,
            "increasing": True,
            "y_min": self.clip_min,
            "y_max": self.clip_max,
            "n_thresholds": int(len(x_thresholds)),
            "x_min": float(x_thresholds.min()) if len(x_thresholds) else None,
            "x_max": float(x_thresholds.max()) if len(x_thresholds) else None,
            "y_min_fitted": float(y_thresholds.min()) if len(y_thresholds) else None,
            "y_max_fitted": float(y_thresholds.max()) if len(y_thresholds) else None,
            "n_fit_rows": int(getattr(self, "n_fit_rows_", 0)),
        }


# Make pickled calibrators importable regardless of whether this file is run as
# a script (__main__) or imported as phase3_probability_calibration. When run
# as a script, register this module under its importable name so pickle can
# resolve the class objects.
if __name__ == "__main__":
    sys.modules.setdefault("phase3_probability_calibration", sys.modules[__name__])
for _calibrator_class in (RawCalibrator, StablePlattCalibrator, IsotonicCalibrator):
    _calibrator_class.__module__ = "phase3_probability_calibration"


def make_calibrator(method_key: str) -> Any:
    if method_key == "raw":
        return RawCalibrator()
    if method_key == "platt":
        return StablePlattCalibrator()
    if method_key == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unknown calibration method: {method_key}")


def fit_calibrator(method_key: str, raw_probabilities: Sequence[float], y: Sequence[int]) -> Any:
    calibrator = make_calibrator(method_key)
    calibrator.fit(raw_probabilities, y)
    return calibrator


def apply_calibrator(calibrator: Any, raw_probabilities: Sequence[float]) -> np.ndarray:
    raw = assert_finite_unit_interval(raw_probabilities, context="apply_calibrator input")
    out = np.asarray(calibrator.predict(raw), dtype=float)
    return assert_finite_unit_interval(out, context="apply_calibrator output")


# ---------------------------------------------------------------------------
# Calibration metrics, ECE binning, reliability curves
# ---------------------------------------------------------------------------
def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = assert_finite_unit_interval(y_prob, context="brier_score probabilities")
    if len(y) != len(p):
        raise ValueError("brier_score length mismatch")
    return float(np.mean((p - y) ** 2))


def log_loss_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = assert_finite_unit_interval(y_prob, context="log_loss_score probabilities")
    if len(y) != len(p):
        raise ValueError("log_loss_score length mismatch")
    p_clipped = np.clip(p, LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS)
    return float(sklearn_log_loss(y, p_clipped, labels=[0, 1]))


def reliability_bins(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = ECE_N_BINS,
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = assert_finite_unit_interval(y_prob, context="reliability_bins probabilities")
    if len(y) != len(p):
        raise ValueError("reliability_bins length mismatch")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    bin_idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    n = len(p)
    rows: List[Dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        lower = b / n_bins
        upper = (b + 1) / n_bins
        if count:
            mean_pred = float(p[mask].mean())
            observed = float(y[mask].mean())
            gap = observed - mean_pred
        else:
            mean_pred = np.nan
            observed = np.nan
            gap = np.nan
        rows.append(
            {
                "bin_index": b,
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "bin_label": (
                    f"[{lower:.1f}, {upper:.1f}]"
                    if b == n_bins - 1
                    else f"[{lower:.1f}, {upper:.1f})"
                ),
                "n": count,
                "fraction": float(count / n) if n else 0.0,
                "mean_predicted_probability": mean_pred,
                "observed_failure_rate": observed,
                "calibration_gap": gap,
                "abs_calibration_gap": abs(gap) if count else np.nan,
                "ece_contribution": abs(gap) * count / n if count else 0.0,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = ECE_N_BINS,
) -> float:
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    return float(bins["ece_contribution"].sum())


def calibration_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = ECE_N_BINS,
) -> Dict[str, float]:
    return {
        "brier_score": brier_score(y_true, y_prob),
        "log_loss": log_loss_score(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
    }


# ---------------------------------------------------------------------------
# Pre-flight audit + readiness report
# ---------------------------------------------------------------------------
def build_group_exchangeability_audit(
    cal_frame: pd.DataFrame,
    *,
    include_calibrated: bool = False,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Summarize calibration near-duplicate groups and within-group variation."""
    required = {"id", GROUP_COLUMN, TARGET_COLUMN, "raw_probability"}
    missing = required - set(cal_frame.columns)
    if missing:
        raise ValueError(f"Missing columns for group audit: {sorted(missing)}")
    if include_calibrated and "calibrated_probability" not in cal_frame.columns:
        raise ValueError("calibrated_probability required when include_calibrated=True")
    frame = cal_frame.copy()
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    group_rows: List[Dict[str, Any]] = []
    mixed_details: List[Dict[str, Any]] = []
    for group_id, group in frame.groupby(GROUP_COLUMN, sort=True):
        n = int(len(group))
        labels = group[TARGET_COLUMN].astype(int)
        raw = group["raw_probability"].to_numpy(dtype=float)
        row: Dict[str, Any] = {
            "group_id": str(group_id),
            "n_rows": n,
            "ids": ";".join(group["id"].astype(str).tolist()),
            TARGET_COLUMN + "_0": int((labels == 0).sum()),
            TARGET_COLUMN + "_1": int((labels == 1).sum()),
            "labels": ";".join(str(int(v)) for v in labels.tolist()),
            "mixed_y_loss_labels": bool(labels.nunique() > 1),
            "raw_min": float(raw.min()),
            "raw_max": float(raw.max()),
            "raw_range": float(raw.max() - raw.min()),
            "raw_std": float(raw.std(ddof=0)),
            "raw_mean": float(raw.mean()),
        }
        if include_calibrated:
            calibrated = group["calibrated_probability"].to_numpy(dtype=float)
            row.update(
                {
                    "calibrated_min": float(calibrated.min()),
                    "calibrated_max": float(calibrated.max()),
                    "calibrated_range": float(calibrated.max() - calibrated.min()),
                    "calibrated_std": float(calibrated.std(ddof=0)),
                    "calibrated_mean": float(calibrated.mean()),
                }
            )
        group_rows.append(row)
        if n > 1:
            detail = {
                "group_id": str(group_id),
                "n_rows": n,
                "ids": group["id"].astype(str).tolist(),
                "y_loss_labels": [int(v) for v in labels.tolist()],
                "mixed_y_loss_labels": bool(labels.nunique() > 1),
                "raw_min": float(raw.min()),
                "raw_max": float(raw.max()),
                "raw_range": float(raw.max() - raw.min()),
            }
            if include_calibrated:
                calibrated = group["calibrated_probability"].to_numpy(dtype=float)
                detail.update(
                    {
                        "calibrated_min": float(calibrated.min()),
                        "calibrated_max": float(calibrated.max()),
                        "calibrated_range": float(
                            calibrated.max() - calibrated.min()
                        ),
                    }
                )
            mixed_details.append(detail) if bool(labels.nunique() > 1) else None
    summary = pd.DataFrame(group_rows)
    sizes = summary["n_rows"].astype(int)
    multi = summary[sizes > 1]
    mixed = summary[summary["mixed_y_loss_labels"].astype(bool)]

    def describe(values: Sequence[float]) -> Dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return {
                "n": 0,
                "min": None,
                "q25": None,
                "median": None,
                "q75": None,
                "max": None,
                "mean": None,
                "std": None,
                "n_gt_0": 0,
                "n_gt_1e-12": 0,
            }
        return {
            "n": int(arr.size),
            "min": float(arr.min()),
            "q25": float(np.quantile(arr, 0.25)),
            "median": float(np.quantile(arr, 0.50)),
            "q75": float(np.quantile(arr, 0.75)),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "n_gt_0": int((arr > 0).sum()),
            "n_gt_1e-12": int((arr > 1e-12).sum()),
        }

    size_distribution = {
        str(int(size)): int(count)
        for size, count in sizes.value_counts().sort_index().items()
    }
    audit: Dict[str, Any] = {
        "audit_version": "phase3_group_exchangeability_audit_v1",
        "partition": "calibration",
        "group_key": GROUP_COLUMN,
        "n_rows": int(len(frame)),
        "n_unique_groups": int(summary["group_id"].nunique()),
        "n_multi_member_groups": int((sizes > 1).sum()),
        "n_rows_in_multi_member_groups": int(multi["n_rows"].sum()),
        "max_group_size": int(sizes.max()),
        "group_size_distribution": size_distribution,
        "n_singleton_groups": int((sizes == 1).sum()),
        "n_groups_with_multiple_observations": int((sizes > 1).sum()),
        "n_groups_with_mixed_y_loss_labels": int(len(mixed)),
        "mixed_label_group_ids": mixed["group_id"].astype(str).tolist(),
        "mixed_label_groups": mixed_details,
        "within_group_raw_score_range": {
            "all_groups": describe(summary["raw_range"].to_numpy(dtype=float)),
            "multi_member_groups": describe(multi["raw_range"].to_numpy(dtype=float)),
            "single_member_groups": describe(
                summary.loc[sizes == 1, "raw_range"].to_numpy(dtype=float)
            ),
        },
        "within_group_loss_variation": {
            "n_groups_with_mixed_labels": int(len(mixed)),
            "fraction_multi_member_groups_with_mixed_labels": (
                float(len(mixed) / len(multi)) if len(multi) else 0.0
            ),
            "mixed_label_group_ids": mixed["group_id"].astype(str).tolist(),
        },
        "score_and_loss_vary_within_groups": bool(
            len(mixed) > 0
            and (multi["raw_range"].to_numpy(dtype=float) > 0).any()
        ),
        "exchangeability_assessment": {
            "row_level_exchangeability_established": False,
            "row_level_guarantee_caveat": (
                "The locked split is group-disjoint, but multi-row near-duplicate "
                "groups remain within the calibration partition. Rows in those "
                "groups are not independent, so row-level CRC lacks an "
                "unqualified finite-sample exchangeability guarantee."
            ),
            "defensible_alternative_unit": "near_duplicate_groups",
            "group_level_alternative": (
                "Define group-level bounded loss L_g(lambda) = mean_{i in g}"
                "(1[p_i <= lambda] * y_loss_i), with groups as calibration units. "
                "This targets the group-uniform expected within-group executed-"
                "failure fraction and requires exchangeable independent groups, "
                "not independent rows; it is not automatically a row-weighted "
                "or conditional failure-rate guarantee."
            ),
            "recommended_reporting": (
                "Report the prespecified row-level CRC formula and also the "
                "group-unit CRC alternative explicitly; do not silently replace "
                "the row estimand."
            ),
        },
    }
    if include_calibrated:
        audit["within_group_calibrated_score_range"] = {
            "all_groups": describe(summary["calibrated_range"].to_numpy(dtype=float)),
            "multi_member_groups": describe(
                multi["calibrated_range"].to_numpy(dtype=float)
            ),
            "single_member_groups": describe(
                summary.loc[sizes == 1, "calibrated_range"].to_numpy(dtype=float)
            ),
        }
        audit["score_and_loss_vary_within_groups"] = bool(
            len(mixed) > 0
            and (multi["raw_range"].to_numpy(dtype=float) > 0).any()
            and (multi["calibrated_range"].to_numpy(dtype=float) > 0).any()
        )
        audit["calibrated_scores_included"] = True
    else:
        audit["calibrated_scores_included"] = False
    return audit, summary


def _load_selected_raw_predictions(
    path: Path,
    *,
    expected_sha: str,
    partition: str,
    expected_columns: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    verify_frozen_hashes()
    sha = sha256_file(path)
    if sha != expected_sha:
        raise ValueError(f"Unexpected Phase 2 prediction hash for {path}: {sha}")
    frame = pd.read_csv(path, float_precision="round_trip")
    assert_no_label_columns(frame.columns, context=str(path))
    if list(frame.columns) != list(expected_columns):
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    if set(frame["algorithm"]) != {MODEL_ALGORITHM}:
        raise ValueError(f"Unexpected algorithm values in {path}")
    if set(frame["config"]) != {"A", "B", "C"}:
        raise ValueError(f"Unexpected config values in {path}")
    sub = frame[frame["config"].eq(MODEL_CONFIG)].reset_index(drop=True)
    if len(sub) != len(load_split_roles().query("role == @partition")):
        raise ValueError(f"Unexpected row count for config C in {path}")
    if not sub["id"].is_unique:
        raise ValueError(f"Duplicate IDs in config C of {path}")
    expected_ids = load_split_roles().query("role == @partition")["id"].tolist()
    if sub["id"].tolist() != expected_ids:
        raise ValueError(f"IDs do not align exactly with {partition} partition: {path}")
    prob = assert_finite_unit_interval(
        sub["raw_probability"].to_numpy(dtype=float),
        context=f"{partition} raw probabilities",
    )
    sub = sub.assign(raw_probability=prob)
    info = {
        "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "sha256": sha,
        "expected_sha256": expected_sha,
        "rows_total_file": int(len(frame)),
        "rows_config_C": int(len(sub)),
        "columns": list(frame.columns),
        "label_columns_present": False,
        "ids_align_partition_exactly": True,
        "probabilities_finite_0_1": True,
        "test_labels_loaded": False if partition == "test" else None,
    }
    return frame, sub, info


def run_preflight_audit(*, write_readiness: bool = True) -> Dict[str, Any]:
    """Run all Phase 3 pre-flight checks and write audit/readiness artifacts."""
    ensure_phase3_directories()
    frozen_hashes = verify_frozen_hashes()
    split = load_split_roles()
    cohort_meta = load_cohort_metadata()

    # 1-2. Model file + frozen model hash + feature configuration match.
    model_exists = LIGHTGBM_C_MODEL.exists()
    model_sha = sha256_file(LIGHTGBM_C_MODEL) if model_exists else None
    loaded_model = joblib.load(LIGHTGBM_C_MODEL) if model_exists else None
    model_meta = read_json(LIGHTGBM_MODEL_METADATA_JSON)
    feature_lists = read_json(LIGHTGBM_FEATURE_LISTS_JSON)
    feature_manifest = read_json(FEATURE_CONFIGS_MANIFEST_JSON)
    model_meta_features = list(model_meta["configs"][MODEL_CONFIG]["features"])
    feature_lists_c = list(feature_lists[MODEL_CONFIG])
    manifest_features_c = list(
        feature_manifest["configurations"][MODEL_CONFIG]["features"]
    )
    pipeline_features = (
        list(loaded_model.named_steps["preprocess"].feature_names_in_)
        if loaded_model is not None
        and "preprocess" in getattr(loaded_model, "named_steps", {})
        else []
    )
    feature_config_exact = (
        model_meta_features == list(FEATURE_CONFIG_C)
        and feature_lists_c == list(FEATURE_CONFIG_C)
        and manifest_features_c == list(FEATURE_CONFIG_C)
        and pipeline_features == list(FEATURE_CONFIG_C)
    )
    if model_exists:
        model_metadata_sha = model_meta["configs"][MODEL_CONFIG]["model_sha256"]
        model_hash_matches_metadata = model_sha == model_metadata_sha
    else:
        model_hash_matches_metadata = False

    train_ids = split.loc[split["role"].eq("train"), "id"].tolist()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    test_ids = split.loc[split["role"].eq("test"), "id"].tolist()

    # 2/5/6. OOF labels, IDs, probabilities.
    oof_sha = sha256_file(LIGHTGBM_OOF_CSV)
    oof_all = pd.read_csv(LIGHTGBM_OOF_CSV, float_precision="round_trip")
    oof = oof_all[oof_all["config"].eq(MODEL_CONFIG)].reset_index(drop=True)
    train_labels = load_partition_labels_safe("train")
    assert_finite_unit_interval(oof["raw_probability"].to_numpy(dtype=float), context="oof")
    oof_labels_present = TARGET_COLUMN in oof.columns
    oof_labels_match_train = bool(
        oof_labels_present
        and oof["y_loss"].astype(int).tolist()
        == [train_labels[i] for i in oof["id"].tolist()]
    )
    fold_file = pd.read_csv(LIGHTGBM_FOLD_ASSIGNMENTS_CSV, dtype={"id": str})
    if fold_file["id"].tolist() != train_ids:
        raise ValueError("Fold assignments IDs do not align with train partition")
    oof_fold_alignment = bool(
        oof["id"].tolist() == train_ids
        and oof["fold_id"].astype(int).tolist()
        == fold_file["fold"].astype(int).tolist()
        and oof["y_loss"].astype(int).tolist()
        == fold_file["y_loss"].astype(int).tolist()
    )

    # 3/4/5/6. Calibration and locked-test prediction files.
    _, cal_c, cal_pred_info = _load_selected_raw_predictions(
        LIGHTGBM_CALIBRATION_PREDICTIONS_CSV,
        expected_sha=EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256,
        partition="calibration",
        expected_columns=["algorithm", "config", "id", "raw_probability"],
    )
    _, test_c, test_pred_info = _load_selected_raw_predictions(
        LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV,
        expected_sha=EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256,
        partition="test",
        expected_columns=["algorithm", "config", "id", "raw_probability"],
    )

    # 7. Frozen inputs and selected model metadata.
    if oof_sha != EXPECTED_LIGHTGBM_C_OOF_SHA256:
        raise ValueError("Unexpected LightGBM OOF SHA-256")
    if model_sha != EXPECTED_LIGHTGBM_C_MODEL_SHA256:
        raise ValueError("Unexpected LightGBM C model SHA-256")

    # 8. Unresolved adjudication audit against cohort IDs (no label changes).
    queue = pd.read_csv(
        ADJUDICATION_QUEUE_CSV, dtype=str, keep_default_na=False
    )
    cohort_ids = set(cohort_meta["id"].astype(str))
    split_ids_all = set(split["id"].astype(str))
    queue_ids = queue["id"].astype(str).tolist()
    intersection_cohort = sorted(set(queue_ids) & cohort_ids)
    intersection_split = sorted(set(queue_ids) & split_ids_all)
    human_cols = ["human_final_decision", "human_reviewer_notes"]
    blank_human_cols = {
        column: bool(queue[column].astype(str).str.strip().eq("").all())
        for column in human_cols
    }
    queue_records = [
        {
            "id": str(row["id"]),
            "evaluation_type": str(row["evaluation_type"]),
            "current_loss": str(row["current_loss"]),
            "ai_review_verdict": str(row["ai_review_verdict"]),
            "in_primary_cohort": bool(str(row["id"]) in cohort_ids),
            "in_locked_split": bool(str(row["id"]) in split_ids_all),
        }
        for _, row in queue.iterrows()
    ]
    unresolved_audit = {
        "queue_path": str(ADJUDICATION_QUEUE_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "queue_sha256": sha256_file(ADJUDICATION_QUEUE_CSV),
        "policy_decisions_path": str(LABEL_POLICY_DECISIONS_MD.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "policy_decisions_sha256": sha256_file(LABEL_POLICY_DECISIONS_MD),
        "n_queue_records": int(len(queue)),
        "n_unresolved_queue_records": int(
            (queue["human_final_decision"].astype(str).str.strip().eq("")).sum()
        ),
        "human_decision_columns_all_blank": blank_human_cols,
        "queue_ids": queue_ids,
        "intersection_with_primary_cohort": intersection_cohort,
        "intersection_with_locked_split": intersection_split,
        "simple_363_in_primary_cohort": bool("simple_363" in cohort_ids),
        "simple_363_in_locked_split": bool("simple_363" in split_ids_all),
        "unresolved_intersect_primary_cohort": bool(len(intersection_cohort) > 0),
        "crc_results_provisional_due_to_label_intersection": bool(
            len(intersection_cohort) > 0
        ),
        "possible_effect_if_later_relabelled": (
            "If a future versioned adjudication changes a cohort label, the "
            "affected row(s) would alter training/calibration labels and require "
            "re-freezing/re-validation; current Phase 3 CRC uses unmodified frozen labels."
        ),
        "records": queue_records,
    }

    # 9. Group-level exchangeability audit using calibration labels (safe loader)
    # and calibration raw predictions. Test labels are never loaded.
    cal_labels = load_partition_labels_safe("calibration")
    cal_meta = cohort_meta[cohort_meta["id"].isin(cal_ids)].copy()
    if cal_meta["id"].tolist() != cal_ids:
        cal_meta = cal_meta.set_index("id").loc[cal_ids].reset_index()
    cal_frame = cal_c[["id", "raw_probability"]].copy()
    cal_frame = cal_frame.merge(
        cal_meta[["id", GROUP_COLUMN, "category_short"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    cal_frame[TARGET_COLUMN] = cal_frame["id"].map(cal_labels).astype(int)
    group_audit_raw, group_summary_raw = build_group_exchangeability_audit(
        cal_frame, include_calibrated=False
    )
    if group_audit_raw["n_rows"] != CALIBRATION_PARTITION_ROWS:
        raise ValueError("Unexpected calibration row count in group audit")
    if group_audit_raw["n_unique_groups"] != CALIBRATION_PARTITION_GROUPS:
        raise ValueError("Unexpected calibration group count in group audit")

    # Phase 2 snapshot before any Phase 3 training/writing (phase3 files already
    # exist only as this script's outputs).
    existing_snapshot_path = PHASE2_SNAPSHOT_JSON
    if existing_snapshot_path.exists():
        # If a previous run wrote a snapshot, compare it first and reuse only if
        # all preserved files still match. Fresh capture is authoritative.
        previous = read_json(existing_snapshot_path)
        current_snapshot = snapshot_phase2_artifacts()
        if previous != current_snapshot:
            raise ValueError(
                "Existing Phase 2 snapshot differs from current Phase 2 artifacts"
            )
        snapshot = current_snapshot
    else:
        snapshot = snapshot_phase2_artifacts()
    write_json(PHASE2_SNAPSHOT_JSON, snapshot)

    checks_all_passed = bool(
        frozen_hashes["dataset_sha256"] == EXPECTED_DATASET_SHA256
        and frozen_hashes["split_sha256"] == EXPECTED_SPLIT_SHA256
        and frozen_hashes["fold_assignments_sha256"] == EXPECTED_FOLD_ASSIGNMENTS_SHA256
        and model_exists
        and loaded_model is not None
        and model_sha == EXPECTED_LIGHTGBM_C_MODEL_SHA256
        and model_hash_matches_metadata
        and feature_config_exact
        and oof_sha == EXPECTED_LIGHTGBM_C_OOF_SHA256
        and oof_labels_present
        and oof_labels_match_train
        and oof_fold_alignment
        and len(oof) == TRAIN_PARTITION_ROWS
        and oof["id"].tolist() == train_ids
        and cal_pred_info["ids_align_partition_exactly"]
        and test_pred_info["ids_align_partition_exactly"]
        and not unresolved_audit["unresolved_intersect_primary_cohort"]
    )
    if not checks_all_passed:
        raise RuntimeError("Phase 3 pre-flight checks failed")

    preflight: Dict[str, Any] = {
        "audit_version": "phase3_preflight_v1",
        "timestamp_date": "2026-12-29",
        "frozen_inputs": frozen_hashes,
        "selected_model": {
            "algorithm": MODEL_ALGORITHM_DISPLAY,
            "config": MODEL_CONFIG,
            "path": str(LIGHTGBM_C_MODEL.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "exists": model_exists,
            "loads_successfully": bool(loaded_model is not None),
            "sha256": model_sha,
            "expected_sha256": EXPECTED_LIGHTGBM_C_MODEL_SHA256,
            "matches_expected_and_metadata": bool(model_hash_matches_metadata),
            "estimator_class": (
                loaded_model.named_steps["classifier"].__class__.__name__
                if loaded_model is not None
                else None
            ),
            "pipeline_steps": (
                list(loaded_model.named_steps.keys())
                if loaded_model is not None
                else []
            ),
            "selected_hyperparameters_path": str(
                LIGHTGBM_SELECTED_HYPERPARAMS_JSON.resolve().relative_to(ROOT.resolve())
            ).replace("\\", "/"),
            "selected_hyperparameters_sha256": sha256_file(
                LIGHTGBM_SELECTED_HYPERPARAMS_JSON
            ),
            "retrained_in_phase3": False,
        },
        "feature_configuration_C": {
            "exact_match_all_sources": feature_config_exact,
            "canonical_features": list(FEATURE_CONFIG_C),
            "n_features": len(FEATURE_CONFIG_C),
            "model_metadata_features": model_meta_features,
            "feature_lists_C": feature_lists_c,
            "feature_config_manifest_C": manifest_features_c,
            "model_pipeline_features": pipeline_features,
            "artifact_paths": {
                "model_metadata": str(LIGHTGBM_MODEL_METADATA_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "feature_lists": str(LIGHTGBM_FEATURE_LISTS_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "feature_config_manifest": str(FEATURE_CONFIGS_MANIFEST_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            },
        },
        "predictions": {
            "oof_training": {
                "path": str(LIGHTGBM_OOF_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "sha256": oof_sha,
                "expected_sha256": EXPECTED_LIGHTGBM_C_OOF_SHA256,
                "rows_config_C": int(len(oof)),
                "columns": list(oof.columns),
                "actual_labels_present": True,
                "labels_match_training_partition": oof_labels_match_train,
                "ids_unique": bool(oof["id"].is_unique),
                "ids_match_training_partition_exactly": bool(
                    oof["id"].tolist() == train_ids
                ),
                "fold_ids_match_shared_folds": oof_fold_alignment,
                "probabilities_finite_0_1": True,
            },
            "calibration": cal_pred_info,
            "locked_test": test_pred_info,
        },
        "unresolved_adjudications": unresolved_audit,
        "group_exchangeability_pre_calibration": group_audit_raw,
        "phase2_artifact_snapshot": {
            "path": str(PHASE2_SNAPSHOT_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "n_files": len(snapshot),
            "sha256_of_snapshot_file": sha256_file(PHASE2_SNAPSHOT_JSON),
            "all_expected_files_present": bool(len(snapshot) > 0),
        },
        "test_labels_loaded_in_preflight": False,
        "test_performance_computed": False,
        "all_checks_passed": checks_all_passed,
    }
    write_json(PREFLIGHT_AUDIT_JSON, preflight)
    write_json(GROUP_AUDIT_JSON, group_audit_raw)
    write_csv = lambda path, frame: _write_csv(path, frame)
    write_csv(GROUP_SUMMARY_CSV, group_summary_raw)
    if write_readiness:
        READINESS_REPORT.parent.mkdir(parents=True, exist_ok=True)
        READINESS_REPORT.write_text(
            render_readiness_report(preflight, group_audit_raw, unresolved_audit),
            encoding="utf-8",
        )
    return preflight


def _fmt_optional(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_readiness_report(
    preflight: Mapping[str, Any],
    group_audit: Mapping[str, Any],
    unresolved: Mapping[str, Any],
) -> str:
    model = preflight["selected_model"]
    features = preflight["feature_configuration_C"]
    preds = preflight["predictions"]
    raw_range = group_audit["within_group_raw_score_range"]
    multi_range = raw_range["multi_member_groups"]
    all_range = raw_range["all_groups"]
    lines: List[str] = []
    lines.extend(
        [
            "# Phase 3 Methodology Readiness and Pre-Flight Audit",
            "",
            "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  ",
            "**Date:** 2026-12-29  ",
            "**Selected model:** LightGBM Configuration C (`models/lightgbm/C_lightgbm.joblib`), frozen from Phase 2  ",
            "**Scope:** Read-only pre-flight verification, unresolved-label audit, and calibration-unit / group-exchangeability assessment before calibration and CRC implementation. No model retraining, no label changes, no split changes, and no test performance were performed.",
            "",
            "## 1. Frozen inputs and model verification",
            "",
            "| Check | Result |",
            "|---|---|",
            f"| Frozen cohort SHA-256 | `{preflight['frozen_inputs']['dataset_sha256']}` (matches expected) |",
            f"| Locked split SHA-256 | `{preflight['frozen_inputs']['split_sha256']}` (matches expected) |",
            f"| Split metadata SHA-256 | `{preflight['frozen_inputs']['split_metadata_sha256']}` (matches expected) |",
            f"| Shared fold assignment SHA-256 | `{preflight['frozen_inputs']['fold_assignments_sha256']}` (matches expected) |",
            f"| Model exists and loads | yes; class `{model['estimator_class']}`; steps `{', '.join(model['pipeline_steps'])}` |",
            f"| Model SHA-256 | `{model['sha256']}` (matches Phase 2 metadata; unchanged) |",
            f"| Feature configuration C exact match | yes across {features['n_features']} canonical features in Phase 2 manifest, LightGBM metadata, feature list, and fitted pipeline |",
            f"| OOF training predictions | {preds['oof_training']['rows_config_C']} rows for config C; actual `y_loss` present and matches training labels; IDs align exactly with `train` partition; fold IDs match shared folds |",
            f"| Calibration raw predictions | {preds['calibration']['rows_config_C']} rows for config C; no label columns; IDs align exactly with `calibration` partition; probabilities finite in [0,1] |",
            f"| Locked-test raw predictions | {preds['locked_test']['rows_config_C']} rows for config C; no label columns; IDs align exactly with `test` partition; probabilities finite in [0,1]; no test labels loaded |",
            f"| Phase 2 artifact snapshot | {preflight['phase2_artifact_snapshot']['n_files']} pre-existing Phase 2 files hashed before calibration; CRC script re-verifies unchanged |",
            "",
            "All pre-flight checks passed. LightGBM C was loaded read-only; it was not retrained and its hyperparameters were not modified.",
            "",
            "## 2. Unresolved manual adjudication audit",
            "",
            f"- `{unresolved['queue_path']}` contains **{unresolved['n_queue_records']}** records, all with blank human decision fields (human adjudication still unresolved).",
            f"- Compared all queue IDs against the frozen primary cohort IDs (2,431 rows) and locked-split IDs: **{len(unresolved['intersection_with_primary_cohort'])} intersections with the primary cohort** and **{len(unresolved['intersection_with_locked_split'])} intersections with the split**.",
            f"- `simple_363` is absent from the frozen primary cohort (present in queue only): {not unresolved['simple_363_in_primary_cohort']}.",
            "- Queue IDs checked: " + ", ".join(f"`{item}`" for item in unresolved["queue_ids"]) + ".",
            "- Because none of the unresolved disputed records intersect the frozen primary cohort used by LightGBM C, Phase 3 calibration/CRC results are **not marked provisional due to unresolved labels**. No labels were modified and no pending record was silently resolved. If a future versioned adjudication changes cohort labels, the frozen cohort would need versioned validation and Phase 3 results would need regeneration.",
            "",
            "## 3. Calibration-partition group-level exchangeability audit",
            "",
            f"- Calibration rows: **{group_audit['n_rows']}**.",
            f"- Unique calibration groups (`{group_audit['group_key']}`): **{group_audit['n_unique_groups']}**.",
            f"- Groups with multiple observations: **{group_audit['n_multi_member_groups']}** ({group_audit['n_rows_in_multi_member_groups']} rows); maximum group size **{group_audit['max_group_size']}**.",
            "- Group-size distribution: "
            + ", ".join(
                f"size {size}: {count}"
                for size, count in group_audit["group_size_distribution"].items()
            )
            + f" ({group_audit['n_singleton_groups']} singleton groups).",
            f"- Groups with mixed `y_loss` labels: **{group_audit['n_groups_with_mixed_y_loss_labels']}** (IDs: "
            + ", ".join(f"`{gid}`" for gid in group_audit["mixed_label_group_ids"])
            + ").",
            f"- Within-group raw predicted-score range among multi-member groups: median **{_fmt_optional(multi_range['median'])}**, mean **{_fmt_optional(multi_range['mean'])}**, max **{_fmt_optional(multi_range['max'])}**; {multi_range['n_gt_0']}/{multi_range['n']} groups have non-zero raw score range (and {all_range['n_gt_0']}/{all_range['n']} across all groups).",
            "- Therefore **both predicted scores and loss labels vary within near-duplicate groups**. The calibration partition's rows are not independent exchangeable replicates even though groups are disjoint across partitions.",
            "",
            "### Calibration-unit decision and finite-sample validity",
            "",
            f"- **Group-disjoint split is verified:** row-level exchangeability is *not* inferred from split disjointness (`row_level_exchangeability_established = {group_audit['exchangeability_assessment']['row_level_exchangeability_established']}`).",
            "- **Prespecified row-level CRC formula:** report `L_i(lambda) = 1[p_i <= lambda] * y_loss_i` with finite-sample correction `(1 + sum L_i(lambda)) / (n + 1) <= alpha`. Its finite-sample interpretation as a row-level guarantee explicitly requires exchangeability of the calibration rows (or a valid bound accounting for clustering). Because multi-row groups remain inside the calibration partition, row-level results are presented with that assumption stated and are not claimed as an unqualified row-level guarantee.",
            "- **Defensible group-level alternative:** define bounded group loss `L_g(lambda) = mean_{i in g}(1[p_i <= lambda] * y_loss_i)` with each near-duplicate group as one calibration unit (`n = 573` calibration groups). This loss is in [0,1] and non-decreasing in `lambda`. Under exchangeability of whole groups, the group-unit corrected bound targets the group-uniform expected within-group executed-failure fraction. It is reported separately alongside the row-level results and changes neither the frozen split nor the prespecified row loss.",
            "- Neither loss controls the conditional failure rate among executed calls automatically; that quantity is reported descriptively and separately from the joint execution-failure risk bound.",
            "",
            "### Assumptions required for the CRC guarantee",
            "",
            "1. The frozen model, fitted calibrator, threshold rule, loss definition, and alpha are fixed before using calibration data for threshold selection.",
            "2. Calibration units are i.i.d./exchangeable with the future deployment units; for the group-level alternative this applies to whole near-duplicate groups. Distribution shift (e.g., category composition differences such as `live_simple`) may violate this.",
            "3. Predictions are valid on future calls and ties are handled by a deterministic score threshold without rounding.",
            "4. For the group-level loss, the estimand is the group-uniform expected within-group executed-failure fraction; it is not automatically identical to a row-weighted statement.",
            "5. Conditional failure rate among executed calls is a separate ratio and is **not** guaranteed below alpha by the joint-loss CRC bound.",
            "",
            "## 4. Readiness decision",
            "",
            "**Proceed to Phase 3 calibration and CRC with explicit dual reporting (prespecified row-level CRC + group-level robustness alternative).** Calibrator fitting and selection will use only training OOF predictions/labels with grouped CV; no calibration or test labels will be used for probability calibration; no test performance will be computed; and no final locked-test evaluation will be performed in this phase.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Grouped calibration CV and method comparison
# ---------------------------------------------------------------------------
def load_training_oof_for_calibration() -> Tuple[pd.DataFrame, pd.DataFrame]:
    verify_frozen_hashes()
    oof_all = pd.read_csv(LIGHTGBM_OOF_CSV, float_precision="round_trip")
    oof = oof_all[oof_all["config"].eq(MODEL_CONFIG)].reset_index(drop=True)
    if len(oof) != TRAIN_PARTITION_ROWS:
        raise ValueError("Unexpected config C OOF row count")
    if list(oof.columns) != [
        "algorithm",
        "config",
        "id",
        "y_loss",
        "fold_id",
        "raw_probability",
    ]:
        raise ValueError(f"Unexpected OOF columns: {list(oof.columns)}")
    if set(oof["algorithm"]) != {MODEL_ALGORITHM}:
        raise ValueError("Unexpected OOF algorithm")
    assert_finite_unit_interval(
        oof["raw_probability"].to_numpy(dtype=float), context="training OOF probabilities"
    )
    folds = pd.read_csv(LIGHTGBM_FOLD_ASSIGNMENTS_CSV, dtype={"id": str})
    if len(folds) != TRAIN_PARTITION_ROWS:
        raise ValueError("Unexpected fold assignment row count")
    # Keep the exact shared training fold structure, with group identity attached.
    frame = oof.merge(
        folds[["id", GROUP_COLUMN, "fold"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    if frame[GROUP_COLUMN].isna().any():
        raise ValueError("Missing group IDs for training OOF rows")
    if frame["fold_id"].astype(int).tolist() != frame["fold"].astype(int).tolist():
        raise ValueError("OOF fold IDs do not match shared fold assignments")
    frame = frame.drop(columns=["fold"]).rename(columns={"fold_id": "fold_id"})
    frame["y_loss"] = frame["y_loss"].astype(int)
    frame["fold_id"] = frame["fold_id"].astype(int)
    frame["raw_probability"] = frame["raw_probability"].astype(float)
    # Validate group-disjoint folds and both classes per fold.
    for fold_id in sorted(frame["fold_id"].unique()):
        va_mask = frame["fold_id"].eq(fold_id)
        tr_mask = ~va_mask
        if set(frame.loc[va_mask, "y_loss"].unique()) != {0, 1}:
            raise ValueError(f"Validation fold {fold_id} lacks both classes")
        if set(frame.loc[tr_mask, "y_loss"].unique()) != {0, 1}:
            raise ValueError(f"Training fold {fold_id} lacks both classes")
        if set(frame.loc[tr_mask, GROUP_COLUMN]) & set(
            frame.loc[va_mask, GROUP_COLUMN]
        ):
            raise ValueError(f"Group overlap in calibration CV fold {fold_id}")
    return frame, folds


def cross_validate_calibration_methods(
    frame: pd.DataFrame,
    *,
    methods: Sequence[str] = tuple(METHOD_KEYS),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit each calibrator within each grouped fold using training OOF only."""
    pred_frames: List[pd.DataFrame] = []
    fold_metric_rows: List[Dict[str, Any]] = []
    pooled_rows: List[Dict[str, Any]] = []
    fold_ids = sorted(frame["fold_id"].astype(int).unique().tolist())
    for method in methods:
        preds = np.full(len(frame), np.nan, dtype=float)
        for fold_id in fold_ids:
            va_mask = frame["fold_id"].eq(fold_id).to_numpy()
            tr_mask = ~va_mask
            train_frame = frame.loc[tr_mask]
            valid_frame = frame.loc[va_mask]
            calibrator = fit_calibrator(
                method,
                train_frame["raw_probability"].to_numpy(dtype=float),
                train_frame["y_loss"].to_numpy(dtype=int),
            )
            fold_pred = apply_calibrator(
                calibrator, valid_frame["raw_probability"].to_numpy(dtype=float)
            )
            preds[va_mask] = fold_pred
            fold_metrics = calibration_metrics(
                valid_frame["y_loss"].to_numpy(dtype=int), fold_pred
            )
            fold_metric_rows.append(
                {
                    "method": method,
                    "method_display": METHOD_DISPLAY[method],
                    "fold_id": int(fold_id),
                    "n": int(len(valid_frame)),
                    **fold_metrics,
                }
            )
        if not np.isfinite(preds).all():
            raise ValueError(f"Grouped calibration CV produced non-finite values for {method}")
        pred_df = frame[
            ["id", "y_loss", GROUP_COLUMN, "fold_id", "raw_probability"]
        ].copy()
        pred_df["method"] = method
        pred_df["method_display"] = METHOD_DISPLAY[method]
        pred_df["calibrated_probability"] = preds
        pred_frames.append(pred_df)
        pooled = calibration_metrics(frame["y_loss"].to_numpy(dtype=int), preds)
        pooled_rows.append(
            {
                "method": method,
                "method_display": METHOD_DISPLAY[method],
                "cv_pooled_brier_score": pooled["brier_score"],
                "cv_pooled_log_loss": pooled["log_loss"],
                "cv_pooled_ece": pooled["ece"],
            }
        )
    cv_predictions = pd.concat(pred_frames, ignore_index=True)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    pooled_df = pd.DataFrame(pooled_rows)
    fold_agg = (
        fold_metrics_df.groupby("method")
        .agg(
            cv_fold_mean_brier_score=("brier_score", "mean"),
            cv_fold_std_brier_score=("brier_score", lambda s: float(np.std(s, ddof=1))),
            cv_fold_mean_log_loss=("log_loss", "mean"),
            cv_fold_std_log_loss=("log_loss", lambda s: float(np.std(s, ddof=1))),
            cv_fold_mean_ece=("ece", "mean"),
            cv_fold_std_ece=("ece", lambda s: float(np.std(s, ddof=1))),
        )
        .reset_index()
    )
    comparison = pooled_df.merge(fold_agg, on="method", how="left")
    method_order = {key: idx for idx, key in enumerate(methods)}
    comparison["_order"] = comparison["method"].map(method_order)
    comparison = comparison.sort_values(
        [
            "cv_pooled_brier_score",
            "cv_pooled_log_loss",
            "cv_pooled_ece",
            "_order",
        ]
    ).reset_index(drop=True)
    comparison["rank_by_selection_rule"] = np.arange(1, len(comparison) + 1)
    comparison["selected"] = comparison["rank_by_selection_rule"].eq(1)
    comparison = comparison.drop(columns=["_order"])
    return cv_predictions, fold_metrics_df, comparison


def build_reliability_curves(
    cv_predictions: pd.DataFrame,
    *,
    n_bins: int = ECE_N_BINS,
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for method in [m for m in METHOD_KEYS if m in set(cv_predictions["method"])]:
        sub = cv_predictions[cv_predictions["method"].eq(method)]
        bins = reliability_bins(
            sub["y_loss"].to_numpy(dtype=int),
            sub["calibrated_probability"].to_numpy(dtype=float),
            n_bins=n_bins,
        )
        bins.insert(0, "method", method)
        bins.insert(1, "method_display", METHOD_DISPLAY[method])
        rows.append(bins)
    return pd.concat(rows, ignore_index=True)


def plot_reliability_diagram(
    curves: pd.DataFrame,
    cv_predictions: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    colors = {"raw": "#777777", "platt": "#1f77b4", "isotonic": "#d62728"}
    markers = {"raw": "o", "platt": "s", "isotonic": "^"}
    for method in METHOD_KEYS:
        sub = curves[
            curves["method"].eq(method) & curves["n"].gt(0)
        ].sort_values("mean_predicted_probability")
        if len(sub) == 0:
            continue
        pooled = calibration_metrics(
            cv_predictions.loc[
                cv_predictions["method"].eq(method), "y_loss"
            ].to_numpy(dtype=int),
            cv_predictions.loc[
                cv_predictions["method"].eq(method), "calibrated_probability"
            ].to_numpy(dtype=float),
        )
        ax.plot(
            sub["mean_predicted_probability"],
            sub["observed_failure_rate"],
            marker=markers[method],
            color=colors[method],
            label=(
                f"{METHOD_DISPLAY[method]} "
                f"(Brier={pooled['brier_score']:.4f}, ECE={pooled['ece']:.4f})"
            ),
            linewidth=1.5,
        )
    ax.set_xlabel("Mean predicted failure probability (10 equal-width bins)")
    ax.set_ylabel("Observed failure rate")
    ax.set_title("Grouped-CV reliability diagram (training OOF, LightGBM C)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main calibration workflow
# ---------------------------------------------------------------------------
def _calibrator_file_map() -> Dict[str, Path]:
    return {
        "raw": RAW_CALIBRATOR_MODEL,
        "platt": PLATT_CALIBRATOR_MODEL,
        "isotonic": ISOTONIC_CALIBRATOR_MODEL,
    }


def _metadata_fit_summary(calibrator: Any) -> Dict[str, Any]:
    if hasattr(calibrator, "fitted_summary"):
        return dict(calibrator.fitted_summary())
    return {}


def run_calibration() -> Dict[str, Any]:
    ensure_phase3_directories()
    preflight = run_preflight_audit(write_readiness=True)
    frame, folds = load_training_oof_for_calibration()

    # Persist calibration CV fold assignments (exact shared Phase 2 folds).
    cv_fold_df = frame[
        ["id", "y_loss", GROUP_COLUMN, "fold_id"]
    ].copy()
    cv_fold_df = cv_fold_df.rename(columns={"fold_id": "fold"})
    _write_csv(CALIBRATION_CV_FOLDS_CSV, cv_fold_df)

    cv_predictions, fold_metrics, comparison = cross_validate_calibration_methods(frame)
    _write_csv(
        CALIBRATION_CV_PREDICTIONS_CSV,
        cv_predictions[
            [
                "method",
                "method_display",
                "id",
                "y_loss",
                GROUP_COLUMN,
                "fold_id",
                "raw_probability",
                "calibrated_probability",
            ]
        ],
        float_format="%.17g",
    )
    _write_csv(CALIBRATION_CV_FOLD_METRICS_CSV, fold_metrics, float_format="%.17g")
    _write_csv(CALIBRATION_METHOD_COMPARISON_CSV, comparison, float_format="%.17g")

    curves = build_reliability_curves(cv_predictions)
    _write_csv(CALIBRATION_RELIABILITY_CURVES_CSV, curves, float_format="%.17g")
    plot_reliability_diagram(curves, cv_predictions, CALIBRATION_RELIABILITY_PNG)

    selected_row = comparison.loc[comparison["selected"]].iloc[0]
    selected_method = str(selected_row["method"])
    # Fit every candidate on all training OOF predictions (for inspection), and
    # then freeze/save the selected method. Only OOF training labels are used.
    train_raw = frame["raw_probability"].to_numpy(dtype=float)
    train_y = frame["y_loss"].to_numpy(dtype=int)
    fitted_calibrators: Dict[str, Any] = {}
    fit_metrics: Dict[str, Dict[str, float]] = {}
    model_paths = _calibrator_file_map()
    for method in METHOD_KEYS:
        calibrator = fit_calibrator(method, train_raw, train_y)
        fitted_calibrators[method] = calibrator
        joblib.dump(calibrator, model_paths[method], compress=0)
        full_pred = apply_calibrator(calibrator, train_raw)
        fit_metrics[method] = calibration_metrics(train_y, full_pred)
    selected_calibrator = fitted_calibrators[selected_method]
    joblib.dump(selected_calibrator, SELECTED_CALIBRATOR_MODEL, compress=0)
    # Verify reload equivalence for the frozen selected calibrator.
    reloaded = joblib.load(SELECTED_CALIBRATOR_MODEL)
    reload_pred = apply_calibrator(reloaded, train_raw)
    fit_pred = apply_calibrator(selected_calibrator, train_raw)
    if not np.allclose(fit_pred, reload_pred, rtol=0, atol=1e-15):
        raise RuntimeError("Saved selected calibrator reload mismatch")

    # Apply selected frozen calibrator to calibration and locked-test raw scores.
    raw_cal = pd.read_csv(
        LIGHTGBM_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    raw_test = pd.read_csv(
        LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    assert_no_label_columns(raw_cal.columns, context="Phase 2 calibration predictions")
    assert_no_label_columns(raw_test.columns, context="Phase 2 locked-test predictions")
    split = load_split_roles()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    test_ids = split.loc[split["role"].eq("test"), "id"].tolist()
    raw_cal_c = raw_cal[raw_cal["config"].eq(MODEL_CONFIG)].reset_index(drop=True)
    raw_test_c = raw_test[raw_test["config"].eq(MODEL_CONFIG)].reset_index(drop=True)
    if raw_cal_c["id"].tolist() != cal_ids:
        raise ValueError("Calibration raw prediction IDs do not align")
    if raw_test_c["id"].tolist() != test_ids:
        raise ValueError("Locked-test raw prediction IDs do not align")
    cal_raw_prob = assert_finite_unit_interval(
        raw_cal_c["raw_probability"].to_numpy(dtype=float), context="calibration raw"
    )
    test_raw_prob = assert_finite_unit_interval(
        raw_test_c["raw_probability"].to_numpy(dtype=float), context="locked-test raw"
    )

    raw_cal_out = pd.DataFrame(
        {"id": cal_ids, "raw_probability": cal_raw_prob}
    )
    raw_test_out = pd.DataFrame(
        {"id": test_ids, "raw_probability": test_raw_prob}
    )
    calibrated_cal = apply_calibrator(selected_calibrator, cal_raw_prob)
    calibrated_test = apply_calibrator(selected_calibrator, test_raw_prob)
    cal_out = pd.DataFrame(
        {
            "id": cal_ids,
            "raw_probability": cal_raw_prob,
            "calibrated_probability": calibrated_cal,
            "calibrator_method": selected_method,
        }
    )
    test_out = pd.DataFrame(
        {
            "id": test_ids,
            "raw_probability": test_raw_prob,
            "calibrated_probability": calibrated_test,
            "calibrator_method": selected_method,
        }
    )
    for name, frame_out in (
        ("raw_calibration", raw_cal_out),
        ("raw_locked_test", raw_test_out),
        ("calibrated_calibration", cal_out),
        ("calibrated_locked_test", test_out),
    ):
        assert_no_label_columns(frame_out.columns, context=name)
    _write_csv(RAW_CALIBRATION_PREDICTIONS_CSV, raw_cal_out, float_format="%.17g")
    _write_csv(RAW_LOCKED_TEST_PREDICTIONS_CSV, raw_test_out, float_format="%.17g")
    _write_csv(
        CALIBRATED_CALIBRATION_PREDICTIONS_CSV, cal_out, float_format="%.17g"
    )
    _write_csv(
        CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV, test_out, float_format="%.17g"
    )

    # Updated group-level audit with calibrated-score variability (calibration
    # labels only; test labels never loaded).
    cal_labels = load_partition_labels_safe("calibration")
    cohort_meta = load_cohort_metadata()
    cal_frame = cal_out[["id", "raw_probability", "calibrated_probability"]].copy()
    cal_frame = cal_frame.merge(
        cohort_meta[["id", GROUP_COLUMN, "category_short"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    cal_frame[TARGET_COLUMN] = cal_frame["id"].map(cal_labels).astype(int)
    if cal_frame[GROUP_COLUMN].isna().any():
        raise ValueError("Missing calibration group metadata")
    group_audit, group_summary = build_group_exchangeability_audit(
        cal_frame, include_calibrated=True
    )
    _write_csv(GROUP_SUMMARY_CSV, group_summary)
    _write_csv(MULTI_GROUP_CSV, group_summary[group_summary["n_rows"] > 1])
    write_json(GROUP_AUDIT_JSON, group_audit)

    # Metadata for selected frozen calibrator.
    metadata: Dict[str, Any] = {
        "schema_version": "phase3_calibrator_v1",
        "selected_model": {
            "algorithm": MODEL_ALGORITHM_DISPLAY,
            "config": MODEL_CONFIG,
            "model_path": str(LIGHTGBM_C_MODEL.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "model_sha256": sha256_file(LIGHTGBM_C_MODEL),
            "retrained": False,
        },
        "training_data": {
            "source": "training OOF predictions only",
            "oof_path": str(LIGHTGBM_OOF_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "oof_sha256": sha256_file(LIGHTGBM_OOF_CSV),
            "n_rows": int(len(frame)),
            "n_positive": int(frame["y_loss"].sum()),
            "n_negative": int((frame["y_loss"] == 0).sum()),
            "calibration_labels_used_for_fitting_or_selection": False,
            "test_labels_used_for_fitting_or_selection": False,
        },
        "internal_grouped_cv": {
            "method": "Group-disjoint CV using the exact shared Phase 2 training folds",
            "fold_assignments_path": str(CALIBRATION_CV_FOLDS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "fold_assignments_sha256": sha256_file(CALIBRATION_CV_FOLDS_CSV),
            "n_folds": int(frame["fold_id"].nunique()),
            "group_key": GROUP_COLUMN,
            "selection_rule": SELECTION_RULE_TEXT,
            "ece_binning": {
                "type": "equal_width",
                "n_bins": ECE_N_BINS,
                "range": [0.0, 1.0],
                "last_bin_closed": True,
            },
            "log_loss_clip_epsilon": LOG_LOSS_EPS,
            "comparison": comparison.to_dict(orient="records"),
            "fold_metrics_path": str(CALIBRATION_CV_FOLD_METRICS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "cv_predictions_path": str(CALIBRATION_CV_PREDICTIONS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        },
        "selected_method": selected_method,
        "selected_method_display": METHOD_DISPLAY[selected_method],
        "selected_calibrator": {
            "model_path": str(SELECTED_CALIBRATOR_MODEL.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "model_sha256": sha256_file(SELECTED_CALIBRATOR_MODEL),
            "class": type(selected_calibrator).__name__,
            "fitted_parameters": _metadata_fit_summary(selected_calibrator),
            "frozen": True,
        },
        "candidate_full_training_fit_metrics": fit_metrics,
        "candidate_calibrator_models": {
            method: {
                "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "sha256": sha256_file(path),
                "class": type(fitted_calibrators[method]).__name__,
                "fitted_parameters": _metadata_fit_summary(
                    fitted_calibrators[method]
                ),
                "selected": bool(method == selected_method),
            }
            for method, path in model_paths.items()
        },
        "application": {
            "calibration": {
                "raw_output_path": str(RAW_CALIBRATION_PREDICTIONS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "raw_output_sha256": sha256_file(RAW_CALIBRATION_PREDICTIONS_CSV),
                "calibrated_output_path": str(CALIBRATED_CALIBRATION_PREDICTIONS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "calibrated_output_sha256": sha256_file(CALIBRATED_CALIBRATION_PREDICTIONS_CSV),
                "n_rows": int(len(cal_out)),
                "labels_in_output_files": False,
                "calibration_labels_loaded_for_application": False,
            },
            "locked_test": {
                "raw_output_path": str(RAW_LOCKED_TEST_PREDICTIONS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "raw_output_sha256": sha256_file(RAW_LOCKED_TEST_PREDICTIONS_CSV),
                "calibrated_output_path": str(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "calibrated_output_sha256": sha256_file(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV),
                "n_rows": int(len(test_out)),
                "labels_in_output_files": False,
                "test_labels_loaded_for_application": False,
                "test_performance_computed": False,
            },
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": __import__("sklearn").__version__,
            "joblib": joblib.__version__,
        },
        "preservation": {
            "phase2_snapshot_path": str(PHASE2_SNAPSHOT_JSON.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "phase2_snapshot_sha256": sha256_file(PHASE2_SNAPSHOT_JSON),
        },
        "no_calibration_or_test_label_leakage": True,
    }
    write_json(CALIBRATOR_METADATA_JSON, metadata)

    summary = {
        "selected_method": selected_method,
        "selected_method_display": METHOD_DISPLAY[selected_method],
        "comparison": comparison.to_dict(orient="records"),
        "selected_calibrator_sha256": sha256_file(SELECTED_CALIBRATOR_MODEL),
        "calibration_rows": int(len(cal_out)),
        "locked_test_rows": int(len(test_out)),
        "calibrated_calibration_min": float(np.min(calibrated_cal)),
        "calibrated_calibration_max": float(np.max(calibrated_cal)),
        "calibrated_test_min": float(np.min(calibrated_test)),
        "calibrated_test_max": float(np.max(calibrated_test)),
        "preflight_all_checks_passed": preflight["all_checks_passed"],
        "readiness_report": str(READINESS_REPORT.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
    }
    return summary


def main() -> int:
    summary = run_calibration()
    print("Selected calibrator:", summary["selected_method"])
    for row in summary["comparison"]:
        print(
            f"{row['method']:8s} Brier={row['cv_pooled_brier_score']:.6f} "
            f"LogLoss={row['cv_pooled_log_loss']:.6f} ECE={row['cv_pooled_ece']:.6f}"
        )
    print(
        "Saved calibrated calibration rows:",
        summary["calibration_rows"],
        "locked-test rows:",
        summary["locked_test_rows"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
