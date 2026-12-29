"""Phase 4 one-time final locked-test evaluation of the frozen system.

The LightGBM Configuration C model, the Platt calibrator, the frozen CRC
thresholds, and the choice of CRC unit/threshold were all fixed in Phase 2/3.
This module performs a read-only pre-flight verification and writes its
pre-flight report *before* any test label is accessed.  It then joins test
labels strictly by sample ID and evaluates the frozen policies exactly once,
without retraining, refitting, threshold optimization, or modifying any
Phase 2/3 artifact.
"""
from __future__ import annotations

import csv
import json
import math
import platform
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase3_common import (  # noqa: E402
    CALIBRATION_PARTITION_GROUPS,
    CALIBRATION_PARTITION_ROWS,
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_SPLIT_METADATA_SHA256,
    EXPECTED_SPLIT_SHA256,
    GROUP_COLUMN,
    LIGHTGBM_C_MODEL,
    OFFICIAL_COHORT_CSV,
    PHASE2_SNAPSHOT_JSON,
    PRIMARY_ALPHA,
    SPARSE_CATEGORIES,
    TARGET_COLUMN,
    TEST_PARTITION_ROWS,
    assert_finite_unit_interval,
    assert_no_label_columns,
    collect_phase2_paths,
    compare_snapshots,
    load_cohort_metadata,
    load_split_roles,
    read_json,
    sha256_file,
    snapshot_phase2_artifacts,
    verify_frozen_hashes,
    write_json,
)
from phase3_probability_calibration import (  # noqa: E402
    CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV,
    CALIBRATOR_METADATA_JSON,
    ECE_N_BINS,
    LOG_LOSS_EPS,
    RAW_LOCKED_TEST_PREDICTIONS_CSV,
    apply_calibrator,
    brier_score,
    calibration_metrics,
    expected_calibration_error,
    log_loss_score,
    reliability_bins,
)
from phase3_conformal_risk_control import (  # noqa: E402
    CRC_THRESHOLD_RESULTS_CSV,
    MIN_CATEGORY_CLASS_COUNT,
    MIN_CATEGORY_DIAGNOSTIC_N,
)

# ---------------------------------------------------------------------------
# Phase 4 paths, frozen expectations, and policy constants
# ---------------------------------------------------------------------------
PHASE4_DIR = ROOT / "results" / "phase4"
PHASE4_REPORTS_DIR = ROOT / "reports" / "phase4"
PHASE4_FIGURES_DIR = PHASE4_REPORTS_DIR / "figures"

PREFLIGHT_JSON = PHASE4_DIR / "test_preflight_verification.json"
PREFLIGHT_MD = PHASE4_REPORTS_DIR / "PHASE4_FINAL_TEST_PREFLIGHT.md"
MODEL_METRICS_CSV = PHASE4_DIR / "test_model_metrics.csv"
CALIBRATION_METRICS_CSV = PHASE4_DIR / "test_calibration_metrics.csv"
SELECTIVE_METRICS_CSV = PHASE4_DIR / "test_selective_execution_metrics.csv"
CRC_SENSITIVITY_CSV = PHASE4_DIR / "test_crc_sensitivity.csv"
CATEGORY_DIAGNOSTICS_CSV = PHASE4_DIR / "test_category_diagnostics.csv"
GROUP_DIAGNOSTICS_CSV = PHASE4_DIR / "test_group_diagnostics.csv"
EVALUATION_PREDICTIONS_CSV = PHASE4_DIR / "test_evaluation_predictions.csv"
CONFUSION_MATRIX_CSV = PHASE4_DIR / "test_confusion_matrix.csv"
RELIABILITY_BINS_CSV = PHASE4_DIR / "test_reliability_bins.csv"
TEST_HASHES_JSON = PHASE4_DIR / "test_hashes.json"
TEST_MANIFEST_JSON = PHASE4_DIR / "test_manifest.json"
FINAL_REPORT_MD = (
    PHASE4_REPORTS_DIR / "PHASE4_FINAL_TEST_EVALUATION_REPORT.md"
)

RAW_RELIABILITY_PNG = PHASE4_FIGURES_DIR / "raw_reliability_diagram.png"
CALIBRATED_RELIABILITY_PNG = (
    PHASE4_FIGURES_DIR / "calibrated_reliability_diagram.png"
)
PR_CURVE_PNG = PHASE4_FIGURES_DIR / "precision_recall_curve.png"
ROC_CURVE_PNG = PHASE4_FIGURES_DIR / "roc_curve.png"
PROB_DISTRIBUTION_PNG = (
    PHASE4_FIGURES_DIR / "probability_distribution_comparison.png"
)

PHASE3_MANIFEST_JSON = ROOT / "results" / "phase3" / "manifest.json"
PHASE3_HASHES_JSON = ROOT / "results" / "phase3" / "hashes.json"
PHASE3_CRC_EXECUTION_METRICS_JSON = (
    ROOT / "results" / "phase3" / "crc_execution_risk_metrics.json"
)
PHASE3_CATEGORY_DIAGNOSTICS_CSV = (
    ROOT / "results" / "phase3" / "category_wise_descriptive_diagnostics.csv"
)
PHASE3_CALIBRATION_COMPARISON_CSV = (
    ROOT / "results" / "phase3" / "calibration_method_comparison.csv"
)
SPLIT_CATEGORY_DISTRIBUTION_CSV = (
    ROOT / "results" / "phase2" / "split_category_distribution.csv"
)
SELECTED_CALIBRATOR_MODEL = (
    ROOT / "models" / "phase3" / "selected_calibrator.joblib"
)

EXPECTED_PHASE3_MANIFEST_SHA256 = (
    "22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb"
)
EXPECTED_SELECTED_CALIBRATOR_SHA256 = (
    "922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829"
)
EXPECTED_RAW_TEST_PREDICTIONS_SHA256 = (
    "5b0651f5966aff505e51ba236f38aaa96aee3a90fbad8928237d39b527c7172b"
)
EXPECTED_CALIBRATED_TEST_PREDICTIONS_SHA256 = (
    "4b39faccd38c4645eb33bfe0c80a47597ce5aaacc035a4221d5a96fa7fbd795b"
)

ALPHA_VALUES: List[float] = [0.01, 0.025, 0.05, 0.10]
GROUP_LOSS_UNIT = "near_duplicate_groups"
ROW_LOSS_UNIT = "individual_rows"
ALL_EXECUTE_LAMBDA = 1.0
FIXED_DIAGNOSTIC_THRESHOLD = 0.50
MIN_CATEGORY_EXECUTED_FOR_CONDITIONAL_RATE = 10
SPECIAL_ATTENTION_CATEGORIES = [
    "live_simple",
    "live_parallel",
    "live_parallel_multiple",
    "java",
    "javascript",
]

# Exact frozen thresholds read from results/phase3/crc_threshold_results.csv.
EXPECTED_FROZEN_LAMBDAS: Dict[str, Dict[float, float]] = {
    ROW_LOSS_UNIT: {
        0.01: 0.0601242551539541,
        0.025: 0.09311609928322627,
        0.05: 0.17855899685240623,
        0.10: 0.3678612114982178,
    },
    GROUP_LOSS_UNIT: {
        0.01: 0.0601242551539541,
        0.025: 0.08173550105716777,
        0.05: 0.17501723653727247,
        0.10: 0.3527215431272501,
    },
}


# ---------------------------------------------------------------------------
# Small I/O and validation helpers
# ---------------------------------------------------------------------------
def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def write_csv(
    path: Path, frame: pd.DataFrame, *, float_format: str | None = "%.17g"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format=float_format,
    )


def ensure_phase4_directories() -> None:
    for directory in (
        PHASE4_DIR,
        PHASE4_REPORTS_DIR,
        PHASE4_FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def validate_probability_vector(
    values: Sequence[float] | np.ndarray, *, context: str
) -> np.ndarray:
    return assert_finite_unit_interval(values, context=context)


def validate_binary_labels(
    values: Sequence[int] | np.ndarray, *, context: str
) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{context}: empty label vector")
    if not np.isfinite(arr).all():
        raise ValueError(f"{context}: non-finite label detected")
    if not np.isin(arr, [0.0, 1.0]).all():
        raise ValueError(f"{context}: labels must be binary 0/1")
    return arr.astype(int)


def find_duplicate_ids(ids: Iterable[str]) -> List[str]:
    values = [str(value) for value in ids]
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def assert_unique_ids(ids: Sequence[str], *, context: str) -> None:
    duplicates = find_duplicate_ids(ids)
    if duplicates:
        raise ValueError(f"{context}: duplicate IDs detected: {duplicates[:10]}")


def validate_test_id_alignment(
    prediction_ids: Sequence[str],
    test_ids: Sequence[str],
    *,
    context: str = "locked-test prediction alignment",
) -> bool:
    pred = [str(value) for value in prediction_ids]
    target = [str(value) for value in test_ids]
    assert_unique_ids(pred, context=f"{context} predictions")
    assert_unique_ids(target, context=f"{context} split")
    if len(pred) != len(target):
        raise ValueError(
            f"{context}: prediction rows {len(pred)} != test rows {len(target)}"
        )
    missing = sorted(set(target) - set(pred))
    extra = sorted(set(pred) - set(target))
    if missing or extra:
        raise ValueError(
            f"{context}: ID set mismatch; missing={missing[:10]}, extra={extra[:10]}"
        )
    if pred != target:
        raise ValueError(f"{context}: prediction ID order does not align with split")
    return True


def validate_label_coverage(
    requested_ids: Sequence[str], labels: Mapping[str, int], *, context: str
) -> None:
    assert_unique_ids(requested_ids, context=f"{context} requested IDs")
    missing = sorted(set(requested_ids) - set(labels))
    if missing:
        raise ValueError(
            f"{context}: missing labels for {len(missing)} test IDs: {missing[:10]}"
        )
    extra = sorted(set(labels) - set(requested_ids))
    if extra:
        raise ValueError(
            f"{context}: labels supplied for non-test IDs: {extra[:10]}"
        )


def compute_execution_coverage(
    executed_calls: int, total_observations: int
) -> float:
    if total_observations <= 0:
        raise ValueError("total_observations must be positive")
    if executed_calls < 0 or executed_calls > total_observations:
        raise ValueError("executed_calls outside [0, total_observations]")
    return float(executed_calls / total_observations)


def compute_empirical_joint_risk(
    executed_failures: int, total_observations: int
) -> float:
    if total_observations <= 0:
        raise ValueError("total_observations must be positive")
    if executed_failures < 0 or executed_failures > total_observations:
        raise ValueError("executed_failures outside [0, total_observations]")
    return float(executed_failures / total_observations)


def compute_conditional_failure_rate(
    executed_failures: int, executed_calls: int
) -> float:
    if executed_calls < 0:
        raise ValueError("executed_calls must be non-negative")
    if executed_failures < 0 or executed_failures > executed_calls:
        raise ValueError("executed_failures outside [0, executed_calls]")
    if executed_calls == 0:
        return float("nan")
    return float(executed_failures / executed_calls)


def apply_frozen_lambda(
    probabilities: Sequence[float] | np.ndarray, lambda_value: float
) -> np.ndarray:
    """Apply a frozen threshold verbatim: execute iff p_fail <= lambda."""
    scores = validate_probability_vector(
        probabilities, context="apply_frozen_lambda probabilities"
    )
    lam = float(lambda_value)
    if not np.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError("lambda_value must be finite in [0, 1]")
    return scores <= lam


def classify_executions(
    probabilities: Sequence[float] | np.ndarray, lambda_value: float
) -> Tuple[np.ndarray, np.ndarray]:
    executed = apply_frozen_lambda(probabilities, lambda_value)
    abstained = ~executed
    return executed, abstained


def load_frozen_lambdas() -> Dict[str, Any]:
    """Load exact frozen lambdas from Phase 3 and verify expected values."""
    if not CRC_THRESHOLD_RESULTS_CSV.exists():
        raise FileNotFoundError(CRC_THRESHOLD_RESULTS_CSV)
    crc = pd.read_csv(CRC_THRESHOLD_RESULTS_CSV, float_precision="round_trip")
    required = {
        "loss_unit",
        "estimand",
        "alpha",
        "lambda_selected",
        "zero_coverage_fallback",
    }
    missing = required - set(crc.columns)
    if missing:
        raise ValueError(f"Phase 3 CRC results missing columns: {sorted(missing)}")
    if len(crc) != len(ALPHA_VALUES) * 2:
        raise ValueError(
            f"Expected 8 frozen CRC rows, found {len(crc)}"
        )
    lambdas: Dict[str, Dict[float, float]] = {
        ROW_LOSS_UNIT: {},
        GROUP_LOSS_UNIT: {},
    }
    metadata: Dict[str, Dict[float, Dict[str, Any]]] = {
        ROW_LOSS_UNIT: {},
        GROUP_LOSS_UNIT: {},
    }
    seen: set[Tuple[str, float]] = set()
    for _, row in crc.iterrows():
        unit = str(row["loss_unit"])
        if unit not in EXPECTED_FROZEN_LAMBDAS:
            raise ValueError(f"Unexpected CRC loss unit: {unit}")
        alpha_raw = float(row["alpha"])
        matches = [
            alpha
            for alpha in ALPHA_VALUES
            if math.isclose(alpha_raw, alpha, rel_tol=0.0, abs_tol=1e-12)
        ]
        if len(matches) != 1:
            raise ValueError(f"Unexpected frozen alpha value: {alpha_raw!r}")
        alpha = matches[0]
        key = (unit, alpha)
        if key in seen:
            raise ValueError(f"Duplicate frozen CRC row for {key}")
        seen.add(key)
        if bool(row["zero_coverage_fallback"]):
            raise ValueError(f"Zero-coverage fallback found for {key}")
        lam = float(row["lambda_selected"])
        expected = EXPECTED_FROZEN_LAMBDAS[unit][alpha]
        if lam != expected:
            raise ValueError(
                f"Frozen lambda mismatch for {unit} alpha={alpha}: {lam!r} != {expected!r}"
            )
        lambdas[unit][alpha] = lam
        metadata[unit][alpha] = {
            "estimand": str(row["estimand"]),
            "n_calibration_units": int(row["n_calibration_units"]),
            "n_calibration_rows": int(row["n_calibration_rows"]),
            "phase3_calibration_executed_calls": int(row["executed_calls"]),
            "phase3_calibration_execution_coverage": float(
                row["execution_coverage"]
            ),
            "phase3_calibration_executed_failures": int(row["executed_failures"]),
            "phase3_calibration_corrected_risk_bound": float(
                row["crc_corrected_risk_bound"]
            ),
            "phase3_calibration_mean_bounded_unit_loss": float(
                row["empirical_mean_unit_loss"]
            ),
            "phase3_calibration_row_weighted_joint_risk": float(
                row["row_weighted_joint_execution_failure_risk"]
            ),
            "phase3_calibration_conditional_failure_rate": float(
                row["conditional_failure_rate_among_executed"]
            ),
        }
    if seen != {(unit, alpha) for unit in EXPECTED_FROZEN_LAMBDAS for alpha in ALPHA_VALUES}:
        raise ValueError("Frozen lambda table did not contain all 8 expected rows")
    return {
        "source_csv": _rel(CRC_THRESHOLD_RESULTS_CSV),
        "source_sha256": sha256_file(CRC_THRESHOLD_RESULTS_CSV),
        "alpha_values": list(ALPHA_VALUES),
        "primary_alpha": PRIMARY_ALPHA,
        "lambdas": lambdas,
        "metadata": metadata,
    }


def get_frozen_lambda(
    frozen_lambdas: Mapping[str, Any], loss_unit: str, alpha: float
) -> float:
    lambdas = frozen_lambdas["lambdas"][loss_unit]
    for candidate in ALPHA_VALUES:
        if math.isclose(alpha, candidate, rel_tol=0.0, abs_tol=1e-12):
            return float(lambdas[candidate])
    raise ValueError(f"Unknown alpha: {alpha!r}")


# ---------------------------------------------------------------------------
# Frozen artifact preservation, manifest verification, and label-free loading
# ---------------------------------------------------------------------------
def verify_frozen_model_and_calibrator() -> Dict[str, Any]:
    hashes = verify_frozen_hashes()
    model_sha = sha256_file(LIGHTGBM_C_MODEL)
    if model_sha != EXPECTED_LIGHTGBM_C_MODEL_SHA256:
        raise ValueError("Frozen LightGBM C model hash mismatch")
    calibrator_sha = sha256_file(SELECTED_CALIBRATOR_MODEL)
    if calibrator_sha != EXPECTED_SELECTED_CALIBRATOR_SHA256:
        raise ValueError("Frozen selected Platt calibrator hash mismatch")
    metadata = read_json(CALIBRATOR_METADATA_JSON)
    if metadata.get("selected_method") != "platt":
        raise ValueError("Frozen selected calibrator is not Platt Scaling")
    if metadata["selected_calibrator"]["model_sha256"] != calibrator_sha:
        raise ValueError("Selected calibrator metadata hash disagrees with model")
    return {
        **hashes,
        "model_sha256": model_sha,
        "calibrator_sha256": calibrator_sha,
        "calibrator_metadata_sha256": sha256_file(CALIBRATOR_METADATA_JSON),
        "selected_method": metadata["selected_method"],
        "selected_method_display": metadata.get("selected_method_display", "Platt Scaling"),
    }


def verify_phase3_manifest() -> Dict[str, Any]:
    if not PHASE3_MANIFEST_JSON.exists():
        raise FileNotFoundError(PHASE3_MANIFEST_JSON)
    actual_manifest_sha = sha256_file(PHASE3_MANIFEST_JSON)
    if actual_manifest_sha != EXPECTED_PHASE3_MANIFEST_SHA256:
        raise ValueError(
            "Frozen Phase 3 manifest SHA-256 mismatch: "
            f"{actual_manifest_sha} != {EXPECTED_PHASE3_MANIFEST_SHA256}"
        )
    manifest = read_json(PHASE3_MANIFEST_JSON)
    artifacts = manifest.get("artifacts", [])
    missing: List[str] = []
    mismatches: List[str] = []
    for item in artifacts:
        path = ROOT / item["path"]
        if not path.exists():
            missing.append(item["path"])
            continue
        if sha256_file(path) != item["sha256"]:
            mismatches.append(item["path"])
        elif path.stat().st_size != int(item["size_bytes"]):
            mismatches.append(item["path"])
    checked = len(artifacts)
    all_match = not missing and not mismatches and checked == int(
        manifest.get("artifact_count_including_hashes", -1)
    )
    if not all_match:
        raise ValueError(
            "Phase 3 manifest verification failed: "
            f"missing={missing[:5]}, mismatches={mismatches[:5]}, "
            f"checked={checked}"
        )
    return {
        "manifest_path": _rel(PHASE3_MANIFEST_JSON),
        "manifest_sha256": actual_manifest_sha,
        "expected_manifest_sha256": EXPECTED_PHASE3_MANIFEST_SHA256,
        "n_artifacts_checked": checked,
        "all_manifest_artifacts_match": True,
        "missing": missing,
        "mismatched": mismatches,
        "phase3_manifest_test_labels_loaded": bool(
            manifest.get("test_labels_loaded", False)
        ),
        "phase3_manifest_final_evaluation_implemented": bool(
            manifest.get("final_locked_test_evaluation_implemented", False)
        ),
    }


def collect_phase2_and_phase3_paths() -> List[Path]:
    paths = list(collect_phase2_paths())
    for directory in (
        ROOT / "results" / "phase3",
        ROOT / "models" / "phase3",
        ROOT / "reports" / "phase3",
    ):
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    paths.append(path)
    unique = {_rel(path): path for path in paths}
    return [unique[key] for key in sorted(unique)]


def snapshot_phase2_and_phase3_artifacts() -> Dict[str, Dict[str, Any]]:
    return {
        _rel(path): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in collect_phase2_and_phase3_paths()
    }


def verify_phase2_against_phase3_snapshot() -> Dict[str, Any]:
    if not PHASE2_SNAPSHOT_JSON.exists():
        raise FileNotFoundError(PHASE2_SNAPSHOT_JSON)
    expected = read_json(PHASE2_SNAPSHOT_JSON)
    current = snapshot_phase2_artifacts()
    comparison = compare_snapshots(expected, current)
    if not comparison["unchanged"]:
        raise ValueError(
            f"Phase 2 artifacts differ from frozen Phase 3 snapshot: {comparison}"
        )
    return {
        **comparison,
        "reference_snapshot_path": _rel(PHASE2_SNAPSHOT_JSON),
        "reference_snapshot_sha256": sha256_file(PHASE2_SNAPSHOT_JSON),
    }


def load_frozen_test_predictions_without_labels() -> Dict[str, Any]:
    """Load and validate frozen label-free locked-test predictions/metadata."""
    raw = pd.read_csv(
        RAW_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    calibrated = pd.read_csv(
        CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV, float_precision="round_trip"
    )
    for name, frame, expected_columns in (
        (
            "raw_locked_test_predictions",
            raw,
            ["id", "raw_probability"],
        ),
        (
            "calibrated_locked_test_predictions",
            calibrated,
            [
                "id",
                "raw_probability",
                "calibrated_probability",
                "calibrator_method",
            ],
        ),
    ):
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"Unexpected columns in {name}: {list(frame.columns)}"
            )
        assert_no_label_columns(frame.columns, context=name)
        if len(frame) != TEST_PARTITION_ROWS:
            raise ValueError(
                f"{name}: expected {TEST_PARTITION_ROWS} rows, found {len(frame)}"
            )
    if sha256_file(RAW_LOCKED_TEST_PREDICTIONS_CSV) != EXPECTED_RAW_TEST_PREDICTIONS_SHA256:
        raise ValueError("Raw locked-test prediction hash mismatch")
    if (
        sha256_file(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV)
        != EXPECTED_CALIBRATED_TEST_PREDICTIONS_SHA256
    ):
        raise ValueError("Calibrated locked-test prediction hash mismatch")

    split = load_split_roles()
    metadata = load_cohort_metadata()
    test_split = split.loc[split["role"].eq("test")].reset_index(drop=True)
    test_ids = test_split["id"].tolist()
    validate_test_id_alignment(raw["id"].tolist(), test_ids, context="raw locked test")
    validate_test_id_alignment(
        calibrated["id"].tolist(), test_ids, context="calibrated locked test"
    )
    if not calibrated["calibrator_method"].eq("platt").all():
        raise ValueError("Unexpected calibrator_method in frozen test predictions")
    raw_prob = validate_probability_vector(
        raw["raw_probability"].to_numpy(dtype=float), context="raw locked test"
    )
    calibrated_raw_prob = validate_probability_vector(
        calibrated["raw_probability"].to_numpy(dtype=float),
        context="calibrated locked-test raw column",
    )
    calibrated_prob = validate_probability_vector(
        calibrated["calibrated_probability"].to_numpy(dtype=float),
        context="calibrated locked test",
    )
    if not np.array_equal(raw_prob, calibrated_raw_prob):
        raise ValueError("Raw and calibrated test files disagree on raw probabilities")

    calibrator = joblib.load(SELECTED_CALIBRATOR_MODEL)
    reapplied = apply_calibrator(calibrator, raw_prob)
    max_abs_diff = float(np.max(np.abs(reapplied - calibrated_prob)))
    if not np.allclose(reapplied, calibrated_prob, rtol=0.0, atol=1e-12):
        raise ValueError(
            "Frozen calibrator does not reproduce saved test probabilities "
            f"(max abs diff {max_abs_diff})"
        )

    meta_test = metadata.set_index("id").loc[test_ids].reset_index()
    if len(meta_test) != len(test_ids):
        raise ValueError("Cohort metadata missing test IDs")
    if not (meta_test[GROUP_COLUMN].to_numpy() == test_split[GROUP_COLUMN].to_numpy()).all():
        raise ValueError("Split and cohort metadata disagree on test group IDs")
    frame = pd.DataFrame(
        {
            "id": test_ids,
            "group_id_near_0.9": test_split[GROUP_COLUMN].astype(str).to_numpy(),
            "category_short": meta_test["category_short"].astype(str).to_numpy(),
            "raw_probability": raw_prob,
            "calibrated_probability": calibrated_prob,
        }
    )
    return {
        "frame": frame,
        "test_ids": test_ids,
        "raw": raw,
        "calibrated": calibrated,
        "split_metadata": metadata,
        "split": split,
        "calibrator_max_abs_diff": max_abs_diff,
    }


# ---------------------------------------------------------------------------
# Read-only pre-flight verification (written before any test label access)
# ---------------------------------------------------------------------------
def render_preflight_markdown(payload: Mapping[str, Any]) -> str:
    checks = payload["checks"]
    lines = [
        "# Phase 4 Final Locked-Test Pre-Flight Verification",
        "",
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool "
        "Execution and Hallucination Mitigation in Small Language Model Agents  ",
        f"**Evaluation date:** {payload['evaluation_date']}  ",
        f"**Status:** {'PASSED' if payload['all_checks_passed'] else 'FAILED'}  ",
        "**Scope:** Read-only integrity verification performed before accessing "
        "any locked-test `y_loss` label. No model/calibrator fitting, threshold "
        "tuning, or Phase 2/3 artifact modification occurs here.",
        "",
        "## Frozen inputs",
        "",
        "| Input | SHA-256 |",
        "|---|---|",
    ]
    for key, value in payload["frozen_hashes"].items():
        if key.endswith("_sha256"):
            lines.append(f"| `{key}` | `{value}` |")
    lines.extend(
        [
            "",
            "All frozen hashes match the values documented in Phase 2/3; the "
            "LightGBM C model and selected Platt calibrator are unchanged.",
            "",
            "## Pre-flight checks",
            "",
            "| Check | Passed |",
            "|---|---|",
        ]
    )
    for name, passed in checks.items():
        lines.append(f"| `{name}` | {bool(passed)} |")
    lines.extend(
        [
            "",
            "## Phase 3 manifest and Phase 2 preservation",
            "",
            f"- Phase 3 manifest SHA-256: `{payload['phase3_manifest_verification']['manifest_sha256']}` "
            f"(expected `{EXPECTED_PHASE3_MANIFEST_SHA256}`).",
            f"- Phase 3 manifest artifacts verified: "
            f"**{payload['phase3_manifest_verification']['n_artifacts_checked']}** "
            "all matching their recorded SHA-256 and byte sizes.",
            f"- Phase 2 snapshot reference: "
            f"`{payload['phase2_preservation']['reference_snapshot_path']}`; "
            f"**{payload['phase2_preservation']['n_files_checked']}** files checked, "
            f"unchanged = **{payload['phase2_preservation']['unchanged']}**.",
            f"- Phase 2/3 snapshot unchanged during pre-flight: "
            f"**{payload['phase2_phase3_preflight_snapshot_unchanged']}** "
            f"({payload['phase2_phase3_preflight_snapshot']['n_files_checked']} files).",
            "",
            "## Locked-test prediction and threshold verification",
            "",
            f"- Raw locked-test prediction rows: **{payload['test_prediction_alignment']['raw_rows']}**; "
            f"calibrated rows: **{payload['test_prediction_alignment']['calibrated_rows']}**; "
            f"locked test partition rows: **{payload['test_prediction_alignment']['test_partition_rows']}**.",
            f"- ID alignment (raw/calibrated): **{payload['test_prediction_alignment']['raw_ids_aligned']}** / "
            f"**{payload['test_prediction_alignment']['calibrated_ids_aligned']}**.",
            "- Test prediction files contain no label columns (checked by exact "
            "schema and forbidden-label-column validation).",
            f"- Probability range validation: raw finite in [0,1] = "
            f"**{payload['probability_validation']['raw_finite_unit_interval']}**; "
            f"calibrated finite in [0,1] = "
            f"**{payload['probability_validation']['calibrated_finite_unit_interval']}**.",
            f"- Frozen calibrator reload/application reproduces saved calibrated "
            f"test probabilities (max abs diff "
            f"`{payload['calibrator_reload_application']['max_abs_diff']:.3g}`).",
            f"- Frozen alpha values verified: `{payload['frozen_alpha_lambda_verification']['alpha_values']}`; "
            f"primary alpha = `{PRIMARY_ALPHA}`.",
            "",
            "### Frozen lambdas verified against Phase 3 CSV",
            "",
            "| Loss unit | Alpha | Frozen lambda (exact) |",
            "|---|---:|---:|",
        ]
    )
    for unit in (GROUP_LOSS_UNIT, ROW_LOSS_UNIT):
        for alpha in ALPHA_VALUES:
            lam = payload["frozen_alpha_lambda_verification"]["lambdas"][unit][
                str(alpha)
            ]
            lines.append(f"| `{unit}` | {alpha:g} | `{lam!r}` |")
    lines.extend(
        [
            "",
            "## Label-access statement",
            "",
            f"- Test labels loaded during pre-flight: **{payload['test_labels_loaded']}**.",
            f"- Test labels accessed during pre-flight: "
            f"**{payload['test_labels_accessed_during_preflight']}**.",
            "- The locked test remains untouched until the final evaluation code "
            "passes the pre-flight gate and joins labels strictly by `id`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_preflight_verification(
    snapshot_before: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Write and return read-only pre-flight verification before label access."""
    ensure_phase4_directories()
    if snapshot_before is None:
        snapshot_before = snapshot_phase2_and_phase3_artifacts()

    frozen_hashes = verify_frozen_model_and_calibrator()
    phase3_manifest = verify_phase3_manifest()
    phase2_preservation = verify_phase2_against_phase3_snapshot()
    loaded = load_frozen_test_predictions_without_labels()
    frozen_lambdas = load_frozen_lambdas()

    metadata = read_json(CALIBRATOR_METADATA_JSON)
    application = metadata["application"]["locked_test"]
    raw_sha = sha256_file(RAW_LOCKED_TEST_PREDICTIONS_CSV)
    calibrated_sha = sha256_file(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV)
    application_hashes_match = (
        raw_sha == application["raw_output_sha256"]
        and calibrated_sha == application["calibrated_output_sha256"]
    )
    raw_frame = loaded["raw"]
    cal_frame = loaded["calibrated"]
    test_ids = loaded["test_ids"]
    label_free_raw = all(
        col not in {"y_loss", "loss", "label", "labels", "y_true", "target"}
        and "loss" not in col.lower()
        and "label" not in col.lower()
        for col in raw_frame.columns
    )
    label_free_cal = all(
        col not in {"y_loss", "loss", "label", "labels", "y_true", "target"}
        and "loss" not in col.lower()
        and "label" not in col.lower()
        for col in cal_frame.columns
    )

    snapshot_after_checks = snapshot_phase2_and_phase3_artifacts()
    preflight_snapshot_comparison = compare_snapshots(
        snapshot_before, snapshot_after_checks
    )

    checks = {
        "cohort_sha256_matches_frozen": frozen_hashes["dataset_sha256"]
        == EXPECTED_DATASET_SHA256,
        "split_sha256_matches_frozen": frozen_hashes["split_sha256"]
        == EXPECTED_SPLIT_SHA256,
        "split_metadata_sha256_matches_frozen": frozen_hashes[
            "split_metadata_sha256"
        ]
        == EXPECTED_SPLIT_METADATA_SHA256,
        "fold_assignments_sha256_matches_frozen": frozen_hashes[
            "fold_assignments_sha256"
        ]
        == EXPECTED_FOLD_ASSIGNMENTS_SHA256,
        "lightgbm_c_model_sha256_matches_frozen": frozen_hashes[
            "model_sha256"
        ]
        == EXPECTED_LIGHTGBM_C_MODEL_SHA256,
        "selected_platt_calibrator_sha256_matches_frozen": frozen_hashes[
            "calibrator_sha256"
        ]
        == EXPECTED_SELECTED_CALIBRATOR_SHA256,
        "selected_method_is_platt": frozen_hashes["selected_method"] == "platt",
        "phase3_manifest_sha256_and_artifacts_match": bool(
            phase3_manifest["all_manifest_artifacts_match"]
        ),
        "phase2_artifacts_unchanged_vs_phase3_snapshot": bool(
            phase2_preservation["unchanged"]
        ),
        "phase2_phase3_snapshot_unchanged_during_preflight": bool(
            preflight_snapshot_comparison["unchanged"]
        ),
        "test_prediction_rows_equal_608": len(raw_frame)
        == TEST_PARTITION_ROWS
        and len(cal_frame) == TEST_PARTITION_ROWS
        and len(test_ids) == TEST_PARTITION_ROWS,
        "raw_test_prediction_ids_align_exactly": raw_frame["id"].tolist()
        == test_ids,
        "calibrated_test_prediction_ids_align_exactly": cal_frame[
            "id"
        ].tolist()
        == test_ids,
        "raw_test_prediction_columns_label_free": label_free_raw,
        "calibrated_test_prediction_columns_label_free": label_free_cal,
        "raw_test_probabilities_finite_unit_interval": bool(
            np.isfinite(
                loaded["frame"]["raw_probability"].to_numpy(dtype=float)
            ).all()
            and (
                (loaded["frame"]["raw_probability"].to_numpy(dtype=float) >= 0.0)
                & (loaded["frame"]["raw_probability"].to_numpy(dtype=float) <= 1.0)
            ).all()
        ),
        "calibrated_test_probabilities_finite_unit_interval": bool(
            np.isfinite(
                loaded["frame"]["calibrated_probability"].to_numpy(dtype=float)
            ).all()
            and (
                (
                    loaded["frame"]["calibrated_probability"].to_numpy(dtype=float)
                    >= 0.0
                )
                & (
                    loaded["frame"]["calibrated_probability"].to_numpy(dtype=float)
                    <= 1.0
                )
            ).all()
        ),
        "raw_and_calibrated_raw_columns_agree": bool(
            np.array_equal(
                raw_frame["raw_probability"].to_numpy(dtype=float),
                cal_frame["raw_probability"].to_numpy(dtype=float),
            )
        ),
        "locked_test_prediction_hashes_match_calibrator_metadata": application_hashes_match,
        "frozen_alpha_and_lambda_verification_passed": True,
        "calibrator_reproduces_saved_calibrated_test_probabilities": bool(
            loaded["calibrator_max_abs_diff"] <= 1e-12
        ),
    }
    all_passed = all(bool(value) for value in checks.values())
    payload: Dict[str, Any] = {
        "schema_version": "phase4_test_preflight_verification_v1",
        "evaluation_date": date.today().isoformat(),
        "scope": "Read-only pre-flight verification before locked-test label access",
        "all_checks_passed": all_passed,
        "checks": checks,
        "frozen_hashes": frozen_hashes,
        "phase3_manifest_verification": phase3_manifest,
        "phase2_preservation": phase2_preservation,
        "phase2_phase3_preflight_snapshot": preflight_snapshot_comparison,
        "phase2_phase3_preflight_snapshot_unchanged": bool(
            preflight_snapshot_comparison["unchanged"]
        ),
        "test_prediction_alignment": {
            "raw_rows": len(raw_frame),
            "calibrated_rows": len(cal_frame),
            "test_partition_rows": len(test_ids),
            "raw_ids_aligned": raw_frame["id"].tolist() == test_ids,
            "calibrated_ids_aligned": cal_frame["id"].tolist() == test_ids,
            "raw_prediction_columns": list(raw_frame.columns),
            "calibrated_prediction_columns": list(cal_frame.columns),
        },
        "label_free_test_prediction_checks": {
            "raw_columns_label_free": label_free_raw,
            "calibrated_columns_label_free": label_free_cal,
        },
        "probability_validation": {
            "raw_finite_unit_interval": checks[
                "raw_test_probabilities_finite_unit_interval"
            ],
            "calibrated_finite_unit_interval": checks[
                "calibrated_test_probabilities_finite_unit_interval"
            ],
            "raw_min": float(
                loaded["frame"]["raw_probability"].to_numpy(dtype=float).min()
            ),
            "raw_max": float(
                loaded["frame"]["raw_probability"].to_numpy(dtype=float).max()
            ),
            "calibrated_min": float(
                loaded["frame"]["calibrated_probability"].to_numpy(dtype=float).min()
            ),
            "calibrated_max": float(
                loaded["frame"]["calibrated_probability"].to_numpy(dtype=float).max()
            ),
        },
        "frozen_alpha_lambda_verification": {
            "alpha_values": list(ALPHA_VALUES),
            "primary_alpha": PRIMARY_ALPHA,
            "source_csv": frozen_lambdas["source_csv"],
            "source_sha256": frozen_lambdas["source_sha256"],
            "lambdas": {
                unit: {str(alpha): lam for alpha, lam in values.items()}
                for unit, values in frozen_lambdas["lambdas"].items()
            },
            "exact_values_match_frozen_phase3_csv": True,
            "zero_coverage_fallback_absent": True,
        },
        "calibrator_reload_application": {
            "model_path": _rel(SELECTED_CALIBRATOR_MODEL),
            "model_sha256": frozen_hashes["calibrator_sha256"],
            "max_abs_diff": loaded["calibrator_max_abs_diff"],
            "reproduces_saved_probabilities": checks[
                "calibrator_reproduces_saved_calibrated_test_probabilities"
            ],
            "refitted": False,
        },
        "test_labels_loaded": False,
        "test_labels_accessed_during_preflight": False,
        "test_labels_authorized_only_after_preflight": True,
        "no_model_retraining": True,
        "no_calibrator_refitting": True,
        "no_threshold_tuning": True,
    }
    write_json(PREFLIGHT_JSON, payload)
    PREFLIGHT_MD.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_MD.write_text(render_preflight_markdown(payload), encoding="utf-8")
    if not all_passed:
        failed = [key for key, value in checks.items() if not value]
        raise RuntimeError(f"Phase 4 pre-flight checks failed: {failed}")
    return payload


# ---------------------------------------------------------------------------
# Authorized locked-test label loading and strict ID join
# ---------------------------------------------------------------------------
def require_preflight_gate(preflight_path: Path = PREFLIGHT_JSON) -> Dict[str, Any]:
    if not preflight_path.exists():
        raise FileNotFoundError(
            "Phase 4 pre-flight verification report must exist before test labels "
            "are accessed"
        )
    payload = read_json(preflight_path)
    if not payload.get("all_checks_passed"):
        raise ValueError("Phase 4 pre-flight verification did not pass")
    if payload.get("test_labels_loaded") is not False:
        raise ValueError("Pre-flight report must predate test label access")
    return payload


def load_locked_test_labels(
    test_ids: Sequence[str], *, require_preflight: bool = True
) -> pd.DataFrame:
    """Load authorized locked-test labels strictly by sample ID."""
    if require_preflight:
        require_preflight_gate()
    target_ids = [str(value) for value in test_ids]
    assert_unique_ids(target_ids, context="requested test IDs")
    if len(target_ids) != TEST_PARTITION_ROWS:
        raise ValueError(
            f"Expected {TEST_PARTITION_ROWS} test IDs, found {len(target_ids)}"
        )
    target_set = set(target_ids)
    labels: Dict[str, int] = {}
    seen_ids: set[str] = set()
    duplicate_ids: List[str] = []
    with open(OFFICIAL_COHORT_CSV, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        id_idx = header.index("id")
        y_idx = header.index(TARGET_COLUMN)
        for row in reader:
            row_id = row[id_idx]
            if row_id in seen_ids:
                duplicate_ids.append(row_id)
            seen_ids.add(row_id)
            if row_id not in target_set:
                continue
            raw = row[y_idx].strip()
            if raw == "":
                raise ValueError(
                    f"Missing locked-test label for sample ID {row_id!r}"
                )
            if raw not in {"0", "1"}:
                raise ValueError(
                    f"Invalid locked-test label for sample ID {row_id!r}: {raw!r}"
                )
            labels[row_id] = int(raw)
    if duplicate_ids:
        raise ValueError(
            f"Duplicate IDs detected in frozen cohort: {sorted(set(duplicate_ids))[:10]}"
        )
    if len(seen_ids) != 2431:
        raise ValueError(f"Unexpected frozen cohort rows: {len(seen_ids)}")
    validate_label_coverage(
        target_ids, labels, context="locked-test label join by sample ID"
    )
    return pd.DataFrame(
        {"id": target_ids, "y_loss": [labels[sample_id] for sample_id in target_ids]}
    )


def join_predictions_with_labels(
    test_frame: pd.DataFrame,
    labels: pd.DataFrame,
    test_ids: Sequence[str],
) -> pd.DataFrame:
    """Strict one-to-one ID join; rejects duplicates or missing labels."""
    if list(test_frame.columns) != list(dict.fromkeys(test_frame.columns)):
        raise ValueError("Duplicate columns in test feature frame")
    validate_test_id_alignment(
        test_frame["id"].tolist(), test_ids, context="test frame label join"
    )
    if TARGET_COLUMN not in labels.columns or "id" not in labels.columns:
        raise ValueError("Label table must contain id and y_loss columns")
    assert_unique_ids(labels["id"].astype(str).tolist(), context="test labels")
    label_ids = labels["id"].astype(str).tolist()
    validate_label_coverage(
        test_ids, dict(zip(label_ids, labels[TARGET_COLUMN].tolist())),
        context="locked-test label join",
    )
    missing_mask = labels[TARGET_COLUMN].isna()
    if missing_mask.any():
        missing_ids = labels.loc[missing_mask, "id"].astype(str).tolist()[:10]
        raise ValueError(f"Missing locked-test labels for IDs: {missing_ids}")
    labels_clean = labels[["id", TARGET_COLUMN]].copy()
    labels_clean["id"] = labels_clean["id"].astype(str)
    labels_clean[TARGET_COLUMN] = validate_binary_labels(
        labels_clean[TARGET_COLUMN].to_numpy(), context="test labels"
    )
    merged = test_frame.merge(
        labels_clean,
        on="id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if merged[TARGET_COLUMN].isna().any():
        raise ValueError("Missing locked-test labels after ID join")
    if len(merged) != len(test_ids) or merged["id"].tolist() != list(test_ids):
        raise ValueError("Locked-test join changed row count or ID ordering")
    return merged


# ---------------------------------------------------------------------------
# Frozen-policy metrics and test model/calibration evaluation
# ---------------------------------------------------------------------------
def group_aggregation_table(
    probabilities: Sequence[float] | np.ndarray,
    y_loss: Sequence[int] | np.ndarray,
    lambda_value: float,
    group_ids: Sequence[str],
) -> pd.DataFrame:
    """Per-group executed counts and bounded group loss for one frozen policy."""
    scores = validate_probability_vector(
        probabilities, context="group aggregation probabilities"
    )
    y = validate_binary_labels(y_loss, context="group aggregation labels")
    groups = np.asarray([str(value) for value in group_ids], dtype=object).reshape(-1)
    if not (len(scores) == len(y) == len(groups)):
        raise ValueError("Group aggregation input length mismatch")
    if any(value == "" for value in groups):
        raise ValueError("Group identifiers must be non-empty")
    executed, abstained = classify_executions(scores, lambda_value)
    row_loss = executed.astype(float) * y.astype(float)
    work = pd.DataFrame(
        {
            "group_id": groups,
            "executed": executed.astype(int),
            "executed_failure": (executed & (y == 1)).astype(int),
            "row_loss": row_loss,
        }
    )
    rows: List[Dict[str, Any]] = []
    for group_id, group in work.groupby("group_id", sort=True):
        size = int(len(group))
        executed_calls = int(group["executed"].sum())
        executed_failures = int(group["executed_failure"].sum())
        rows.append(
            {
                "group_id": str(group_id),
                "group_size": size,
                "executed_calls": executed_calls,
                "abstained_calls": int(size - executed_calls),
                "execution_coverage": compute_execution_coverage(
                    executed_calls, size
                ),
                "executed_failures": executed_failures,
                "group_bounded_loss": float(group["row_loss"].sum() / size),
                "has_executed_call": bool(executed_calls > 0),
                "has_executed_failure": bool(executed_failures > 0),
            }
        )
    table = pd.DataFrame(rows)
    if len(table) == 0:
        raise ValueError("No groups found for aggregation")
    return table


def group_level_mean_bounded_loss(
    probabilities: Sequence[float] | np.ndarray,
    y_loss: Sequence[int] | np.ndarray,
    lambda_value: float,
    group_ids: Sequence[str],
) -> float:
    table = group_aggregation_table(
        probabilities, y_loss, lambda_value, group_ids
    )
    return float(table["group_bounded_loss"].mean())


def summarize_execution_policy(
    probabilities: Sequence[float] | np.ndarray,
    y_loss: Sequence[int] | np.ndarray,
    lambda_value: float,
    group_ids: Sequence[str],
    *,
    policy_id: str,
    loss_unit: str,
    alpha: float | None = None,
    is_primary_policy: bool = False,
    policy_type: str = "frozen_crc",
    estimand: str = "",
) -> Dict[str, Any]:
    scores = validate_probability_vector(
        probabilities, context=f"{policy_id} probabilities"
    )
    y = validate_binary_labels(y_loss, context=f"{policy_id} labels")
    if len(scores) != len(y):
        raise ValueError(f"{policy_id}: score/label length mismatch")
    executed, abstained = classify_executions(scores, lambda_value)
    total = int(len(scores))
    executed_calls = int(executed.sum())
    abstained_calls = int(abstained.sum())
    executed_failures = int((executed & (y == 1)).sum())
    correctly_executed = int((executed & (y == 0)).sum())
    total_failures = int((y == 1).sum())
    group_table = group_aggregation_table(scores, y, lambda_value, group_ids)
    return {
        "policy_id": policy_id,
        "policy_type": policy_type,
        "loss_unit": loss_unit,
        "estimand": estimand,
        "alpha": float(alpha) if alpha is not None else float("nan"),
        "is_primary_alpha": bool(
            alpha is not None
            and math.isclose(float(alpha), PRIMARY_ALPHA, rel_tol=0.0, abs_tol=1e-12)
        ),
        "is_primary_policy": bool(is_primary_policy),
        "lambda_selected": float(lambda_value),
        "n_test_observations": total,
        "total_failures": total_failures,
        "overall_failure_rate": float(total_failures / total),
        "executed_calls": executed_calls,
        "abstained_calls": abstained_calls,
        "execution_coverage": compute_execution_coverage(executed_calls, total),
        "executed_failures": executed_failures,
        "correctly_executed_calls": correctly_executed,
        "empirical_joint_risk": compute_empirical_joint_risk(
            executed_failures, total
        ),
        "conditional_failure_rate": compute_conditional_failure_rate(
            executed_failures, executed_calls
        ),
        "group_level_mean_bounded_loss": float(
            group_table["group_bounded_loss"].mean()
        ),
        "n_test_groups": int(len(group_table)),
        "groups_with_executed_calls": int(
            group_table["has_executed_call"].sum()
        ),
        "groups_with_executed_failures": int(
            group_table["has_executed_failure"].sum()
        ),
    }


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    *,
    threshold: float = FIXED_DIAGNOSTIC_THRESHOLD,
) -> Dict[str, Any]:
    y = validate_binary_labels(y_true, context="classification metrics labels")
    p = validate_probability_vector(
        probabilities, context="classification metrics probabilities"
    )
    if len(y) != len(p):
        raise ValueError("Classification metrics length mismatch")
    if len(np.unique(y)) < 2:
        raise ValueError("Average precision / ROC-AUC require both classes")
    threshold = float(threshold)
    predicted_positive = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted_positive, labels=[0, 1]).ravel()
    calibration = calibration_metrics(y, p, n_bins=ECE_N_BINS)
    return {
        "n": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "observed_failure_rate": float((y == 1).sum() / len(y)),
        "mean_predicted_probability": float(p.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(calibration["brier_score"]),
        "log_loss": float(calibration["log_loss"]),
        "ece_10_bin": float(calibration["ece"]),
        "fixed_threshold": threshold,
        "prediction_rule": "p_fail >= threshold predicts failure (positive)",
        "precision_at_threshold": float(
            precision_score(y, predicted_positive, zero_division=0)
        ),
        "recall_at_threshold": float(
            recall_score(y, predicted_positive, zero_division=0)
        ),
        "f1_at_threshold": float(
            f1_score(y, predicted_positive, zero_division=0)
        ),
        "accuracy_at_threshold": float((y == predicted_positive).mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_model_and_calibration_tables(
    frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = validate_binary_labels(frame[TARGET_COLUMN].to_numpy(), context="test labels")
    raw = validate_probability_vector(
        frame["raw_probability"].to_numpy(dtype=float), context="test raw"
    )
    calibrated = validate_probability_vector(
        frame["calibrated_probability"].to_numpy(dtype=float),
        context="test calibrated",
    )
    raw_metrics = compute_classification_metrics(y, raw)
    calibrated_metrics = compute_classification_metrics(y, calibrated)

    model_rows = []
    calibration_rows = []
    confusion_rows = []
    for source, metrics, display in (
        ("raw", raw_metrics, "Raw LightGBM C probability"),
        ("calibrated_platt", calibrated_metrics, "Platt-calibrated probability"),
    ):
        model_row = {
            "probability_source": source,
            "probability_display": display,
            **metrics,
        }
        model_rows.append(model_row)
        calibration_rows.append(
            {
                "probability_source": source,
                "probability_display": display,
                "n": metrics["n"],
                "observed_failure_rate": metrics["observed_failure_rate"],
                "mean_predicted_probability": metrics["mean_predicted_probability"],
                "brier_score": metrics["brier_score"],
                "log_loss": metrics["log_loss"],
                "log_loss_clip_eps": LOG_LOSS_EPS,
                "ece_10_bin": metrics["ece_10_bin"],
                "ece_n_bins": ECE_N_BINS,
                "ece_binning": "equal-width 10 bins on [0,1], final bin closed at 1.0",
            }
        )
        confusion_rows.append(
            {
                "probability_source": source,
                "probability_display": display,
                "fixed_threshold": metrics["fixed_threshold"],
                "prediction_rule": metrics["prediction_rule"],
                "n": metrics["n"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "precision": metrics["precision_at_threshold"],
                "recall": metrics["recall_at_threshold"],
                "f1": metrics["f1_at_threshold"],
                "accuracy": metrics["accuracy_at_threshold"],
            }
        )
    model_df = pd.DataFrame(model_rows)
    calibration_df = pd.DataFrame(calibration_rows)
    # Add descriptive raw -> calibrated deltas on the calibrated/raw comparison.
    raw_brier = float(calibration_df.loc[0, "brier_score"])
    raw_log_loss = float(calibration_df.loc[0, "log_loss"])
    raw_ece = float(calibration_df.loc[0, "ece_10_bin"])
    calibration_df["delta_brier_vs_raw"] = (
        calibration_df["brier_score"] - raw_brier
    )
    calibration_df["delta_log_loss_vs_raw"] = (
        calibration_df["log_loss"] - raw_log_loss
    )
    calibration_df["delta_ece_vs_raw"] = (
        calibration_df["ece_10_bin"] - raw_ece
    )
    model_df["delta_average_precision_vs_raw"] = (
        model_df["average_precision"] - float(model_df.loc[0, "average_precision"])
    )
    model_df["delta_roc_auc_vs_raw"] = (
        model_df["roc_auc"] - float(model_df.loc[0, "roc_auc"])
    )
    confusion_df = pd.DataFrame(confusion_rows)
    return model_df, calibration_df, confusion_df


def build_policy_tables(
    frame: pd.DataFrame, frozen_lambdas: Mapping[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    y = validate_binary_labels(frame[TARGET_COLUMN].to_numpy(), context="test labels")
    calibrated = validate_probability_vector(
        frame["calibrated_probability"].to_numpy(dtype=float),
        context="test calibrated",
    )
    groups = frame[GROUP_COLUMN].astype(str).to_numpy()

    baseline = summarize_execution_policy(
        calibrated,
        y,
        ALL_EXECUTE_LAMBDA,
        groups,
        policy_id="all_execute_baseline",
        loss_unit="all_execute",
        alpha=None,
        is_primary_policy=False,
        policy_type="all_execute_baseline",
        estimand="All-execute baseline lambda=1.0 (100% coverage, no abstention)",
    )
    baseline_failures = int(baseline["executed_failures"])

    sensitivity_rows: List[Dict[str, Any]] = []
    for loss_unit in (GROUP_LOSS_UNIT, ROW_LOSS_UNIT):
        for alpha in ALPHA_VALUES:
            lam = float(frozen_lambdas["lambdas"][loss_unit][alpha])
            metadata = frozen_lambdas["metadata"][loss_unit][alpha]
            policy_prefix = "group_crc" if loss_unit == GROUP_LOSS_UNIT else "row_crc"
            row = summarize_execution_policy(
                calibrated,
                y,
                lam,
                groups,
                policy_id=f"{policy_prefix}_alpha_{alpha:g}",
                loss_unit=loss_unit,
                alpha=alpha,
                is_primary_policy=bool(
                    loss_unit == GROUP_LOSS_UNIT
                    and math.isclose(alpha, PRIMARY_ALPHA, rel_tol=0.0, abs_tol=1e-12)
                ),
                policy_type="frozen_group_crc" if loss_unit == GROUP_LOSS_UNIT else "frozen_row_crc",
                estimand=str(metadata["estimand"]),
            )
            row["phase3_calibration_corrected_risk_bound"] = float(
                metadata["phase3_calibration_corrected_risk_bound"]
            )
            sensitivity_rows.append(row)
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df["executed_failure_reduction_vs_all_execute"] = (
        baseline_failures - sensitivity_df["executed_failures"]
    )
    sensitivity_df["executed_failure_reduction_fraction_vs_all_execute"] = (
        sensitivity_df["executed_failure_reduction_vs_all_execute"]
        / baseline_failures
    )
    sensitivity_df["coverage_change_vs_all_execute"] = (
        sensitivity_df["execution_coverage"] - 1.0
    )
    sensitivity_df = sensitivity_df.sort_values(
        ["loss_unit", "alpha"], kind="stable"
    ).reset_index(drop=True)

    primary_row = sensitivity_df.loc[
        sensitivity_df["is_primary_policy"]
    ].copy()
    if len(primary_row) != 1:
        raise RuntimeError("Expected exactly one primary group-level alpha=0.05 policy")
    baseline["phase3_calibration_corrected_risk_bound"] = float("nan")
    baseline["executed_failure_reduction_vs_all_execute"] = 0
    baseline["executed_failure_reduction_fraction_vs_all_execute"] = 0.0
    baseline["coverage_change_vs_all_execute"] = 0.0
    selective_df = pd.concat(
        [primary_row, pd.DataFrame([baseline])],
        ignore_index=True,
    )
    ordered_columns = list(
        dict.fromkeys(
            list(baseline.keys())
            + [
                "phase3_calibration_corrected_risk_bound",
                "executed_failure_reduction_vs_all_execute",
                "executed_failure_reduction_fraction_vs_all_execute",
                "coverage_change_vs_all_execute",
            ]
        )
    )
    selective_df = selective_df[ordered_columns]
    return selective_df, sensitivity_df


# ---------------------------------------------------------------------------
# Category and group diagnostics
# ---------------------------------------------------------------------------
def build_test_category_diagnostics(
    frame: pd.DataFrame,
    frozen_lambdas: Mapping[str, Any],
) -> pd.DataFrame:
    primary_lambda = get_frozen_lambda(frozen_lambdas, GROUP_LOSS_UNIT, PRIMARY_ALPHA)
    prior = pd.read_csv(
        SPLIT_CATEGORY_DISTRIBUTION_CSV, dtype={"category": str}
    )
    prior_by_category = prior.set_index("category")
    categories = sorted(prior_by_category.index.astype(str).tolist())
    missing_categories = set(categories) - set(frame["category_short"].astype(str))
    if missing_categories:
        extra = sorted(set(frame["category_short"].astype(str)) - set(categories))
        if extra:
            categories = sorted(set(categories) | set(extra))
    rows: List[Dict[str, Any]] = []
    for category in categories:
        sub = frame.loc[frame["category_short"].astype(str).eq(category)]
        n = int(len(sub))
        if n == 0:
            raise ValueError(f"Benchmark category missing from test set: {category}")
        y = validate_binary_labels(
            sub[TARGET_COLUMN].to_numpy(), context=f"{category} test labels"
        )
        raw = validate_probability_vector(
            sub["raw_probability"].to_numpy(dtype=float),
            context=f"{category} raw probabilities",
        )
        calibrated = validate_probability_vector(
            sub["calibrated_probability"].to_numpy(dtype=float),
            context=f"{category} calibrated probabilities",
        )
        if not np.array_equal(sub[TARGET_COLUMN].to_numpy(dtype=int), y):
            raise ValueError("Internal category label mismatch")
        y0 = int((y == 0).sum())
        y1 = int((y == 1).sum())
        executed_mask, abstained_mask = classify_executions(
            calibrated, primary_lambda
        )
        executed_calls = int(executed_mask.sum())
        abstained_calls = int(abstained_mask.sum())
        executed_failures = int((executed_mask & (y == 1)).sum())
        correctly_executed = int((executed_mask & (y == 0)).sum())
        coverage = compute_execution_coverage(executed_calls, n)
        joint_risk = compute_empirical_joint_risk(executed_failures, n)
        few_executed = 0 < executed_calls < MIN_CATEGORY_EXECUTED_FOR_CONDITIONAL_RATE
        if executed_calls == 0:
            conditional_rate = float("nan")
            conditional_reason = "no_executed_observations_suppressed"
        elif few_executed:
            conditional_rate = float("nan")
            conditional_reason = (
                f"few_executed_observations_lt_"
                f"{MIN_CATEGORY_EXECUTED_FOR_CONDITIONAL_RATE}_suppressed"
            )
        else:
            conditional_rate = compute_conditional_failure_rate(
                executed_failures, executed_calls
            )
            conditional_reason = ""
        sparse_flag = category in SPARSE_CATEGORIES
        small_sample = n < MIN_CATEGORY_DIAGNOSTIC_N
        single_class = (y0 == 0) or (y1 == 0)
        minority_below_5 = min(y0, y1) < MIN_CATEGORY_CLASS_COUNT
        eligible = (not small_sample) and (not minority_below_5)
        if eligible:
            suppression_reason = ""
        elif sparse_flag and small_sample:
            suppression_reason = "sparse_category_small_sample_suppressed"
        elif small_sample:
            suppression_reason = "sample_size_below_20_suppressed"
        elif minority_below_5:
            suppression_reason = "minority_class_count_below_5_suppressed"
        elif single_class:
            suppression_reason = "single_class_category_suppressed"
        else:
            suppression_reason = "suppressed"
        row: Dict[str, Any] = {
            "category": category,
            "special_attention_flag": category in SPECIAL_ATTENTION_CATEGORIES,
            "sparse_category_flag": bool(sparse_flag),
            "n": n,
            "y_loss_0": y0,
            "y_loss_1": y1,
            "failure_rate": float(y1 / n),
            "raw_probability_mean": float(raw.mean()),
            "calibrated_probability_mean": float(calibrated.mean()),
            "diagnostic_metrics_computed": bool(eligible),
            "small_sample_flag": bool(small_sample),
            "single_class_flag": bool(single_class),
            "minority_class_below_5_flag": bool(minority_below_5),
            "diagnostic_suppression_reason": suppression_reason,
            "primary_group_policy_alpha": float(PRIMARY_ALPHA),
            "primary_group_policy_lambda": float(primary_lambda),
            "executed_calls": executed_calls,
            "abstained_calls": abstained_calls,
            "execution_coverage": coverage,
            "executed_failures": executed_failures,
            "correctly_executed_calls": correctly_executed,
            "joint_risk": joint_risk,
            "conditional_failure_rate": conditional_rate,
            "few_executed_observations_flag": bool(few_executed),
            "conditional_failure_rate_suppression_reason": conditional_reason,
        }
        metric_keys = [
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
        ]
        if eligible:
            raw_metrics = compute_classification_metrics(y, raw)
            cal_metrics = compute_classification_metrics(y, calibrated)
            row.update(
                {
                    "raw_average_precision": raw_metrics["average_precision"],
                    "calibrated_average_precision": cal_metrics[
                        "average_precision"
                    ],
                    "raw_roc_auc": raw_metrics["roc_auc"],
                    "calibrated_roc_auc": cal_metrics["roc_auc"],
                    "raw_brier_score": raw_metrics["brier_score"],
                    "calibrated_brier_score": cal_metrics["brier_score"],
                    "raw_log_loss": raw_metrics["log_loss"],
                    "calibrated_log_loss": cal_metrics["log_loss"],
                    "raw_ece": raw_metrics["ece_10_bin"],
                    "calibrated_ece": cal_metrics["ece_10_bin"],
                }
            )
        else:
            row.update({key: float("nan") for key in metric_keys})
        if category in prior_by_category.index:
            p = prior_by_category.loc[category]
            prior_test_n = int(p["test_count"])
            if prior_test_n != n:
                raise ValueError(
                    f"Category {category}: test n={n} disagrees with prior split audit n={prior_test_n}"
                )
            row.update(
                {
                    "prior_split_audit_test_n": prior_test_n,
                    "prior_split_audit_calibration_n": int(
                        p["calibration_count"]
                    ),
                    "calibration_share_pct": float(p["calibration_pct"]),
                    "test_share_pct": float(100.0 * n / TEST_PARTITION_ROWS),
                    "calibration_minus_test_share_diff_pp_prior_audit": float(
                        p["pct_point_diff_calibration_test"]
                    ),
                    "smd_calibration_vs_test_prior_audit": float(
                        p["smd_calibration_test"]
                    ),
                    "composition_shift_flag_abs_smd_ge_0.10": bool(
                        abs(float(p["smd_calibration_test"])) >= 0.10
                    ),
                }
            )
        else:
            row.update(
                {
                    "prior_split_audit_test_n": float("nan"),
                    "prior_split_audit_calibration_n": float("nan"),
                    "calibration_share_pct": float("nan"),
                    "test_share_pct": float(100.0 * n / TEST_PARTITION_ROWS),
                    "calibration_minus_test_share_diff_pp_prior_audit": float("nan"),
                    "smd_calibration_vs_test_prior_audit": float("nan"),
                    "composition_shift_flag_abs_smd_ge_0.10": False,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_test_group_diagnostics(
    frame: pd.DataFrame,
    frozen_lambdas: Mapping[str, Any],
) -> pd.DataFrame:
    primary_lambda = get_frozen_lambda(frozen_lambdas, GROUP_LOSS_UNIT, PRIMARY_ALPHA)
    y = validate_binary_labels(frame[TARGET_COLUMN].to_numpy(), context="test labels")
    calibrated = validate_probability_vector(
        frame["calibrated_probability"].to_numpy(dtype=float),
        context="test calibrated probabilities",
    )
    groups = frame[GROUP_COLUMN].astype(str).to_numpy()
    agg = group_aggregation_table(calibrated, y, primary_lambda, groups)
    work = frame.copy()
    work["group_id"] = groups
    work["y_loss"] = y
    work["calibrated_probability"] = calibrated
    rows: List[Dict[str, Any]] = []
    for group_id, group in work.groupby("group_id", sort=True):
        agg_row = agg.loc[agg["group_id"].eq(str(group_id))].iloc[0]
        y_group = group[TARGET_COLUMN].to_numpy(dtype=int)
        y0 = int((y_group == 0).sum())
        y1 = int((y_group == 1).sum())
        rows.append(
            {
                "group_id": str(group_id),
                "group_size": int(len(group)),
                "y_loss_0": y0,
                "y_loss_1": y1,
                "group_failure_rate": float(y1 / len(group)),
                "raw_probability_mean": float(
                    group["raw_probability"].mean()
                ),
                "raw_probability_min": float(group["raw_probability"].min()),
                "raw_probability_max": float(group["raw_probability"].max()),
                "calibrated_probability_mean": float(
                    group["calibrated_probability"].mean()
                ),
                "calibrated_probability_min": float(
                    group["calibrated_probability"].min()
                ),
                "calibrated_probability_max": float(
                    group["calibrated_probability"].max()
                ),
                "primary_group_policy_alpha": float(PRIMARY_ALPHA),
                "primary_group_policy_lambda": float(primary_lambda),
                "primary_executed_calls": int(agg_row["executed_calls"]),
                "primary_abstained_calls": int(agg_row["abstained_calls"]),
                "primary_execution_coverage": float(
                    agg_row["execution_coverage"]
                ),
                "primary_executed_failures": int(
                    agg_row["executed_failures"]
                ),
                "primary_group_bounded_loss": float(
                    agg_row["group_bounded_loss"]
                ),
                "has_executed_call": bool(agg_row["has_executed_call"]),
                "has_executed_failure": bool(agg_row["has_executed_failure"]),
                "mixed_label_group": bool(y0 > 0 and y1 > 0),
                "multi_member_group": bool(len(group) > 1),
                "categories_present": ";".join(
                    sorted(group["category_short"].astype(str).unique())
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures and reliability table
# ---------------------------------------------------------------------------
def build_test_reliability_bins(frame: pd.DataFrame) -> pd.DataFrame:
    y = validate_binary_labels(frame[TARGET_COLUMN].to_numpy(), context="test labels")
    parts: List[pd.DataFrame] = []
    for source, column in (
        ("raw", "raw_probability"),
        ("calibrated_platt", "calibrated_probability"),
    ):
        p = validate_probability_vector(
            frame[column].to_numpy(dtype=float), context=f"{source} reliability"
        )
        bins = reliability_bins(y, p, n_bins=ECE_N_BINS)
        bins.insert(0, "probability_source", source)
        parts.append(bins)
    return pd.concat(parts, ignore_index=True)


def plot_test_reliability_diagram(
    y: np.ndarray,
    probabilities: np.ndarray,
    bins: pd.DataFrame,
    path: Path,
    *,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = calibration_metrics(y, probabilities, n_bins=ECE_N_BINS)
    sub = bins.loc[bins["n"].gt(0)].sort_values("mean_predicted_probability")
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(
        sub["mean_predicted_probability"],
        sub["observed_failure_rate"],
        marker="o",
        color="#1f77b4",
        linewidth=1.6,
        label=(
            f"Test bins (Brier={metrics['brier_score']:.4f}, "
            f"ECE={metrics['ece']:.4f})"
        ),
    )
    for _, row in sub.iterrows():
        ax.annotate(
            f"n={int(row['n'])}",
            (float(row["mean_predicted_probability"]), float(row["observed_failure_rate"])),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )
    ax.set_xlabel("Mean predicted failure probability (10 equal-width bins)")
    ax.set_ylabel("Observed failure rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_test_precision_recall(
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_precision, raw_recall, _ = precision_recall_curve(y, raw)
    cal_precision, cal_recall, _ = precision_recall_curve(y, calibrated)
    raw_ap = float(average_precision_score(y, raw))
    cal_ap = float(average_precision_score(y, calibrated))
    baseline_rate = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot(
        raw_recall,
        raw_precision,
        color="#777777",
        linewidth=1.8,
        label=f"Raw (AP={raw_ap:.4f})",
    )
    ax.plot(
        cal_recall,
        cal_precision,
        color="#1f77b4",
        linewidth=1.5,
        linestyle="--",
        label=f"Platt-calibrated (AP={cal_ap:.4f})",
    )
    ax.axhline(
        baseline_rate,
        color="#d62728",
        linestyle=":",
        linewidth=1.2,
        label=f"Prevalence baseline ({baseline_rate:.4f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Locked-test precision-recall curves (LightGBM C)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_test_roc(
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_fpr, raw_tpr, _ = roc_curve(y, raw)
    cal_fpr, cal_tpr, _ = roc_curve(y, calibrated)
    raw_auc = float(roc_auc_score(y, raw))
    cal_auc = float(roc_auc_score(y, calibrated))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.plot(
        raw_fpr,
        raw_tpr,
        color="#777777",
        linewidth=1.8,
        label=f"Raw (ROC-AUC={raw_auc:.4f})",
    )
    ax.plot(
        cal_fpr,
        cal_tpr,
        color="#1f77b4",
        linewidth=1.5,
        linestyle="--",
        label=f"Platt-calibrated (ROC-AUC={cal_auc:.4f})",
    )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Locked-test ROC curves (LightGBM C)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_test_probability_distribution(
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0.0, 1.0, 21)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    panels = (
        ("Raw LightGBM C probability", raw, axes[0]),
        ("Platt-calibrated probability", calibrated, axes[1]),
    )
    for title, scores, ax in panels:
        ax.hist(
            scores[y == 0],
            bins=bins,
            alpha=0.60,
            color="#2ca02c",
            edgecolor="white",
            label=f"y_loss=0 (n={int((y == 0).sum())})",
        )
        ax.hist(
            scores[y == 1],
            bins=bins,
            alpha=0.55,
            color="#d62728",
            edgecolor="white",
            label=f"y_loss=1 (n={int((y == 1).sum())})",
        )
        ax.axvline(
            float(scores[y == 0].mean()),
            color="#2ca02c",
            linestyle="--",
            linewidth=1.1,
            alpha=0.9,
        )
        ax.axvline(
            float(scores[y == 1].mean()),
            color="#d62728",
            linestyle="--",
            linewidth=1.1,
            alpha=0.9,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted failure probability")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.20, axis="y")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Count")
    fig.suptitle("Locked-test probability distributions by observed label", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-row evaluation predictions, report, hashes, and manifest
# ---------------------------------------------------------------------------
def build_evaluation_predictions(
    frame: pd.DataFrame, frozen_lambdas: Mapping[str, Any]
) -> pd.DataFrame:
    y = validate_binary_labels(frame[TARGET_COLUMN].to_numpy(), context="test labels")
    raw = validate_probability_vector(
        frame["raw_probability"].to_numpy(dtype=float), context="test raw"
    )
    calibrated = validate_probability_vector(
        frame["calibrated_probability"].to_numpy(dtype=float),
        context="test calibrated",
    )
    out = pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "group_id_near_0.9": frame[GROUP_COLUMN].astype(str).to_numpy(),
            "category_short": frame["category_short"].astype(str).to_numpy(),
            "y_loss": y,
            "raw_probability": raw,
            "calibrated_probability": calibrated,
        }
    )
    out["raw_prediction_at_0.50"] = (raw >= FIXED_DIAGNOSTIC_THRESHOLD).astype(int)
    out["raw_correct_at_0.50"] = (
        out["raw_prediction_at_0.50"].to_numpy() == y
    ).astype(int)
    out["calibrated_prediction_at_0.50"] = (
        calibrated >= FIXED_DIAGNOSTIC_THRESHOLD
    ).astype(int)
    out["calibrated_correct_at_0.50"] = (
        out["calibrated_prediction_at_0.50"].to_numpy() == y
    ).astype(int)
    alpha_labels = {
        0.01: "0.01",
        0.025: "0.025",
        0.05: "0.05",
        0.10: "0.10",
    }
    for unit, prefix in ((GROUP_LOSS_UNIT, "group_crc"), (ROW_LOSS_UNIT, "row_crc")):
        for alpha in ALPHA_VALUES:
            lam = get_frozen_lambda(frozen_lambdas, unit, alpha)
            executed = apply_frozen_lambda(calibrated, lam)
            label = alpha_labels[alpha]
            out[f"{prefix}_execute_alpha_{label}"] = executed.astype(int)
            out[f"{prefix}_abstain_alpha_{label}"] = (~executed).astype(int)
            out[f"{prefix}_executed_failure_alpha_{label}"] = (
                executed & (y == 1)
            ).astype(int)
    group_primary_lambda = get_frozen_lambda(
        frozen_lambdas, GROUP_LOSS_UNIT, PRIMARY_ALPHA
    )
    row_primary_lambda = get_frozen_lambda(
        frozen_lambdas, ROW_LOSS_UNIT, PRIMARY_ALPHA
    )
    out["primary_group_crc_alpha_0.05_lambda"] = group_primary_lambda
    out["primary_group_crc_execute"] = out["group_crc_execute_alpha_0.05"]
    out["primary_group_crc_abstain"] = out["group_crc_abstain_alpha_0.05"]
    out["primary_group_crc_executed_failure"] = out[
        "group_crc_executed_failure_alpha_0.05"
    ]
    out["primary_group_crc_correct_execution"] = (
        (out["primary_group_crc_execute"].to_numpy() == 1) & (y == 0)
    ).astype(int)
    out["row_crc_alpha_0.05_lambda"] = row_primary_lambda
    return out


def get_software_versions() -> Dict[str, str]:
    from importlib import metadata

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "lightgbm",
        "joblib",
    ]
    versions: Dict[str, str] = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        if pd.isna(value):
            return "NA"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_exact(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    try:
        if pd.isna(value):
            return "NA"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    return f"{float(value):.{digits}f}"


def render_final_report(bundle: Mapping[str, Any]) -> str:
    frame: pd.DataFrame = bundle["frame"]
    model_df: pd.DataFrame = bundle["model_metrics"]
    calibration_df: pd.DataFrame = bundle["calibration_metrics"]
    confusion_df: pd.DataFrame = bundle["confusion_matrix"]
    selective_df: pd.DataFrame = bundle["selective_metrics"]
    sensitivity_df: pd.DataFrame = bundle["crc_sensitivity"]
    category_df: pd.DataFrame = bundle["category_diagnostics"]
    group_df: pd.DataFrame = bundle["group_diagnostics"]
    frozen = bundle["frozen_lambdas"]
    preflight = bundle["preflight"]
    preservation = bundle["phase2_phase3_preservation"]
    versions = bundle["software_versions"]
    phase3_cv = bundle["phase3_calibration_comparison"]

    raw_model = model_df.loc[model_df["probability_source"].eq("raw")].iloc[0]
    cal_model = model_df.loc[
        model_df["probability_source"].eq("calibrated_platt")
    ].iloc[0]
    raw_cal = calibration_df.loc[
        calibration_df["probability_source"].eq("raw")
    ].iloc[0]
    cal_cal = calibration_df.loc[
        calibration_df["probability_source"].eq("calibrated_platt")
    ].iloc[0]
    primary = selective_df.loc[selective_df["is_primary_policy"]].iloc[0]
    baseline = selective_df.loc[
        selective_df["policy_type"].eq("all_execute_baseline")
    ].iloc[0]
    group_sens = sensitivity_df.loc[
        sensitivity_df["loss_unit"].eq(GROUP_LOSS_UNIT)
    ].sort_values("alpha")
    row_sens = sensitivity_df.loc[
        sensitivity_df["loss_unit"].eq(ROW_LOSS_UNIT)
    ].sort_values("alpha")
    group_primary = group_sens.loc[
        group_sens["is_primary_policy"]
    ].iloc[0]
    row_primary = row_sens.loc[
        np.isclose(row_sens["alpha"].astype(float), PRIMARY_ALPHA)
    ].iloc[0]
    group_primary_lambda = get_frozen_lambda(
        frozen, GROUP_LOSS_UNIT, PRIMARY_ALPHA
    )
    y = frame[TARGET_COLUMN].astype(int).to_numpy()
    n_total = int(len(frame))
    n_failures = int((y == 1).sum())
    n_nonfailures = int((y == 0).sum())
    failure_rate = float(n_failures / n_total)
    group_size_dist = (
        group_df["group_size"].value_counts().sort_index().to_dict()
    )
    groups_with_exec = int(group_df["has_executed_call"].sum())
    groups_with_fail = int(group_df["has_executed_failure"].sum())
    # Phase 3 calibration comparison row for Platt and raw.
    raw_cv = phase3_cv.loc[phase3_cv["method"].eq("raw")].iloc[0]
    platt_cv = phase3_cv.loc[phase3_cv["method"].eq("platt")].iloc[0]
    phase3_group_meta = frozen["metadata"][GROUP_LOSS_UNIT][PRIMARY_ALPHA]
    delta_brier = float(cal_cal["brier_score"] - raw_cal["brier_score"])
    delta_log_loss = float(cal_cal["log_loss"] - raw_cal["log_loss"])
    delta_ece = float(cal_cal["ece_10_bin"] - raw_cal["ece_10_bin"])
    brier_improved = delta_brier < 0
    log_loss_improved = delta_log_loss < 0
    ece_improved = delta_ece < 0
    a_text = (
        f"On the locked test set, Platt calibration changed Brier Score from "
        f"{_fmt(raw_cal['brier_score'])} to {_fmt(cal_cal['brier_score'])} "
        f"(delta {_fmt(delta_brier)}, "
        f"{'improved' if brier_improved else 'did not improve'}), Log Loss from "
        f"{_fmt(raw_cal['log_loss'])} to {_fmt(cal_cal['log_loss'])} "
        f"(delta {_fmt(delta_log_loss)}, "
        f"{'improved' if log_loss_improved else 'did not improve'}), and ECE "
        f"(10 equal-width bins) from {_fmt(raw_cal['ece_10_bin'])} to "
        f"{_fmt(cal_cal['ece_10_bin'])} (delta {_fmt(delta_ece)}, "
        f"{'improved' if ece_improved else 'did not improve'}). The calibrator "
        "was frozen from Phase 3 training-OOF CV and was neither refit nor "
        "selected on test labels."
    )
    a_ap_delta = float(
        cal_model["average_precision"] - raw_model["average_precision"]
    )
    a_auc_delta = float(cal_model["roc_auc"] - raw_model["roc_auc"])
    prefix = [
        "# Phase 4 Final Locked-Test Evaluation Report",
        "",
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool "
        "Execution and Hallucination Mitigation in Small Language Model Agents  ",
        f"**Evaluation date:** {bundle['evaluation_date']}  ",
        "**Selected frozen system:** LightGBM Configuration C + Platt Scaling "
        "(frozen in Phase 2/3)  ",
        "**Primary policy:** Group-level CRC, alpha = 0.05, frozen "
        f"lambda = `{group_primary_lambda!r}`; execute iff calibrated "
        "`p_fail <= lambda`.  ",
        "**Scope:** One-time authorized final locked-test evaluation. No "
        "retraining, calibrator refitting, feature/hyperparameter change, "
        "threshold tuning, or Phase 2/3 artifact modification was performed.",
        "",
        "## 1. Frozen system, inputs, and methodology",
        "",
        "The evaluation system was fixed before test labels were authorized:",
        "",
        "- Model: `models/lightgbm/C_lightgbm.joblib`, parameter configuration C "
        f"(18 features), SHA-256 `{EXPECTED_LIGHTGBM_C_MODEL_SHA256}`.",
        "- Calibrator: `models/phase3/selected_calibrator.joblib` (Platt Scaling), "
        f"SHA-256 `{EXPECTED_SELECTED_CALIBRATOR_SHA256}`; loaded and applied "
        "without refitting.",
        "- Frozen cohort: `data/processed/phase2_official_ast_v1.csv`, SHA-256 "
        f"`{EXPECTED_DATASET_SHA256}`, rows = 2,431.",
        "- Frozen locked split: `data/processed/phase2_official_ast_split_v1.csv`, "
        f"SHA-256 `{EXPECTED_SPLIT_SHA256}`; test partition = "
        f"{n_total} rows / {len(group_df)} `group_id_near_0.9` groups.",
        "- Phase 3 manifest SHA-256: "
        f"`{EXPECTED_PHASE3_MANIFEST_SHA256}`; all 28 listed Phase 3 artifacts "
        "verified unchanged.",
        "",
        "**Execution rule and exact frozen thresholds.** For each frozen policy, "
        "a call is executed when calibrated `p_fail <= lambda` and abstained when "
        "`p_fail > lambda`; ties at `lambda` are executed. Lambdas were read "
        "with round-trip float parsing from `results/phase3/crc_threshold_results.csv` "
        "and verified against the exact frozen Phase 3 values; no threshold was "
        "estimated, searched, or rounded on test data.",
        "",
        "**Metrics.** Average Precision (AP), ROC-AUC, Brier Score, Log Loss "
        "(probabilities clipped only at `1e-15` for log evaluation), and ECE "
        "using the same 10 equal-width `[0,1]` bins as Phase 3 (final bin closed "
        "at 1.0). The diagnostic classification threshold is fixed at `0.50` "
        "(`p_fail >= 0.50` predicts failure); it is not tuned. Selective metrics "
        "use total test observations, executed calls, abstentions, coverage "
        "`executed / total`, executed failures, correctly executed calls "
        "(executed and `y_loss=0`), empirical joint risk "
        "`executed failures / total test observations`, conditional failure rate "
        "`executed failures / executed` (NA if no executions), and group-level "
        "mean bounded loss `mean_g [sum_{i in g} 1(p_i <= lambda) * y_loss_i / |g|]`.",
        "",
        "## 2. Pre-flight verification (completed before test label access)",
        "",
        f"Read-only pre-flight verification passed: **{preflight['all_checks_passed']}**. "
        "Reports: `results/phase4/test_preflight_verification.json` and "
        "`reports/phase4/PHASE4_FINAL_TEST_PREFLIGHT.md`. Test labels were not "
        "loaded during pre-flight.",
        "",
        "| Pre-flight check | Passed |",
        "|---|---|",
    ]
    for name, passed in preflight["checks"].items():
        prefix.append(f"| `{name}` | {bool(passed)} |")
    prefix.extend(
        [
            "",
            "The locked-test predictions contain no label columns, align "
            "exactly to the 608 frozen test IDs, have finite probabilities in "
            "`[0,1]`, and the frozen calibrator reproduces the saved calibrated "
            "probabilities (max abs diff "
            f"`{preflight['calibrator_reload_application']['max_abs_diff']:.3g}`). "
            f"Phase 2/3 preservation snapshot: {preservation['n_files_checked']} "
            f"files checked, unchanged = **{preservation['unchanged']}**.",
            "",
            "## 3. Locked-test set and authorized label join",
            "",
            f"- Test observations: **{n_total}**; failures (`y_loss=1`): "
            f"**{n_failures}** ({_fmt(failure_rate)}); non-failures: "
            f"**{n_nonfailures}**.",
            f"- Unique test groups: **{len(group_df)}**; group-size distribution: "
            + ", ".join(
                f"size {size}: {count}" for size, count in group_size_dist.items()
            )
            + ".",
            "- Labels were loaded only after the pre-flight report passed and "
            "joined one-to-one on `id`; the join verified 608 rows, no duplicate "
            "IDs, no missing labels, and exact test-partition correspondence. "
            "Binary labels were validated as `{0,1}`.",
            "",
            "## 4. Raw vs Platt-calibrated probability metrics",
            "",
            "| Probability | AP | ROC-AUC | Brier | Log Loss | ECE (10-bin) | "
            "Precision@0.50 | Recall@0.50 | F1@0.50 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Raw LightGBM C | {_fmt(raw_model['average_precision'])} | "
            f"{_fmt(raw_model['roc_auc'])} | {_fmt(raw_model['brier_score'])} | "
            f"{_fmt(raw_model['log_loss'])} | {_fmt(raw_model['ece_10_bin'])} | "
            f"{_fmt(raw_model['precision_at_threshold'])} | "
            f"{_fmt(raw_model['recall_at_threshold'])} | "
            f"{_fmt(raw_model['f1_at_threshold'])} |",
            f"| Platt-calibrated | {_fmt(cal_model['average_precision'])} | "
            f"{_fmt(cal_model['roc_auc'])} | {_fmt(cal_model['brier_score'])} | "
            f"{_fmt(cal_model['log_loss'])} | {_fmt(cal_model['ece_10_bin'])} | "
            f"{_fmt(cal_model['precision_at_threshold'])} | "
            f"{_fmt(cal_model['recall_at_threshold'])} | "
            f"{_fmt(cal_model['f1_at_threshold'])} |",
            "",
            "| Calibration summary | Mean predicted | Observed failure rate | "
            "Brier | Log Loss | ECE |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Raw | {_fmt(raw_cal['mean_predicted_probability'])} | "
            f"{_fmt(raw_cal['observed_failure_rate'])} | "
            f"{_fmt(raw_cal['brier_score'])} | {_fmt(raw_cal['log_loss'])} | "
            f"{_fmt(raw_cal['ece_10_bin'])} |",
            f"| Platt-calibrated | {_fmt(cal_cal['mean_predicted_probability'])} | "
            f"{_fmt(cal_cal['observed_failure_rate'])} | "
            f"{_fmt(cal_cal['brier_score'])} | {_fmt(cal_cal['log_loss'])} | "
            f"{_fmt(cal_cal['ece_10_bin'])} |",
            "",
            "**Fixed diagnostic threshold 0.50 confusion matrix** "
            "(`p_fail >= 0.50` predicts failure; TN/FP/FN/TP):",
            "",
            "| Probability | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in confusion_df.iterrows():
        prefix.append(
            f"| {row['probability_source']} | {int(row['tn'])} | "
            f"{int(row['fp'])} | {int(row['fn'])} | {int(row['tp'])} | "
            f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | "
            f"{_fmt(row['f1'])} | {_fmt(row['accuracy'])} |"
        )
    prefix.extend(
        [
            "",
            "Figures: raw reliability diagram "
            "(`figures/raw_reliability_diagram.png`), calibrated reliability "
            "diagram (`figures/calibrated_reliability_diagram.png`), "
            "precision-recall curve (`figures/precision_recall_curve.png`), ROC "
            "curve (`figures/roc_curve.png`), and probability distribution "
            "comparison (`figures/probability_distribution_comparison.png`).",
            "",
            "## 5. Primary selective policy: group-level CRC at alpha = 0.05",
            "",
            f"Frozen lambda = `{group_primary_lambda!r}` (unrounded). "
            f"Loss unit: `near_duplicate_groups`; estimand: "
            f"{primary['estimand']}.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Total test observations | {int(primary['n_test_observations'])} |",
            f"| Executed calls | {int(primary['executed_calls'])} |",
            f"| Abstained calls | {int(primary['abstained_calls'])} |",
            f"| Execution coverage | {_fmt(primary['execution_coverage'])} |",
            f"| Executed failures | {int(primary['executed_failures'])} |",
            f"| Correctly executed calls | {int(primary['correctly_executed_calls'])} |",
            f"| Empirical joint risk (executed failures / 608) | "
            f"{_fmt(primary['empirical_joint_risk'])} |",
            f"| Conditional failure rate (executed failures / executed) | "
            f"{_fmt(primary['conditional_failure_rate'])} |",
            f"| Group-level mean bounded loss | "
            f"{_fmt(primary['group_level_mean_bounded_loss'])} |",
            f"| Number of test groups | {int(primary['n_test_groups'])} |",
            f"| Groups with >=1 executed call | "
            f"{int(primary['groups_with_executed_calls'])} |",
            f"| Groups with executed failures | "
            f"{int(primary['groups_with_executed_failures'])} |",
            f"| Total failures in test set | {int(primary['total_failures'])} |",
            f"| Overall failure rate | {_fmt(primary['overall_failure_rate'])} |",
            "",
            "The corrected calibration-stage CRC bound for this frozen policy "
            f"was `{_fmt_exact(phase3_group_meta['phase3_calibration_corrected_risk_bound'], 6)}` "
            "on the calibration partition. That calibration bound is **not** the "
            "observed test risk and is **not** proved by this test sample. The "
            "reported empirical joint risk above is a descriptive test-set ratio.",
            "",
            "## 6. Frozen CRC sensitivity: group-level and row-level policies",
            "",
            "The two loss units define distinct estimands and are reported "
            "separately. No alpha or policy was selected using test results.",
            "",
            "### 6a. Group-level frozen CRC (all four frozen alphas)",
            "",
            "| Alpha | Lambda | Executed | Abstained | Coverage | Exec failures | "
            "Joint risk | Conditional failure rate | Group mean bounded loss | "
            "Groups with executed | Groups with failures |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in group_sens.iterrows():
        prefix.append(
            f"| {_fmt(row['alpha'], 3)} | {_fmt_exact(row['lambda_selected'], 6)} | "
            f"{int(row['executed_calls'])} | {int(row['abstained_calls'])} | "
            f"{_fmt(row['execution_coverage'])} | {int(row['executed_failures'])} | "
            f"{_fmt(row['empirical_joint_risk'])} | "
            f"{_fmt(row['conditional_failure_rate'])} | "
            f"{_fmt(row['group_level_mean_bounded_loss'])} | "
            f"{int(row['groups_with_executed_calls'])} | "
            f"{int(row['groups_with_executed_failures'])} |"
        )
    prefix.extend(
        [
            "",
            "### 6b. Row-level frozen CRC (all four frozen alphas)",
            "",
            "| Alpha | Lambda | Executed | Abstained | Coverage | Exec failures | "
            "Joint risk | Conditional failure rate | Group mean bounded loss | "
            "Groups with executed | Groups with failures |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in row_sens.iterrows():
        prefix.append(
            f"| {_fmt(row['alpha'], 3)} | {_fmt_exact(row['lambda_selected'], 6)} | "
            f"{int(row['executed_calls'])} | {int(row['abstained_calls'])} | "
            f"{_fmt(row['execution_coverage'])} | {int(row['executed_failures'])} | "
            f"{_fmt(row['empirical_joint_risk'])} | "
            f"{_fmt(row['conditional_failure_rate'])} | "
            f"{_fmt(row['group_level_mean_bounded_loss'])} | "
            f"{int(row['groups_with_executed_calls'])} | "
            f"{int(row['groups_with_executed_failures'])} |"
        )
    baseline_failures = int(baseline["executed_failures"])
    reduction = int(baseline_failures - primary["executed_failures"])
    reduction_fraction = float(reduction / baseline_failures)
    prefix.extend(
        [
            "",
            "## 7. All-execute baseline and coverage-risk tradeoff",
            "",
            "| Policy | Alpha | Lambda | Coverage | Exec failures | Overall failure "
            "rate | Joint risk | Conditional failure rate | Group mean bounded loss |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| All-execute baseline | NA | 1.000000 | "
            f"{_fmt(baseline['execution_coverage'])} | "
            f"{int(baseline['executed_failures'])} | "
            f"{_fmt(baseline['overall_failure_rate'])} | "
            f"{_fmt(baseline['empirical_joint_risk'])} | "
            f"{_fmt(baseline['conditional_failure_rate'])} | "
            f"{_fmt(baseline['group_level_mean_bounded_loss'])} |",
            f"| Primary group CRC (alpha=0.05) | 0.050 | "
            f"{_fmt_exact(primary['lambda_selected'], 6)} | "
            f"{_fmt(primary['execution_coverage'])} | "
            f"{int(primary['executed_failures'])} | "
            f"{_fmt(primary['overall_failure_rate'])} | "
            f"{_fmt(primary['empirical_joint_risk'])} | "
            f"{_fmt(primary['conditional_failure_rate'])} | "
            f"{_fmt(primary['group_level_mean_bounded_loss'])} |",
            "",
            f"The all-execute baseline has 100% coverage, {baseline_failures} total "
            f"failures, and an overall failure rate of "
            f"{_fmt(baseline['overall_failure_rate'])}. The primary group policy "
            f"executes {int(primary['executed_calls'])}/{n_total} calls "
            f"({_fmt(primary['execution_coverage'])} coverage), abstaining on "
            f"{int(primary['abstained_calls'])} calls, and reduces executed "
            f"failures by {reduction} ({_fmt(reduction_fraction)} of all-execute "
            f"failures) while sacrificing {_fmt(1.0 - float(primary['execution_coverage']))} "
            "coverage. This is descriptive evidence of the coverage-risk "
            "tradeoff on this test set; the frozen policy was not modified after "
            "observing it.",
            "",
            "## 8. Category-wise diagnostics and composition comparison",
            "",
            "All 10 benchmark categories are reported. Category information was "
            "not used to tune any policy. Diagnostic discrimination/calibration "
            "metrics require `n >= 20` and at least 5 observations in each class; "
            "otherwise they are suppressed and flagged. Conditional failure "
            "rates are suppressed when fewer than "
            f"{MIN_CATEGORY_EXECUTED_FOR_CONDITIONAL_RATE} calls are executed in "
            "a category. Counts, coverage, and joint risk remain descriptive and "
            "carry the same small-sample flags.",
            "",
            "### 8a. Category probability metrics and split-audit composition",
            "",
            "| Category | n (fail rate) | Raw/Cal AP | Raw/Cal AUC | Raw/Cal Brier | "
            "Raw/Cal ECE | Cal share vs test share (pp diff, SMD) | Status/flags |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in category_df.iterrows():
        if bool(row["diagnostic_metrics_computed"]):
            metric_text = (
                f"{_fmt(row['raw_average_precision'])}/ "
                f"{_fmt(row['calibrated_average_precision'])}"
            )
            auc_text = (
                f"{_fmt(row['raw_roc_auc'])}/ {_fmt(row['calibrated_roc_auc'])}"
            )
            brier_text = (
                f"{_fmt(row['raw_brier_score'])}/ "
                f"{_fmt(row['calibrated_brier_score'])}"
            )
            ece_text = f"{_fmt(row['raw_ece'])}/ {_fmt(row['calibrated_ece'])}"
        else:
            metric_text = "suppressed"
            auc_text = "suppressed"
            brier_text = "suppressed"
            ece_text = "suppressed"
        flags = []
        if bool(row["special_attention_flag"]):
            flags.append("special-attention")
        if bool(row["sparse_category_flag"]):
            flags.append("sparse")
        if bool(row["small_sample_flag"]):
            flags.append("n<20")
        if bool(row["minority_class_below_5_flag"]):
            flags.append("minority<class<5")
        if bool(row["composition_shift_flag_abs_smd_ge_0.10"]):
            flags.append("composition|SMD|>=0.10")
        if not bool(row["diagnostic_metrics_computed"]):
            flags.append(str(row["diagnostic_suppression_reason"]))
        composition = (
            f"{_fmt(row['calibration_share_pct'], 2)}% vs "
            f"{_fmt(row['test_share_pct'], 2)}% "
            f"({_fmt(row['calibration_minus_test_share_diff_pp_prior_audit'], 2)} pp, "
            f"SMD {_fmt(row['smd_calibration_vs_test_prior_audit'], 3)})"
        )
        prefix.append(
            f"| `{row['category']}` | {int(row['n'])} "
            f"({_fmt(row['failure_rate'])}) | {metric_text} | {auc_text} | "
            f"{brier_text} | {ece_text} | {composition} | "
            f"{'; '.join(flags) if flags else 'eligible'} |"
        )
    prefix.extend(
        [
            "",
            "### 8b. Category-level primary group-policy selective diagnostics",
            "",
            "| Category | n | Executed/Abstained | Coverage | Exec failures | "
            "Conditional failure rate | Joint risk | Flags/notes |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in category_df.iterrows():
        notes = []
        if bool(row["few_executed_observations_flag"]):
            notes.append("few executed (<10): conditional rate suppressed")
        elif str(row["conditional_failure_rate_suppression_reason"]):
            notes.append(str(row["conditional_failure_rate_suppression_reason"]))
        if bool(row["special_attention_flag"]):
            notes.append("special-attention")
        if bool(row["composition_shift_flag_abs_smd_ge_0.10"]):
            notes.append("composition shift flagged")
        if not notes and not bool(row["diagnostic_metrics_computed"]):
            notes.append(str(row["diagnostic_suppression_reason"]))
        prefix.append(
            f"| `{row['category']}` | {int(row['n'])} | "
            f"{int(row['executed_calls'])}/{int(row['abstained_calls'])} | "
            f"{_fmt(row['execution_coverage'])} | "
            f"{int(row['executed_failures'])} | "
            f"{_fmt(row['conditional_failure_rate']) if not pd.isna(row['conditional_failure_rate']) else 'NA (suppressed)'} | "
            f"{_fmt(row['joint_risk'])} | "
            f"{'; '.join(notes) if notes else 'eligible'} |"
        )
    prefix.extend(
        [
            "",
            "**Special-attention categories.** "
            "`live_simple` has n = "
            f"{int(category_df.loc[category_df['category'].eq('live_simple'), 'n'].iloc[0])} "
            f"and its calibration-vs-test share shift is "
            f"{_fmt(category_df.loc[category_df['category'].eq('live_simple'), 'calibration_minus_test_share_diff_pp_prior_audit'].iloc[0], 2)} pp "
            "(SMD "
            f"{_fmt(category_df.loc[category_df['category'].eq('live_simple'), 'smd_calibration_vs_test_prior_audit'].iloc[0], 3)}"
            "), the largest localized composition imbalance in the Phase 2 split "
            "audit; estimates should be read with that shift in mind. "
            "`live_parallel` (n = "
            f"{int(category_df.loc[category_df['category'].eq('live_parallel'), 'n'].iloc[0])}) "
            "and `live_parallel_multiple` (n = "
            f"{int(category_df.loc[category_df['category'].eq('live_parallel_multiple'), 'n'].iloc[0])}) "
            "are sparse and have suppressed metrics. `javascript` (n = "
            f"{int(category_df.loc[category_df['category'].eq('javascript'), 'n'].iloc[0])}) "
            "is below the n>=20 diagnostic threshold. `java` (n = "
            f"{int(category_df.loc[category_df['category'].eq('java'), 'n'].iloc[0])}) "
            "crosses the n>=20 threshold on test, but it had only n=18 in "
            "calibration and is retained as special-attention because its "
            "failure rate is high ("
            f"{_fmt(category_df.loc[category_df['category'].eq('java'), 'failure_rate'].iloc[0])}"
            ") and its test category metrics remain sensitive to small counts. "
            "`parallel_multiple` and `simple` have minority-class counts below 5 "
            "on test and therefore suppressed diagnostic metrics; sparse/small "
            "cells must not be used to support category-specific guarantees.",
            "",
            "## 9. Group-level test diagnostics",
            "",
            f"The {n_total} test rows form **{len(group_df)}** `group_id_near_0.9` "
            "groups (Phase 2 split audit originally reported 578 groups and zero "
            "group overlap with train/calibration). Group sizes: "
            + ", ".join(f"size {size}: {count}" for size, count in group_size_dist.items())
            + ". "
            f"Multi-member groups: {int(group_df['multi_member_group'].sum())}; "
            f"mixed-label groups: {int(group_df['mixed_label_group'].sum())}. "
            f"Under the primary policy, {groups_with_exec} groups have at least "
            f"one executed call and {groups_with_fail} groups contain an executed "
            f"failure; mean within-group bounded loss across all {len(group_df)} "
            f"groups is {_fmt(primary['group_level_mean_bounded_loss'])}. Per-group "
            "details are in `results/phase4/test_group_diagnostics.csv`.",
            "",
            "## 10. Visualizations",
            "",
            "### Raw reliability diagram (test set)",
            "![Raw reliability diagram](figures/raw_reliability_diagram.png)",
            "",
            "### Platt-calibrated reliability diagram (test set)",
            "![Calibrated reliability diagram](figures/calibrated_reliability_diagram.png)",
            "",
            "### Precision-recall curves",
            "![Precision-recall curve](figures/precision_recall_curve.png)",
            "",
            "### ROC curves",
            "![ROC curve](figures/roc_curve.png)",
            "",
            "### Probability distribution comparison",
            "![Probability distribution comparison](figures/probability_distribution_comparison.png)",
            "",
        ]
    )

    eligible_categories = category_df.loc[
        category_df["diagnostic_metrics_computed"], "category"
    ].tolist()
    suppressed_categories = category_df.loc[
        ~category_df["diagnostic_metrics_computed"], "category"
    ].tolist()
    eligible_coverage = category_df.loc[
        category_df["diagnostic_metrics_computed"], "execution_coverage"
    ]
    coverage_span = (
        f"{_fmt(eligible_coverage.min())} to {_fmt(eligible_coverage.max())}"
        if len(eligible_coverage)
        else "NA"
    )
    joint_relation = (
        "below" if float(primary["empirical_joint_risk"]) <= PRIMARY_ALPHA else "above"
    )
    cond_relation = (
        "below" if float(primary["conditional_failure_rate"]) <= PRIMARY_ALPHA else "above"
    )
    brier_check = "improved" if brier_improved else "did not improve"
    loglosss_check = "improved" if log_loss_improved else "did not improve"
    ece_check = "improved" if ece_improved else "did not improve"
    consistency_word = (
        "consistent"
        if (brier_improved and log_loss_improved and ece_improved)
        else "not fully consistent"
    )
    live_simple_row = category_df.loc[
        category_df["category"].eq("live_simple")
    ].iloc[0]
    java_row = category_df.loc[category_df["category"].eq("java")].iloc[0]
    java_cal_brier_worse = float(java_row["calibrated_brier_score"]) > float(
        java_row["raw_brier_score"]
    )
    java_cal_ece_worse = float(java_row["calibrated_ece"]) > float(
        java_row["raw_ece"]
    )
    java_calibration_note = (
        "On `java`, Platt-calibrated Brier "
        f"({_fmt(java_row['calibrated_brier_score'])}) and ECE "
        f"({_fmt(java_row['calibrated_ece'])}) were "
        + (
            "worse"
            if (java_cal_brier_worse or java_cal_ece_worse)
            else "not worse"
        )
        + " than raw "
        f"({_fmt(java_row['raw_brier_score'])} and "
        f"{_fmt(java_row['raw_ece'])}), so category-level calibration gains "
        "were not uniform and the pooled improvement should not be assumed to "
        "hold in every small/high-failure category. "
    )
    live_simple_note = (
        "On `live_simple`, the primary policy covered only "
        f"{_fmt(live_simple_row['execution_coverage'])} of its calls with "
        f"{int(live_simple_row['executed_failures'])} executed failures "
        f"(joint risk {_fmt(live_simple_row['joint_risk'])}, conditional rate "
        f"{_fmt(live_simple_row['conditional_failure_rate'])}); these estimates "
        "are accompanied by the largest calibration-vs-test composition shift. "
    )
    prefix.extend(
        [
            "## 11. Statistical interpretation and required discussion (A-J)",
            "",
            "### A. Did Platt improve probability performance on the test set?",
            a_text + " The fixed 0.50 precision/recall/F1 changed from "
            f"{_fmt(raw_model['precision_at_threshold'])}/"
            f"{_fmt(raw_model['recall_at_threshold'])}/"
            f"{_fmt(raw_model['f1_at_threshold'])} (raw) to "
            f"{_fmt(cal_model['precision_at_threshold'])}/"
            f"{_fmt(cal_model['recall_at_threshold'])}/"
            f"{_fmt(cal_model['f1_at_threshold'])} (calibrated). These are "
            "diagnostic threshold summaries, not a threshold-optimization result.",
            "",
            "### B. Ranking performance",
            f"Average Precision was {_fmt(raw_model['average_precision'])} (raw) and "
            f"{_fmt(cal_model['average_precision'])} (calibrated; delta "
            f"{_fmt(a_ap_delta, 6)}). ROC-AUC was {_fmt(raw_model['roc_auc'])} "
            f"(raw) and {_fmt(cal_model['roc_auc'])} (calibrated; delta "
            f"{_fmt(a_auc_delta, 6)}). Platt Scaling is a monotone logistic "
            "recalibration of the raw score, so it is expected to preserve "
            "ranking; any reported difference here is numerical and does not "
            "represent new discriminative learning on test data.",
            "",
            "### C. Coverage of the primary policy",
            f"At frozen group-level alpha = 0.05, lambda = "
            f"`{group_primary_lambda!r}`, the policy executed "
            f"{int(primary['executed_calls'])} of {n_total} test calls "
            f"({_fmt(primary['execution_coverage'])} coverage) and abstained on "
            f"{int(primary['abstained_calls'])} ("
            f"{_fmt(1.0 - float(primary['execution_coverage']))} abstention rate). "
            f"It executed {int(primary['correctly_executed_calls'])} non-failing "
            "calls correctly.",
            "",
            "### D. Empirical joint risk",
            f"The primary policy produced {int(primary['executed_failures'])} "
            f"executed failures among {n_total} test observations, for empirical "
            f"joint risk {_fmt(primary['empirical_joint_risk'])} "
            f"({joint_relation} alpha = 0.05 on this sample). The group-level "
            f"mean bounded loss was {_fmt(primary['group_level_mean_bounded_loss'])}. "
            "These are observed test-sample estimates, not proofs that the "
            "finite-sample CRC expectation bound holds in deployment. The "
            "calibration-stage corrected bound "
            f"({_fmt_exact(phase3_group_meta['phase3_calibration_corrected_risk_bound'], 6)}) "
            "is not the observed test risk and is not established by this test "
            "sample.",
            "",
            "### E. Conditional failure rate",
            f"Among executed calls, the conditional failure rate was "
            f"{_fmt(primary['conditional_failure_rate'])} "
            f"({int(primary['executed_failures'])}/{int(primary['executed_calls'])}), "
            f"{cond_relation} alpha = 0.05. CRC controls the bounded joint "
            "execution-failure loss in its stated estimand; it does **not** "
            "guarantee or directly control the conditional failure rate among "
            "executed calls. A conditional rate below or above alpha on this "
            "test sample must not be interpreted as CRC control of that ratio.",
            "",
            "### F. Reduction compared with the all-execute baseline",
            f"All-execute baseline: 100% coverage, {baseline_failures} failures, "
            f"overall failure rate {_fmt(baseline['overall_failure_rate'])}. "
            f"The primary policy executed failures = {int(primary['executed_failures'])}, "
            f"a reduction of {reduction} failures ({_fmt(reduction_fraction)} of "
            f"baseline failures) at the cost of {_fmt(1.0 - float(primary['execution_coverage']))} "
            "coverage. The all-execute baseline itself reflects the overall "
            "test failure prevalence and provides the reference for this "
            "coverage-risk tradeoff; no policy was changed to improve this "
            "descriptive tradeoff.",
            "",
            "### G. Category consistency and small-sample limitations",
            f"Diagnostic probability metrics were computed for "
            f"{', '.join(f'`{c}`' for c in eligible_categories) if eligible_categories else 'no categories'}; "
            "suppressed categories were "
            f"{', '.join(f'`{c}`' for c in suppressed_categories) if suppressed_categories else 'none'}. "
            f"Conditional failure rates were also suppressed where executed calls "
            f"were < {MIN_CATEGORY_EXECUTED_FOR_CONDITIONAL_RATE}. Within the "
            f"eligible categories, primary-policy coverage ranged from "
            f"{coverage_span}, showing category-level heterogeneity. "
            + java_calibration_note
            + live_simple_note
            + "`live_simple` is central to composition sensitivity because its "
            "test share is lower than its calibration share and the prior split "
            "audit recorded the largest calibration-vs-test category SMD; "
            "`live_parallel`, `live_parallel_multiple`, and `javascript` are "
            "small cells, and `java` is small/high-failure and was also "
            "suppressed in Phase 3 calibration diagnostics. Category results "
            "are descriptive and do not support category-specific guarantees; "
            "all categories are reported rather than cherry-picked, including "
            "those with high or low apparent risk.",
            "",
            "### H. Row-level versus group-level differences",
            f"At alpha = 0.05, the frozen group policy used lambda = "
            f"`{group_primary_lambda!r}` and executed "
            f"{int(group_primary['executed_calls'])} calls with "
            f"{int(group_primary['executed_failures'])} executed failures, "
            f"joint risk {_fmt(group_primary['empirical_joint_risk'])}, "
            f"group mean bounded loss {_fmt(group_primary['group_level_mean_bounded_loss'])}, "
            f"and conditional failure rate {_fmt(group_primary['conditional_failure_rate'])}. "
            f"The frozen row policy used lambda = "
            f"`{get_frozen_lambda(frozen, ROW_LOSS_UNIT, PRIMARY_ALPHA)!r}` and "
            f"executed {int(row_primary['executed_calls'])} calls with "
            f"{int(row_primary['executed_failures'])} executed failures, "
            f"joint risk {_fmt(row_primary['empirical_joint_risk'])}, "
            f"group mean bounded loss {_fmt(row_primary['group_level_mean_bounded_loss'])}, "
            f"and conditional failure rate {_fmt(row_primary['conditional_failure_rate'])}. "
            "The two policies target distinct estimands: the row policy targets "
            "a row-weighted expected joint loss and requires row exchangeability "
            "(not established because near-duplicate groups remain in the data), "
            "whereas the group policy targets a group-uniform within-group "
            "expected bounded loss and requires whole-group exchangeability. "
            "They must not be averaged, merged, or selected between using test "
            "results.",
            "",
            "### I. Dataset, clustering, and finite-sample uncertainty",
            f"This is one locked test split of {n_total} observations from "
            f"{len(group_df)} near-duplicate groups, with multi-member and "
            "mixed-label groups, small category cells, and a documented "
            "localized category-composition imbalance (`live_simple`). Rows "
            "within groups are clustered and not independent for row-level "
            "uncertainty; split-level category comparisons and finite test "
            "counts add uncertainty. No test-based confidence interval, "
            "resampling audit, threshold retuning, or policy selection was "
            "performed, and no empirical result from this single test sample "
            "proves a distribution-free finite-sample guarantee. The CRC "
            "statements remain conditional on the stated exchangeability and "
            "frozen-system assumptions, which cannot be proven by one test set.",
            "",
            "### J. Consistency with Phase 3",
            f"Phase 3 grouped-CV calibration metrics (training OOF only) were: "
            f"raw Brier {_fmt(raw_cv['cv_pooled_brier_score'])}, Log Loss "
            f"{_fmt(raw_cv['cv_pooled_log_loss'])}, ECE {_fmt(raw_cv['cv_pooled_ece'])}; "
            f"Platt Brier {_fmt(platt_cv['cv_pooled_brier_score'])}, Log Loss "
            f"{_fmt(platt_cv['cv_pooled_log_loss'])}, ECE {_fmt(platt_cv['cv_pooled_ece'])}. "
            f"On the locked test set the Platt direction was {consistency_word}: "
            f"Brier {brier_check} (raw {_fmt(raw_cal['brier_score'])} to "
            f"Platt {_fmt(cal_cal['brier_score'])}), Log Loss {loglosss_check} "
            f"(raw {_fmt(raw_cal['log_loss'])} to Platt {_fmt(cal_cal['log_loss'])}), "
            f"and ECE {ece_check} (raw {_fmt(raw_cal['ece_10_bin'])} to Platt "
            f"{_fmt(cal_cal['ece_10_bin'])}). Phase 3 calibration-only primary "
            f"group CRC at alpha=0.05 had coverage "
            f"{_fmt(phase3_group_meta['phase3_calibration_execution_coverage'])}, "
            f"{phase3_group_meta['phase3_calibration_executed_failures']} executed "
            f"failures, and conditional failure rate "
            f"{_fmt(phase3_group_meta['phase3_calibration_conditional_failure_rate'])}; "
            f"the corresponding test values are coverage "
            f"{_fmt(primary['execution_coverage'])}, "
            f"{int(primary['executed_failures'])} executed failures, and "
            f"conditional failure rate {_fmt(primary['conditional_failure_rate'])}. "
            "Differences between calibration and test are expected from finite "
            "sampling, category composition differences, and the fact that test "
            "labels were never used in calibration or threshold selection; "
            "equally, agreement or disagreement is descriptive rather than a "
            "proof of exchangeability.",
            "",
            "## 12. Limitations and explicit non-claims",
            "",
            "1. No retraining of LightGBM C, no calibrator refitting, and no "
            "feature or hyperparameter changes were performed; the frozen model "
            "and calibrator hashes are unchanged.",
            "2. No alpha, lambda, policy, or fixed diagnostic threshold was tuned "
            "on test labels. All thresholds were applied verbatim from Phase 3.",
            "3. CRC's finite-sample statement concerns expected bounded joint "
            "execution-failure loss under exchangeability assumptions. It is not "
            "a conditional failure-rate guarantee, and the calibration-stage "
            "corrected bound is not the observed test risk nor proven by this "
            "test sample.",
            "4. Row-level exchangeability is not established in the presence of "
            "near-duplicate groups; group-level and row-level estimands are "
            "reported separately and are not interchangeable.",
            "5. Test coverage across categories is unbalanced in size, with "
            "sparse/small cells and a localized `live_simple` composition shift; "
            "category-specific estimates are uncertain and not used for policy "
            "selection.",
            "6. This is a single frozen locked-test evaluation on one dataset; "
            "no claim of universal deployment safety, causal validity, or "
            "distribution-free guarantee proven by the test sample is made.",
            "7. No result was hidden or selectively omitted; all ten categories, "
            "all four alphas for both loss units, the fixed 0.50 confusion "
            "matrix, and the all-execute baseline are reported in the artifacts.",
            "",
            "## 13. Artifacts, reproducibility, and software",
            "",
            "Required Phase 4 artifacts under `results/phase4/`:",
            "",
            "- `test_preflight_verification.json` (read-only pre-flight report "
            "written before test labels were accessed)",
            "- `test_model_metrics.csv`",
            "- `test_calibration_metrics.csv`",
            "- `test_selective_execution_metrics.csv`",
            "- `test_crc_sensitivity.csv`",
            "- `test_category_diagnostics.csv`",
            "- `test_group_diagnostics.csv`",
            "- `test_evaluation_predictions.csv`",
            "- `test_confusion_matrix.csv`",
            "- `test_manifest.json` and `test_hashes.json`",
            "",
            "Additional supporting outputs: `results/phase4/test_reliability_bins.csv`; "
            "figures under `reports/phase4/figures/`; pre-flight report "
            "`reports/phase4/PHASE4_FINAL_TEST_PREFLIGHT.md`; and this report.",
            "",
            f"- Evaluation date: **{bundle['evaluation_date']}**.",
            "- Frozen input and artifact SHA-256 values, including the LightGBM C "
            "model, Platt calibrator, cohort, split, and Phase 3 manifest/artifacts, "
            "are recorded in `test_hashes.json` and `test_manifest.json`.",
            f"- Phase 2/3 preservation snapshot: **{preservation['n_files_checked']}** "
            f"files checked, unchanged = **{preservation['unchanged']}**; no "
            "Phase 2/3 artifact was modified.",
            "- Software versions: "
            + ", ".join(f"{name} {version}" for name, version in versions.items())
            + ".",
            "- Unit/artifact tests: `tests/test_phase4_final_test_evaluation.py`; "
            "the final test-suite result is reported with the evaluation delivery.",
            "",
            "**Final scope statement:** This report is the one-time authorized "
            "locked-test evaluation of the frozen LightGBM C + Platt + CRC "
            "system. Its results are descriptive for this frozen evaluation and "
            "must not be used to retrain, refit, re-tune, or select a different "
            "system.",
            "",
        ]
    )
    return "\n".join(prefix)


def collect_phase4_artifacts() -> List[Path]:
    paths: List[Path] = []
    for directory in (PHASE4_DIR, PHASE4_REPORTS_DIR):
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    paths.append(path)
    unique = {_rel(path): path for path in paths}
    return [unique[key] for key in sorted(unique)]


def write_manifest_and_hashes(
    *,
    snapshot_before: Mapping[str, Mapping[str, Any]],
    snapshot_after: Mapping[str, Mapping[str, Any]],
    preflight: Mapping[str, Any],
    frozen_lambdas: Mapping[str, Any],
    evaluation_date: str,
    software_versions: Mapping[str, str],
    test_label_count: int,
    test_group_count: int,
    test_failure_count: int,
) -> Dict[str, Any]:
    preservation = compare_snapshots(snapshot_before, snapshot_after)
    if not preservation["unchanged"]:
        raise RuntimeError(
            f"Phase 2/3 artifacts changed during Phase 4 evaluation: {preservation}"
        )
    # Final frozen-input and manifest checks before writing hashes/manifest.
    frozen_now = verify_frozen_model_and_calibrator()
    phase3_now = verify_phase3_manifest()
    phase2_now = verify_phase2_against_phase3_snapshot()
    if not phase2_now["unchanged"]:
        raise RuntimeError("Phase 2 artifacts differ from frozen Phase 3 snapshot")

    artifacts_before_hashes = [
        path
        for path in collect_phase4_artifacts()
        if path.name not in {"test_manifest.json", "test_hashes.json"}
    ]
    generated_hashes = {
        _rel(path): sha256_file(path) for path in artifacts_before_hashes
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
        "split_metadata": {
            "path": "results/phase2/split_metadata.json",
            "sha256": EXPECTED_SPLIT_METADATA_SHA256,
        },
        "fold_assignments": {
            "path": "results/phase2/lightgbm/fold_assignments.csv",
            "sha256": EXPECTED_FOLD_ASSIGNMENTS_SHA256,
        },
        "lightgbm_c_model": {
            "path": _rel(LIGHTGBM_C_MODEL),
            "sha256": EXPECTED_LIGHTGBM_C_MODEL_SHA256,
        },
        "selected_platt_calibrator": {
            "path": _rel(SELECTED_CALIBRATOR_MODEL),
            "sha256": EXPECTED_SELECTED_CALIBRATOR_SHA256,
        },
        "calibrator_metadata": {
            "path": _rel(CALIBRATOR_METADATA_JSON),
            "sha256": frozen_now["calibrator_metadata_sha256"],
        },
        "phase3_manifest": {
            "path": _rel(PHASE3_MANIFEST_JSON),
            "sha256": phase3_now["manifest_sha256"],
        },
        "raw_locked_test_predictions": {
            "path": _rel(RAW_LOCKED_TEST_PREDICTIONS_CSV),
            "sha256": EXPECTED_RAW_TEST_PREDICTIONS_SHA256,
        },
        "calibrated_locked_test_predictions": {
            "path": _rel(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV),
            "sha256": EXPECTED_CALIBRATED_TEST_PREDICTIONS_SHA256,
        },
        "phase3_crc_threshold_results": {
            "path": _rel(CRC_THRESHOLD_RESULTS_CSV),
            "sha256": frozen_lambdas["source_sha256"],
        },
    }
    frozen_payload = {
        "alpha_values": list(ALPHA_VALUES),
        "primary_alpha": PRIMARY_ALPHA,
        "exact_lambdas": {
            unit: {str(alpha): lam for alpha, lam in values.items()}
            for unit, values in frozen_lambdas["lambdas"].items()
        },
        "source_csv": frozen_lambdas["source_csv"],
        "source_sha256": frozen_lambdas["source_sha256"],
        "policy_rule": "execute iff calibrated p_fail <= frozen lambda",
    }
    hashes_payload = {
        "schema_version": "phase4_test_hashes_v1",
        "evaluation_date": evaluation_date,
        "run": "phase4_final_locked_test_evaluation_v1",
        "inputs": inputs,
        "frozen_lambdas": frozen_payload,
        "generated_artifacts": generated_hashes,
        "phase2_phase3_preservation": {
            **preservation,
            "snapshot_before_count": len(snapshot_before),
            "snapshot_after_count": len(snapshot_after),
        },
        "preflight_verification": {
            "path": _rel(PREFLIGHT_JSON),
            "sha256": sha256_file(PREFLIGHT_JSON),
            "all_checks_passed": bool(preflight["all_checks_passed"]),
            "test_labels_loaded_during_preflight": False,
        },
        "test_labels_loaded": True,
        "test_labels_authorized": True,
        "test_label_access_after_preflight_only": True,
        "no_model_retraining": True,
        "no_calibrator_refitting": True,
        "no_threshold_tuning": True,
        "no_policy_selection_on_test": True,
        "no_phase2_phase3_modification": True,
        "no_conditional_rate_guarantee_claimed": True,
        "calibration_stage_bound_not_test_proof": True,
        "phase2_phase3_artifacts_unchanged": True,
        "frozen_inputs_unchanged": True,
    }
    write_json(TEST_HASHES_JSON, hashes_payload)

    artifact_paths = [
        path
        for path in collect_phase4_artifacts()
        if path.name != "test_manifest.json"
    ]
    artifacts = [
        {
            "path": _rel(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in artifact_paths
    ]
    manifest = {
        "run": "phase4_final_locked_test_evaluation_v1",
        "schema_version": "phase4_test_manifest_v1",
        "evaluation_date": evaluation_date,
        "selected_model": {
            "algorithm": "LightGBM",
            "config": "C",
            "model_path": _rel(LIGHTGBM_C_MODEL),
            "model_sha256": EXPECTED_LIGHTGBM_C_MODEL_SHA256,
            "retrained": False,
        },
        "selected_calibrator": {
            "method": "platt",
            "method_display": "Platt Scaling",
            "model_path": _rel(SELECTED_CALIBRATOR_MODEL),
            "model_sha256": EXPECTED_SELECTED_CALIBRATOR_SHA256,
            "metadata_path": _rel(CALIBRATOR_METADATA_JSON),
            "metadata_sha256": frozen_now["calibrator_metadata_sha256"],
            "refitted": False,
        },
        "primary_policy": {
            "loss_unit": GROUP_LOSS_UNIT,
            "alpha": PRIMARY_ALPHA,
            "lambda_selected": frozen_lambdas["lambdas"][GROUP_LOSS_UNIT][
                PRIMARY_ALPHA
            ],
            "rule": "execute iff calibrated p_fail <= frozen lambda",
        },
        "frozen_lambdas": frozen_payload,
        "test_set": {
            "n_observations": test_label_count,
            "n_groups": test_group_count,
            "n_failures": test_failure_count,
            "labels_loaded_after_preflight_gate": True,
        },
        "inputs": inputs,
        "preflight_verification": {
            "path": _rel(PREFLIGHT_JSON),
            "sha256": sha256_file(PREFLIGHT_JSON),
            "report_path": _rel(PREFLIGHT_MD),
            "all_checks_passed": bool(preflight["all_checks_passed"]),
            "test_labels_loaded_during_preflight": False,
        },
        "phase3_manifest_verification": phase3_now,
        "phase2_preservation": phase2_now,
        "phase2_phase3_preservation": preservation,
        "final_report": _rel(FINAL_REPORT_MD),
        "figures": [
            _rel(RAW_RELIABILITY_PNG),
            _rel(CALIBRATED_RELIABILITY_PNG),
            _rel(PR_CURVE_PNG),
            _rel(ROC_CURVE_PNG),
            _rel(PROB_DISTRIBUTION_PNG),
        ],
        "artifacts": artifacts,
        "artifact_count_including_hashes": len(artifacts),
        "hashes_file": _rel(TEST_HASHES_JSON),
        "software_versions": dict(software_versions),
        "guarantees_and_prohibitions": {
            "no_model_retraining": True,
            "no_calibrator_refitting": True,
            "no_feature_or_hyperparameter_changes": True,
            "no_threshold_tuning": True,
            "no_test_based_policy_selection": True,
            "frozen_alpha_and_lambda_values_applied_verbatim": True,
            "no_phase2_phase3_artifacts_modified": True,
            "no_conditional_failure_rate_guarantee_claimed": True,
            "calibration_stage_corrected_bound_not_observed_test_risk": True,
            "calibration_stage_bound_not_proven_by_test_sample": True,
            "no_finite_sample_guarantee_claimed_as_empirically_proven": True,
        },
        "test_evaluation_completed": True,
        "test_labels_loaded": True,
    }
    write_json(TEST_MANIFEST_JSON, manifest)
    return manifest


def run_final_test_evaluation() -> Dict[str, Any]:
    """Execute the complete one-time Phase 4 final locked-test evaluation."""
    ensure_phase4_directories()
    snapshot_before = snapshot_phase2_and_phase3_artifacts()
    # 1) Read-only pre-flight report written before test labels are accessed.
    preflight = run_preflight_verification(snapshot_before)
    # 2) Gate and authorized label access after pre-flight passes.
    require_preflight_gate()
    frozen_lambdas = load_frozen_lambdas()
    loaded = load_frozen_test_predictions_without_labels()
    labels = load_locked_test_labels(loaded["test_ids"], require_preflight=True)
    frame = join_predictions_with_labels(
        loaded["frame"], labels, loaded["test_ids"]
    )

    # 3) Frozen evaluation tables.
    model_df, calibration_df, confusion_df = build_model_and_calibration_tables(
        frame
    )
    selective_df, sensitivity_df = build_policy_tables(frame, frozen_lambdas)
    category_df = build_test_category_diagnostics(frame, frozen_lambdas)
    group_df = build_test_group_diagnostics(frame, frozen_lambdas)
    reliability_df = build_test_reliability_bins(frame)
    predictions_df = build_evaluation_predictions(frame, frozen_lambdas)

    write_csv(MODEL_METRICS_CSV, model_df)
    write_csv(CALIBRATION_METRICS_CSV, calibration_df)
    write_csv(CONFUSION_MATRIX_CSV, confusion_df)
    write_csv(SELECTIVE_METRICS_CSV, selective_df)
    write_csv(CRC_SENSITIVITY_CSV, sensitivity_df)
    write_csv(CATEGORY_DIAGNOSTICS_CSV, category_df)
    write_csv(GROUP_DIAGNOSTICS_CSV, group_df)
    write_csv(EVALUATION_PREDICTIONS_CSV, predictions_df)
    write_csv(RELIABILITY_BINS_CSV, reliability_df)

    # 4) Figures (test labels are used only for authorized evaluation/plots).
    y = validate_binary_labels(
        frame[TARGET_COLUMN].to_numpy(), context="plot test labels"
    )
    raw = validate_probability_vector(
        frame["raw_probability"].to_numpy(dtype=float), context="plot raw"
    )
    calibrated = validate_probability_vector(
        frame["calibrated_probability"].to_numpy(dtype=float),
        context="plot calibrated",
    )
    raw_bins = reliability_df.loc[
        reliability_df["probability_source"].eq("raw")
    ].copy()
    cal_bins = reliability_df.loc[
        reliability_df["probability_source"].eq("calibrated_platt")
    ].copy()
    raw_metrics = compute_classification_metrics(y, raw)
    cal_metrics = compute_classification_metrics(y, calibrated)
    plot_test_reliability_diagram(
        y,
        raw,
        raw_bins,
        RAW_RELIABILITY_PNG,
        title=(
            "Locked-test raw reliability (LightGBM C; "
            f"Brier={raw_metrics['brier_score']:.4f}, "
            f"ECE={raw_metrics['ece_10_bin']:.4f})"
        ),
    )
    plot_test_reliability_diagram(
        y,
        calibrated,
        cal_bins,
        CALIBRATED_RELIABILITY_PNG,
        title=(
            "Locked-test Platt reliability (LightGBM C; "
            f"Brier={cal_metrics['brier_score']:.4f}, "
            f"ECE={cal_metrics['ece_10_bin']:.4f})"
        ),
    )
    plot_test_precision_recall(y, raw, calibrated, PR_CURVE_PNG)
    plot_test_roc(y, raw, calibrated, ROC_CURVE_PNG)
    plot_test_probability_distribution(
        y, raw, calibrated, PROB_DISTRIBUTION_PNG
    )

    # 5) Preservation and frozen checks after all evaluation/plot writing.
    snapshot_after = snapshot_phase2_and_phase3_artifacts()
    preservation = compare_snapshots(snapshot_before, snapshot_after)
    if not preservation["unchanged"]:
        raise RuntimeError(
            f"Phase 2/3 artifacts changed during Phase 4: {preservation}"
        )
    verify_frozen_model_and_calibrator()
    verify_phase3_manifest()
    verify_phase2_against_phase3_snapshot()

    versions = get_software_versions()
    evaluation_date = str(preflight["evaluation_date"])
    phase3_comparison = pd.read_csv(
        PHASE3_CALIBRATION_COMPARISON_CSV, float_precision="round_trip"
    )
    bundle = {
        "frame": frame,
        "model_metrics": model_df,
        "calibration_metrics": calibration_df,
        "confusion_matrix": confusion_df,
        "selective_metrics": selective_df,
        "crc_sensitivity": sensitivity_df,
        "category_diagnostics": category_df,
        "group_diagnostics": group_df,
        "frozen_lambdas": frozen_lambdas,
        "preflight": preflight,
        "phase2_phase3_preservation": preservation,
        "software_versions": versions,
        "evaluation_date": evaluation_date,
        "phase3_calibration_comparison": phase3_comparison,
    }
    report_text = render_final_report(bundle)
    FINAL_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT_MD.write_text(report_text, encoding="utf-8")

    # 6) Hashes and manifest include every Phase 4 output including this report.
    manifest = write_manifest_and_hashes(
        snapshot_before=snapshot_before,
        snapshot_after=snapshot_after,
        preflight=preflight,
        frozen_lambdas=frozen_lambdas,
        evaluation_date=evaluation_date,
        software_versions=versions,
        test_label_count=int(len(frame)),
        test_group_count=int(len(group_df)),
        test_failure_count=int((frame[TARGET_COLUMN].astype(int) == 1).sum()),
    )
    primary = selective_df.loc[selective_df["is_primary_policy"]].iloc[0]
    return {
        "evaluation_date": evaluation_date,
        "preflight_all_checks_passed": bool(preflight["all_checks_passed"]),
        "test_rows": int(len(frame)),
        "test_groups": int(len(group_df)),
        "test_failures": int((frame[TARGET_COLUMN].astype(int) == 1).sum()),
        "primary_policy_group_alpha_0.05_lambda": float(
            get_frozen_lambda(frozen_lambdas, GROUP_LOSS_UNIT, PRIMARY_ALPHA)
        ),
        "primary_executed_calls": int(primary["executed_calls"]),
        "primary_execution_coverage": float(primary["execution_coverage"]),
        "primary_executed_failures": int(primary["executed_failures"]),
        "primary_empirical_joint_risk": float(primary["empirical_joint_risk"]),
        "primary_conditional_failure_rate": float(
            primary["conditional_failure_rate"]
        ),
        "primary_group_level_mean_bounded_loss": float(
            primary["group_level_mean_bounded_loss"]
        ),
        "phase2_phase3_preservation": preservation,
        "manifest_artifact_count_including_hashes": int(
            manifest["artifact_count_including_hashes"]
        ),
        "manifest_path": _rel(TEST_MANIFEST_JSON),
        "hashes_path": _rel(TEST_HASHES_JSON),
        "final_report_path": _rel(FINAL_REPORT_MD),
    }


def main() -> int:
    summary = run_final_test_evaluation()
    print("Phase 4 final locked-test evaluation complete.")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
