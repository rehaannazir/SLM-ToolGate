"""Read-only loaders for frozen evaluation metrics, tables, and figures."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ..config.settings import load_project_config
from ..utils.paths import ROOT, resolve_path


def _path(key: str) -> Path:
    return resolve_path(load_project_config()["paths"][key])


@lru_cache(maxsize=None)
def _read_csv(path_text: str) -> pd.DataFrame:
    return pd.read_csv(path_text, float_precision="round_trip")


@lru_cache(maxsize=None)
def _read_json(path_text: str) -> Dict[str, Any]:
    return json.loads(Path(path_text).read_text(encoding="utf-8"))


def locked_test_selective_metrics() -> pd.DataFrame:
    return _read_csv(str(_path("phase4_selective_metrics"))).copy()


def primary_policy_metrics() -> Dict[str, Any]:
    df = locked_test_selective_metrics()
    rows = df.loc[df["policy_id"].eq("group_crc_alpha_0.05")]
    if len(rows) != 1:
        raise ValueError("Expected exactly one primary policy row")
    return rows.iloc[0].to_dict()


def all_execute_metrics() -> Dict[str, Any]:
    df = locked_test_selective_metrics()
    rows = df.loc[df["policy_id"].eq("all_execute_baseline")]
    if len(rows) != 1:
        raise ValueError("Expected exactly one all-execute baseline row")
    return rows.iloc[0].to_dict()


def test_model_metrics() -> pd.DataFrame:
    return _read_csv(str(_path("phase4_model_metrics"))).copy()


def test_calibration_metrics() -> pd.DataFrame:
    return _read_csv(str(_path("phase4_calibration_metrics"))).copy()


def category_diagnostics() -> pd.DataFrame:
    return _read_csv(str(_path("phase4_category_diagnostics"))).copy()


def test_confusion_matrix() -> pd.DataFrame:
    return _read_csv(str(_path("phase4_confusion_matrix"))).copy()


def model_comparison() -> pd.DataFrame:
    return _read_csv(str(_path("model_comparison"))).copy()


def calibration_comparison() -> pd.DataFrame:
    return _read_csv(str(_path("calibration_comparison"))).copy()


def crc_comparison() -> pd.DataFrame:
    return _read_csv(str(_path("crc_comparison"))).copy()


def category_comparison() -> pd.DataFrame:
    return _read_csv(str(_path("category_comparison"))).copy()


def phase5_comparison() -> pd.DataFrame:
    return _read_csv(str(_path("phase5_comparison"))).copy()


def schema_drift_metrics() -> pd.DataFrame:
    return _read_csv(str(_path("phase5_schema_metrics"))).copy()


def window_recalibration_summary() -> pd.DataFrame:
    return _read_csv(str(_path("phase5_window_summary"))).copy()


def window_threshold_stability() -> pd.DataFrame:
    return _read_csv(str(_path("phase5_window_stability"))).copy()


def cross_model_feasibility() -> Dict[str, Any]:
    return dict(_read_json(str(_path("phase5_cross_model"))))


def offline_replay_summary() -> Dict[str, Any]:
    return dict(_read_json(str(_path("offline_replay_summary"))))


def split_metadata() -> Dict[str, Any]:
    path = ROOT / "results" / "phase2" / "split_metadata.json"
    return dict(_read_json(str(path))) if path.exists() else {}


def split_distribution_audit() -> Dict[str, Any]:
    path = ROOT / "results" / "phase2" / "split_distribution_audit.json"
    return dict(_read_json(str(path))) if path.exists() else {}


def figure_catalog() -> Dict[str, Dict[str, Any]]:
    """Return available existing project figures with paths and captions."""
    figures = {
        "model_comparison": {
            "path": ROOT / "reports" / "figures" / "model_comparison.png",
            "title": "Grouped-CV model comparison",
            "scope": "Training grouped 5-fold CV",
        },
        "calibration_comparison": {
            "path": ROOT / "reports" / "figures" / "calibration_comparison.png",
            "title": "Calibration method comparison",
            "scope": "Training grouped CV and locked-test descriptive view",
        },
        "risk_coverage_curves": {
            "path": ROOT / "reports" / "figures" / "risk_coverage_curves.png",
            "title": "Risk-coverage trade-off",
            "scope": "Violation/group-risk vs execution coverage",
        },
        "category_failure_rates": {
            "path": ROOT / "reports" / "figures" / "category_failure_rates.png",
            "title": "Failure rates by category",
            "scope": "Frozen official-AST cohort",
        },
        "category_execution_coverage": {
            "path": ROOT / "reports" / "figures" / "category_execution_coverage.png",
            "title": "Execution coverage by category",
            "scope": "Locked-test primary CRC policy (descriptive)",
        },
        "calibrated_reliability": {
            "path": ROOT / "reports" / "phase4" / "figures" / "calibrated_reliability_diagram.png",
            "title": "Calibrated reliability diagram",
            "scope": "Locked-test descriptive evaluation",
        },
        "raw_reliability": {
            "path": ROOT / "reports" / "phase4" / "figures" / "raw_reliability_diagram.png",
            "title": "Raw reliability diagram",
            "scope": "Locked-test descriptive evaluation",
        },
        "precision_recall": {
            "path": ROOT / "reports" / "phase4" / "figures" / "precision_recall_curve.png",
            "title": "Precision-recall curve",
            "scope": "Locked-test descriptive evaluation",
        },
        "roc_curve": {
            "path": ROOT / "reports" / "phase4" / "figures" / "roc_curve.png",
            "title": "ROC curve",
            "scope": "Locked-test descriptive evaluation",
        },
        "probability_distributions": {
            "path": ROOT / "reports" / "phase4" / "figures" / "probability_distribution_comparison.png",
            "title": "Raw vs calibrated probability distributions",
            "scope": "Locked-test descriptive evaluation",
        },
        "schema_drift": {
            "path": ROOT / "reports" / "phase5" / "figures" / "schema_drift_comparison.png",
            "title": "Phase 5A synthetic schema-drift comparison",
            "scope": "Phase 5 exploratory feature-level diagnostic",
        },
        "window_recalibration": {
            "path": ROOT / "reports" / "phase5" / "figures" / "window_recalibration_comparison.png",
            "title": "Phase 5B window recalibration",
            "scope": "Phase 5 exploratory repeated windows",
        },
        "coverage_risk_comparison": {
            "path": ROOT / "reports" / "phase5" / "figures" / "coverage_risk_comparison.png",
            "title": "Phase 5 coverage-risk comparison",
            "scope": "Phase 5 exploratory summary",
        },
        "calibration_drift_comparison": {
            "path": ROOT / "reports" / "phase5" / "figures" / "calibration_drift_comparison.png",
            "title": "Phase 5 calibration drift comparison",
            "scope": "Phase 5 exploratory summary",
        },
        "feature_correlation": {
            "path": ROOT / "reports" / "figures" / "feature_target_correlation_ast.png",
            "title": "Feature-target correlation (EDA)",
            "scope": "Frozen cohort EDA",
        },
        "feature_missingness": {
            "path": ROOT / "reports" / "figures" / "feature_missingness_ast.png",
            "title": "Feature missingness (EDA)",
            "scope": "Frozen cohort EDA",
        },
        "duplicate_group_sizes": {
            "path": ROOT / "reports" / "figures" / "duplicate_group_sizes_ast_candidate.png",
            "title": "Near-duplicate group sizes (EDA)",
            "scope": "Frozen cohort EDA",
        },
        "leakage_gate_rules": {
            "path": ROOT / "reports" / "figures" / "leakage_ast_gate_rules.png",
            "title": "Leakage and gate rules (EDA/audit)",
            "scope": "Frozen cohort audit",
        },
    }
    for item in figures.values():
        item["available"] = Path(item["path"]).exists()
    return figures


def available_figures() -> List[Dict[str, Any]]:
    return [item for item in figure_catalog().values() if item["available"]]


def key_findings() -> Dict[str, Any]:
    """Collect headline frozen metrics for overview cards (no recalculation)."""
    primary = primary_policy_metrics()
    baseline = all_execute_metrics()
    model_metrics = test_model_metrics().set_index("probability_source")
    calibration_cv = calibration_comparison().set_index("method")
    schema = schema_drift_metrics()
    drift = schema.loc[
        schema["scenario"].eq("frozen_gate_schema_drift")
    ].iloc[0]
    replay = offline_replay_summary()
    return {
        "coverage": float(primary["execution_coverage"]),
        "executed": int(primary["executed_calls"]),
        "abstained": int(primary["abstained_calls"]),
        "executed_failures": int(primary["executed_failures"]),
        "joint_risk": float(primary["empirical_joint_risk"]),
        "group_loss": float(primary["group_level_mean_bounded_loss"]),
        "conditional_failure_rate": float(primary["conditional_failure_rate"]),
        "all_execute_risk": float(baseline["empirical_joint_risk"]),
        "all_execute_failures": int(baseline["executed_failures"]),
        "n_test": int(primary["n_test_observations"]),
        "calibrated_brier": float(
            model_metrics.loc["calibrated_platt", "brier_score"]
        ),
        "calibrated_ece": float(
            model_metrics.loc["calibrated_platt", "ece_10_bin"]
        ),
        "calibrated_ap": float(
            model_metrics.loc["calibrated_platt", "average_precision"]
        ),
        "calibrated_roc_auc": float(
            model_metrics.loc["calibrated_platt", "roc_auc"]
        ),
        "cv_platt_brier": float(
            calibration_cv.loc["platt", "cv_pooled_brier_score"]
        ),
        "cv_platt_ece": float(calibration_cv.loc["platt", "cv_pooled_ece"]),
        "cv_lightgbm_ap": float(
            model_comparison()
            .loc[lambda df: df["config"].eq("C") & df["algorithm_key"].eq("lightgbm")]
            .iloc[0]["mean_average_precision"]
        ),
        "drift_coverage": float(drift["execution_coverage"]),
        "drift_joint_risk": float(drift["empirical_joint_risk"]),
        "replay_records": int(replay["metrics"]["n_test_observations"]),
        "replay_decision_mismatches": int(replay["decision_mismatch_count"]),
    }
