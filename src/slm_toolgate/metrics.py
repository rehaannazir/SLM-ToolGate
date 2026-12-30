"""Backwards-compatible evaluation evidence shim.

Canonical implementation: :mod:`slm_toolgate.services.evaluation_service`.
Re-exports only so legacy imports, scripts, and notebooks keep working.
"""
from .services.evaluation_service import (
    all_execute_metrics,
    available_figures,
    calibration_comparison,
    category_comparison,
    category_diagnostics,
    crc_comparison,
    cross_model_feasibility,
    figure_catalog,
    key_findings,
    locked_test_selective_metrics,
    model_comparison,
    offline_replay_summary,
    phase5_comparison,
    primary_policy_metrics,
    schema_drift_metrics,
    split_distribution_audit,
    split_metadata,
    test_calibration_metrics,
    test_confusion_matrix,
    test_model_metrics,
    window_recalibration_summary,
    window_threshold_stability,
)

__all__ = [
    "all_execute_metrics",
    "available_figures",
    "calibration_comparison",
    "category_comparison",
    "category_diagnostics",
    "crc_comparison",
    "cross_model_feasibility",
    "figure_catalog",
    "key_findings",
    "locked_test_selective_metrics",
    "model_comparison",
    "offline_replay_summary",
    "phase5_comparison",
    "primary_policy_metrics",
    "schema_drift_metrics",
    "split_distribution_audit",
    "split_metadata",
    "test_calibration_metrics",
    "test_confusion_matrix",
    "test_model_metrics",
    "window_recalibration_summary",
    "window_threshold_stability",
]
