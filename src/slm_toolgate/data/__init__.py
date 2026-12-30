"""Backwards-compatible data access exports.

The canonical modules are :mod:`slm_toolgate.data.data_repository` (frozen
file access and label redaction) and :mod:`slm_toolgate.services.dataset_service`
(application-level summaries and presets). This package re-exports both so
existing tests, scripts, and notebooks importing ``slm_toolgate.data`` keep
working without duplicating logic.
"""
from .data_repository import (
    PUBLIC_RAW_FIELDS,
    SENSITIVE_RAW_FIELDS,
    get_feature_vector,
    get_public_record,
    is_locked_test_id,
    load_cohort,
    load_raw_master,
    load_schema_drift_mapping,
    load_split,
    load_test_predictions,
    locked_test_ids,
    reveal_ground_truth,
)
from ..services.dataset_service import (
    category_summary,
    dataset_overview,
    feature_missingness_table,
    get_presets,
    locked_test_categories,
    split_summary_table,
)

__all__ = [
    "PUBLIC_RAW_FIELDS",
    "SENSITIVE_RAW_FIELDS",
    "category_summary",
    "dataset_overview",
    "feature_missingness_table",
    "get_feature_vector",
    "get_presets",
    "get_public_record",
    "is_locked_test_id",
    "load_cohort",
    "load_raw_master",
    "load_schema_drift_mapping",
    "load_split",
    "load_test_predictions",
    "locked_test_categories",
    "locked_test_ids",
    "reveal_ground_truth",
    "split_summary_table",
]
