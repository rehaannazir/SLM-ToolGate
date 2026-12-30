"""Read-only access to frozen cohort, split, raw benchmark, and test records.

Public record helpers deliberately redact ground-truth labels. Ground truth is
returned only by ``reveal_ground_truth``; ToolGuard calls that helper only after
fresh inference and an explicit reveal action.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..config.settings import load_project_config
from ..utils.paths import resolve_path

# Raw fields that may reveal the ground-truth outcome and must stay hidden
# until after fresh inference and an explicit reveal action.
SENSITIVE_RAW_FIELDS = {
    "label_correct",
    "label_name_ok",
    "label_args_ok",
    "label_reason",
    "label_status",
    "loss",
    "loss_name_only",
    "label_method",
    "ground_truth_json",
    "ast_error_type",
    "ast_errors_json",
    "y_loss",
}

PUBLIC_RAW_FIELDS = [
    "id",
    "benchmark_category",
    "category_short",
    "task_type",
    "evaluation_type",
    "source_file",
    "answer_source_file",
    "source_line",
    "model_id",
    "model_revision",
    "run_info",
    "infer_seconds",
    "retry_count",
    "status",
    "error",
    "question_json",
    "tools_json",
    "parsed_calls_json",
    "raw_response",
    "syntax_valid",
    "tool_call_attempted",
    "malformed_tool_blocks",
    "parse_complete",
    "hit_max_tokens",
    "prompt_token_len",
    "gen_token_len",
    "num_available_tools",
    "num_pred_calls",
    "mean_log_prob",
    "min_token_prob",
    "mean_entropy",
    "max_entropy",
    "mean_margin",
    "name_mean_log_prob",
    "args_mean_log_prob",
    "name_in_schema_frac",
    "required_coverage",
    "unknown_param_frac",
    "arg_grounding_frac",
    "schema_complexity",
    "argument_count_ratio",
    "query_tool_cosine",
]


def _project_path(key: str) -> Path:
    return resolve_path(load_project_config()["paths"][key])


@lru_cache(maxsize=None)
def load_cohort() -> pd.DataFrame:
    """Load the frozen official-AST cohort."""
    return pd.read_csv(_project_path("cohort"), float_precision="round_trip")


@lru_cache(maxsize=None)
def load_split() -> pd.DataFrame:
    """Load the frozen grouped split."""
    return pd.read_csv(_project_path("split"))


@lru_cache(maxsize=None)
def load_raw_master() -> pd.DataFrame:
    """Load the supplied raw BFCL/Qwen master table (local only)."""
    return pd.read_csv(_project_path("raw_master"))


@lru_cache(maxsize=None)
def load_test_predictions() -> pd.DataFrame:
    """Load frozen Phase 4 locked-test predictions and labels."""
    return pd.read_csv(_project_path("phase4_predictions"), float_precision="round_trip")


@lru_cache(maxsize=None)
def load_schema_drift_mapping() -> pd.DataFrame:
    """Load Phase 5A parameter-rename mapping if present."""
    path = (
        _project_path("phase5_comparison").parents[0]
        / "schema_drift"
        / "schema_drift_parameter_map.csv"
    )
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def locked_test_ids() -> List[str]:
    """Return the 608 locked-test record identifiers in frozen file order."""
    return load_test_predictions()["id"].astype(str).tolist()


def is_locked_test_id(record_id: str) -> bool:
    return record_id in set(locked_test_ids())


def _python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return None if np.isnan(numeric) else numeric
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def _parse_json_field(value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return None
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            return text
    return value


def _cohort_row(record_id: str) -> pd.Series:
    cohort = load_cohort()
    matches = cohort.loc[cohort["id"].astype(str).eq(str(record_id))]
    if matches.empty:
        raise KeyError(f"Record {record_id!r} is not in the frozen cohort")
    return matches.iloc[0]


def _raw_row(record_id: str) -> pd.Series | None:
    raw = load_raw_master()
    matches = raw.loc[raw["id"].astype(str).eq(str(record_id))]
    if matches.empty:
        return None
    return matches.iloc[0]


def get_feature_vector(record_id: str) -> Dict[str, Any]:
    """Return the exact 18 Configuration C input values for a record."""
    from gate.gate_config import FEATURE_NAMES

    row = _cohort_row(record_id)
    return {name: _python_scalar(row[name]) for name in FEATURE_NAMES}


def get_public_record(record_id: str) -> Dict[str, Any]:
    """Return locked-test record details safe to display before inference.

    Ground-truth labels and raw evaluation values are intentionally excluded.
    Sensitive fields appear only as protected inventory markers, never values.
    """
    if not is_locked_test_id(record_id):
        raise ValueError(f"Record {record_id!r} is not in the locked test split")
    cohort_row = _cohort_row(record_id)
    raw_row = _raw_row(record_id)

    record: Dict[str, Any] = {
        "id": str(record_id),
        "category_short": str(cohort_row["category_short"]),
        "group_id": str(cohort_row["group_id_near_0.9"]),
        "feature_vector": get_feature_vector(record_id),
        "available_raw_fields": [],
        "field_inventory": [],
        "question": None,
        "tools": None,
        "parsed_calls": None,
        "raw_response": None,
        "model_id": None,
        "model_revision": None,
        "benchmark_category": None,
        "task_type": None,
        "evaluation_type": None,
    }
    if raw_row is not None:
        record.update(
            {
                "benchmark_category": _python_scalar(raw_row.get("benchmark_category")),
                "task_type": _python_scalar(raw_row.get("task_type")),
                "evaluation_type": _python_scalar(raw_row.get("evaluation_type")),
                "model_id": _python_scalar(raw_row.get("model_id")),
                "model_revision": _python_scalar(raw_row.get("model_revision")),
                "question": _parse_json_field(raw_row.get("question_json")),
                "tools": _parse_json_field(raw_row.get("tools_json")),
                "parsed_calls": _parse_json_field(raw_row.get("parsed_calls_json")),
                "raw_response": _python_scalar(raw_row.get("raw_response")),
            }
        )
        for field in PUBLIC_RAW_FIELDS:
            if field in raw_row.index:
                value = raw_row[field]
                present = bool(pd.notna(value) and str(value).strip() != "")
                record["available_raw_fields"].append(field)
                record["field_inventory"].append(
                    {"field": field, "non_null": present, "type": type(value).__name__}
                )
        for field in sorted(SENSITIVE_RAW_FIELDS & set(raw_row.index)):
            record["field_inventory"].append(
                {
                    "field": field,
                    "non_null": bool(pd.notna(raw_row[field])),
                    "type": "protected_label",
                }
            )
    return record


def reveal_ground_truth(record_id: str) -> Dict[str, Any]:
    """Return the locked-test ground truth for display after explicit reveal."""
    if not is_locked_test_id(record_id):
        raise ValueError(f"Record {record_id!r} is not in the locked test split")
    cohort_row = _cohort_row(record_id)
    raw_row = _raw_row(record_id)
    y_loss = int(cohort_row["y_loss"])
    result: Dict[str, Any] = {
        "id": str(record_id),
        "y_loss": y_loss,
        "ground_truth_label": "FAILURE (y_loss = 1)" if y_loss == 1 else "SUCCESS (y_loss = 0)",
        "history_label": "Historical call failed" if y_loss == 1 else "Historical call succeeded",
        "ast_error_type": None,
        "ground_truth": None,
        "raw_response": None,
    }
    if raw_row is not None:
        ast_error = _python_scalar(raw_row.get("ast_error_type"))
        result["ast_error_type"] = ast_error if ast_error not in ("", "None") else None
        result["ground_truth"] = _parse_json_field(raw_row.get("ground_truth_json"))
        result["raw_response"] = _python_scalar(raw_row.get("raw_response"))
    return result
