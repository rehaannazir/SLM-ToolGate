"""Shared constants and small utilities for the BFCL V5.2 dataset audit.

All paths are anchored to the project root so scripts can run from any working
directory. Original files under ``data/raw`` are treated as read-only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "BFCL_ML_Project_V5_2"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = REPORTS_DIR / "figures"

MASTER_CSV = RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
MASTER_JSON = RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.json"
MASTER_JSONL = RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.jsonl"
MASTER_PARQUET = RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.parquet"
MASTER_XLSX = RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.xlsx"
PATCH_DIR = RAW_DIR / "excel_patches_500_rows"
OUTPUTS_ZIP = RAW_DIR / "BFCL_Qwen25_V5_2_COMPLETE_outputs.zip"
PREPARED_CSV = RAW_DIR / "prepared_source_3975.csv"
PREPARED_JSONL = RAW_DIR / "prepared_source_3975.jsonl"
COSINE_CSV = RAW_DIR / "query_tool_cosine_v5_2.csv"
QUALITY_REPORT_JSON = RAW_DIR / "quality_report_v5_2.json"
RUN_MANIFEST_JSON = RAW_DIR / "run_manifest.json"
CHECKER_ROOT = RAW_DIR / "bfcl_v3_official_checker"

AST_ONLY_CSV = RAW_DIR / "BFCL_V5_2_AST_only_candidate_calls.csv"
PRIMARY_CSV = RAW_DIR / "BFCL_V5_2_primary_candidate_calls.csv"
RELEVANCE_RULE_CSV = RAW_DIR / "BFCL_V5_2_relevance_rule_rows.csv"
PENDING_EXEC_SQL_CSV = RAW_DIR / "BFCL_V5_2_pending_execution_sql_evaluation.csv"
INFERENCE_ERRORS_CSV = RAW_DIR / "BFCL_V5_2_inference_errors_or_not_run.csv"

ID_COL = "id"

# All 23 supplied numeric feature candidates (verified against actual columns).
FEATURE_COLUMNS: List[str] = [
    "prompt_token_len",
    "gen_token_len",
    "num_available_tools",
    "num_pred_calls",
    "syntax_valid",
    "tool_call_attempted",
    "malformed_tool_blocks",
    "parse_complete",
    "hit_max_tokens",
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

# Parser-integrity indicators removed in the reduced-feature experiment.
PARSER_INTEGRITY_FEATURES: List[str] = [
    "syntax_valid",
    "tool_call_attempted",
    "malformed_tool_blocks",
    "parse_complete",
    "hit_max_tokens",
]
REDUCED_FEATURE_COLUMNS: List[str] = [
    c for c in FEATURE_COLUMNS if c not in PARSER_INTEGRITY_FEATURES
]

LABEL_COLUMNS: List[str] = [
    "label_name_ok",
    "label_args_ok",
    "label_correct",
    "loss",
    "loss_name_only",
    "label_method",
    "label_status",
    "label_reason",
    "ast_error_type",
    "ast_errors_json",
]

# Columns that must never enter a feature matrix.
FORBIDDEN_FEATURE_COLUMNS: List[str] = [
    "id",
    "sample_key",
    "source_file",
    "answer_source_file",
    "source_line",
    "benchmark_category",
    "category_short",
    "task_type",
    "evaluation_type",
    "question_json",
    "tools_json",
    "ground_truth_json",
    "status",
    "error",
    "model_id",
    "model_revision",
    "run_info",
    "infer_seconds",
    "retry_count",
    "raw_response",
    "parsed_calls_json",
    *LABEL_COLUMNS,
]

LABEL_STATUS_TO_METHOD = {
    "official_ast_label": "official_bfcl_v3_ast_checker",
    "bfcl_relevance_rule_label": "bfcl_v3_compatible_relevance_presence_rule",
    "needs_execution_evaluator": "pending_bfcl_execution_evaluator",
    "needs_sql_evaluator": "pending_sql_equivalence_evaluator",
    "ast_output_integrity_failure": "official_bfcl_v3_ast_plus_output_integrity_guard",
    "relevance_output_incomplete": "bfcl_v3_compatible_relevance_presence_rule",
}

LABEL_STATUS_TO_EVAL = {
    "official_ast_label": "AST",
    "ast_output_integrity_failure": "AST",
    "bfcl_relevance_rule_label": "RELEVANCE",
    "relevance_output_incomplete": "RELEVANCE",
    "needs_execution_evaluator": "EXECUTION",
    "needs_sql_evaluator": "SQL",
}

PENDING_LABEL_FIELDS = [
    "label_name_ok",
    "label_args_ok",
    "label_correct",
    "loss",
    "loss_name_only",
]

MISSING_TOKENS = {"", "null", "none", "nan", "na", "<na>"}


def ensure_dirs() -> None:
    for d in [INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, RESULTS_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if math.isnan(float(obj)):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_CSV, low_memory=False)
    df[ID_COL] = df[ID_COL].astype(str)
    return df


def is_missing_scalar(value: Any) -> bool:
    """Treat None/NaN/empty string/'null' as missing markers from exports."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    if isinstance(value, str):
        return value.strip().lower() in MISSING_TOKENS
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        return False
    return False


def canonical_value(value: Any) -> Any:
    """Canonicalise a scalar for cross-export semantic comparisons."""
    if is_missing_scalar(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def find_duplicate_ids(ids: Iterable[Any]) -> List[Any]:
    s = pd.Series(list(ids), dtype="object")
    counts = s.value_counts()
    return sorted(counts[counts > 1].index.tolist(), key=str)


def find_id_discrepancies(expected_ids: Iterable[Any], actual_ids: Iterable[Any]) -> Dict[str, Any]:
    exp = set(map(str, expected_ids))
    act = set(map(str, actual_ids))
    return {
        "missing_ids": sorted(exp - act),
        "extra_ids": sorted(act - exp),
        "duplicate_ids": find_duplicate_ids(actual_ids),
        "n_expected": len(exp),
        "n_actual_ids": len(act),
    }


def compare_export(
    master: pd.DataFrame,
    other: pd.DataFrame,
    id_col: str = ID_COL,
    float_tol: float = 1e-7,
) -> Dict[str, Any]:
    """Compare an export to the master frame by stable ID.

    Returns raw representation mismatches and semantically normalised
    mismatches (null spellings and tiny float-rounding differences ignored).
    """
    m = master.copy()
    o = other.copy()
    m[id_col] = m[id_col].astype(str)
    o[id_col] = o[id_col].astype(str)
    disc = find_id_discrepancies(m[id_col], o[id_col])
    common = sorted(set(m[id_col]) & set(o[id_col]))
    m2 = m.set_index(id_col).loc[common]
    o2 = o.set_index(id_col).loc[common]

    common_cols = [c for c in m.columns if c in o.columns and c != id_col]
    missing_cols = sorted(set(m.columns) - set(o.columns))
    extra_cols = sorted(set(o.columns) - set(m.columns))

    raw_mismatch_by_col: Dict[str, int] = {}
    semantic_mismatch_by_col: Dict[str, int] = {}
    max_abs_float_diff = 0.0
    examples: List[Dict[str, Any]] = []

    for col in common_cols:
        raw_count = 0
        sem_count = 0
        for row_id, a, b in zip(common, m2[col].tolist(), o2[col].tolist()):
            ca, cb = canonical_value(a), canonical_value(b)
            # Raw mismatch (strict, but NaN == NaN)
            both_na = is_missing_scalar(a) and is_missing_scalar(b)
            if not both_na and not (a == b):
                raw_count += 1
            # Semantic mismatch
            same = False
            if ca is None and cb is None:
                same = True
            elif isinstance(ca, bool) and isinstance(cb, bool):
                same = ca == cb
            elif isinstance(ca, (int, float)) and isinstance(cb, (int, float)) and not isinstance(ca, bool) and not isinstance(cb, bool):
                diff = abs(float(ca) - float(cb))
                max_abs_float_diff = max(max_abs_float_diff, diff)
                same = diff <= float_tol
            else:
                same = str(ca) == str(cb)
            if not same:
                sem_count += 1
                if len(examples) < 25:
                    examples.append(
                        {
                            "id": row_id,
                            "column": col,
                            "master": None if ca is None else str(ca)[:160],
                            "export": None if cb is None else str(cb)[:160],
                        }
                    )
        if raw_count:
            raw_mismatch_by_col[col] = raw_count
        if sem_count:
            semantic_mismatch_by_col[col] = sem_count

    return {
        "n_master": int(len(m)),
        "n_export": int(len(other)),
        "n_common_ids": len(common),
        "missing_ids": len(disc["missing_ids"]),
        "missing_id_examples": disc["missing_ids"][:10],
        "extra_ids": len(disc["extra_ids"]),
        "extra_id_examples": disc["extra_ids"][:10],
        "duplicate_ids": len(disc["duplicate_ids"]),
        "duplicate_id_examples": disc["duplicate_ids"][:10],
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "raw_mismatch_columns": raw_mismatch_by_col,
        "raw_mismatch_cells": int(sum(raw_mismatch_by_col.values())),
        "semantic_mismatch_columns": semantic_mismatch_by_col,
        "semantic_mismatch_cells": int(sum(semantic_mismatch_by_col.values())),
        "max_abs_float_diff": max_abs_float_diff,
        "mismatch_examples": examples,
        "consistent_semantically": (
            len(disc["missing_ids"]) == 0
            and len(disc["extra_ids"]) == 0
            and len(disc["duplicate_ids"]) == 0
            and not missing_cols
            and len(semantic_mismatch_by_col) == 0
        ),
    }


def validate_feature_target_separation(
    columns: Sequence[str],
    feature_columns: Sequence[str],
    forbidden_columns: Sequence[str] = FORBIDDEN_FEATURE_COLUMNS,
) -> List[str]:
    """Raise-free check used by tests and candidate builder.

    Returns a list of violations. Empty list means the candidate columns contain
    only allowed features plus ``y_loss``, ``group_id`` and category metadata.
    """
    cols = set(columns)
    feats = set(feature_columns)
    forbidden = set(forbidden_columns)
    violations: List[str] = []
    present_features = cols & feats
    not_features = present_features - feats  # sanity
    if not_features:
        violations.append(f"Unexpected non-feature columns listed as features: {sorted(not_features)}")
    leaked = present_features & forbidden
    if leaked:
        violations.append(f"Forbidden columns present in feature set: {sorted(leaked)}")
    # Any forbidden column present in candidate other than allowed metadata/target
    allowed_non_feature = {"y_loss", "group_id", "category_short"}
    extra_leaks = (cols & forbidden) - allowed_non_feature
    # Note: category_short is in forbidden list intentionally for ML features but
    # is allowed as metadata in the dataset candidate file.
    if extra_leaks:
        violations.append(f"Forbidden columns present in candidate table: {sorted(extra_leaks)}")
    return violations


def pearson_safe(x: pd.Series, y: pd.Series) -> float:
    mask = x.notna() & y.notna()
    if mask.sum() < 3:
        return float("nan")
    xv = x[mask].astype(float)
    yv = y[mask].astype(float)
    if xv.std() == 0 or yv.std() == 0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])
