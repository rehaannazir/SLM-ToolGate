"""Shared definitions for the frozen Phase 2 AST modeling cohorts.

This module defines the approved feature configurations, cohort schemas,
forbidden-predictor assertion, and small validation helpers. It never modifies
source data. The frozen cohort files are built once by
``src/build_phase2_cohorts.py`` and validated by ``src/validate_phase2_cohorts.py``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

from audit_common import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    PARSER_INTEGRITY_FEATURES,
    REDUCED_FEATURE_COLUMNS,
    ROOT,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

CANDIDATE_CSV = PROCESSED_DIR / "primary_ast_dataset_candidate.csv"
CROSSWALK_CSV = PROCESSED_DIR / "primary_ast_dataset_candidate_crosswalk.csv"
MASTER_CSV = (
    ROOT
    / "data"
    / "raw"
    / "BFCL_ML_Project_V5_2"
    / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
)

OFFICIAL_COHORT_CSV = PROCESSED_DIR / "phase2_official_ast_v1.csv"
SENSITIVITY_COHORT_CSV = PROCESSED_DIR / "phase2_ast_guard_sensitivity_v1.csv"
GUARD_SUBSET_CSV = PROCESSED_DIR / "phase2_integrity_guard_v1.csv"
DATASET_MANIFEST_JSON = PROCESSED_DIR / "phase2_dataset_manifest.json"
FEATURE_CONFIGS_JSON = RESULTS_DIR / "phase2_feature_configurations.json"
VALIDATION_JSON = RESULTS_DIR / "phase2_cohort_validation.json"

# ---------------------------------------------------------------------------
# Approved feature configurations
# ---------------------------------------------------------------------------
FEATURE_CONFIG_A: List[str] = [
    "mean_log_prob",
    "min_token_prob",
    "mean_entropy",
    "max_entropy",
    "mean_margin",
    "name_mean_log_prob",
    "args_mean_log_prob",
]

FEATURE_CONFIG_B_SCHEMA_BLOCK: List[str] = [
    "name_in_schema_frac",
    "required_coverage",
    "unknown_param_frac",
    "arg_grounding_frac",
    "argument_count_ratio",
]

FEATURE_CONFIG_B: List[str] = FEATURE_CONFIG_A + FEATURE_CONFIG_B_SCHEMA_BLOCK

# Exact 18-feature list from PHASE_2_READINESS_REPORT.md / Experiment C.
FEATURE_CONFIG_C: List[str] = [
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

FEATURE_CONFIGS: Dict[str, List[str]] = {
    "A": FEATURE_CONFIG_A,
    "B": FEATURE_CONFIG_B,
    "C": FEATURE_CONFIG_C,
}
FEATURE_CONFIG_NAMES: Dict[str, str] = {
    "A": "uncertainty_only",
    "B": "uncertainty_plus_schema",
    "C": "existing_reduced_18",
}

# Coherence checks against the Phase 1 shared definitions.
assert FEATURE_CONFIG_C == list(REDUCED_FEATURE_COLUMNS), (
    "FEATURE_CONFIG_C must equal the existing reduced 18-feature list"
)
assert set(FEATURE_CONFIG_A).issubset(set(FEATURE_CONFIG_B))
assert set(FEATURE_CONFIG_B).issubset(set(FEATURE_CONFIG_C))
assert set(FEATURE_CONFIG_C) == set(FEATURE_COLUMNS) - set(PARSER_INTEGRITY_FEATURES)
assert len(FEATURE_CONFIG_A) == 7
assert len(FEATURE_CONFIG_B) == 12
assert len(FEATURE_CONFIG_C) == 18

# The full 23-feature set is diagnostic only, never deployable.
DIAGNOSTIC_ONLY_FULL_23_FEATURES: List[str] = list(FEATURE_COLUMNS)

# ---------------------------------------------------------------------------
# Safeguards against leakage / metadata misuse
# ---------------------------------------------------------------------------
GROUPING_AND_ID_METADATA: List[str] = [
    "id",
    "candidate_row_index",
    "category_short",
    "group_id",
    "group_id_exact",
    "group_id_near_0.9",
    "group_size_exact",
    "group_size_near_0.9",
    "source_group_size_exact",
    "source_group_size_near_0.9",
    "normalized_question_sha256_16",
]

TARGET_AND_PROVENANCE_METADATA: List[str] = [
    "y_loss",
    "evaluation_type",
    "label_status",
    "is_integrity_guard",
]

# Union of all Phase 1 forbidden columns plus Phase 2 grouping/ID/target fields.
FORBIDDEN_PREDICTORS: List[str] = sorted(
    set(FORBIDDEN_FEATURE_COLUMNS)
    | set(GROUPING_AND_ID_METADATA)
    | set(TARGET_AND_PROVENANCE_METADATA)
)

# Explicitly forbidden classes requested for the Phase 2 leakage check.
FORBIDDEN_PREDICTOR_CATEGORIES: Dict[str, List[str]] = {
    "target_leakage": [
        "y_loss",
        "loss",
        "loss_name_only",
        "label_correct",
        "label_status",
        "label_method",
        "label_name_ok",
        "label_args_ok",
        "label_reason",
        "ast_error_type",
        "ast_errors_json",
    ],
    "ground_truth_leakage": ["ground_truth_json"],
    "raw_response_leakage": ["raw_response", "parsed_calls_json", "question_json", "tools_json"],
    "sample_id_leakage": [
        "id",
        "sample_key",
        "source_file",
        "answer_source_file",
        "source_line",
        "candidate_row_index",
        "normalized_question_sha256_16",
    ],
    "grouping_metadata": [
        "category_short",
        "group_id",
        "group_id_exact",
        "group_id_near_0.9",
        "group_size_exact",
        "group_size_near_0.9",
        "source_group_size_exact",
        "source_group_size_near_0.9",
    ],
    "post_execution_outcome_leakage": [
        "status",
        "error",
        "infer_seconds",
        "retry_count",
        "model_id",
        "model_revision",
        "run_info",
    ],
    "prompt_and_benchmark_metadata": [
        "benchmark_category",
        "task_type",
        "evaluation_type",
    ],
}


def assert_no_forbidden_predictors(
    feature_names: Sequence[str],
    *,
    context: str = "feature configuration",
) -> None:
    """Reject any forbidden, duplicate, or non-string predictor name.

    This is the single automated assertion used by cohort validation and future
    modeling/split code before constructing a feature matrix. It rejects target,
    ground-truth, raw-response, sample-ID, grouping-metadata, and
    post-execution columns.
    """
    if isinstance(feature_names, (str, bytes)):
        raise TypeError(f"{context}: feature_names must be a sequence of column names")
    names = list(feature_names)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{context}: every predictor name must be a non-empty string")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{context}: duplicate predictors: {duplicates}")
    forbidden = sorted(set(names) & set(FORBIDDEN_PREDICTORS))
    if forbidden:
        raise ValueError(f"{context}: forbidden predictors rejected: {forbidden}")


def validate_feature_configurations() -> Dict[str, Any]:
    """Validate nesting, exact counts, and leakage separation of A/B/C."""
    assert_no_forbidden_predictors(FEATURE_CONFIG_A, context="config A")
    assert_no_forbidden_predictors(FEATURE_CONFIG_B, context="config B")
    assert_no_forbidden_predictors(FEATURE_CONFIG_C, context="config C")
    if not set(FEATURE_CONFIG_A).issubset(FEATURE_CONFIG_B):
        raise ValueError("Config A must be a subset of config B")
    if not set(FEATURE_CONFIG_B).issubset(FEATURE_CONFIG_C):
        raise ValueError("Config B must be a subset of config C")
    parser_overlap = sorted(
        set(FEATURE_CONFIG_C) & set(PARSER_INTEGRITY_FEATURES)
    )
    if parser_overlap:
        raise ValueError(
            f"Approved config C must not include parser-integrity gates: {parser_overlap}"
        )
    if set(FEATURE_CONFIG_C) & set(FORBIDDEN_PREDICTORS):
        raise AssertionError("Approved config C intersects forbidden predictors")
    return {
        "feature_configurations_valid": True,
        "sizes": {key: len(value) for key, value in FEATURE_CONFIGS.items()},
        "A_subset_B": True,
        "B_subset_C": True,
        "parser_integrity_overlap_with_approved_configs": parser_overlap,
        "forbidden_predictor_overlap": [],
    }


def feature_configuration_payload() -> Dict[str, Any]:
    """Return the deterministic JSON payload documenting A/B/C."""
    front_matter = "defined in PHASE_2_READINESS_REPORT.md"
    return {
        "config_version": "phase2_feature_configurations_v1",
        "source_document": f"reports/audits/{front_matter}",
        "target_column": "y_loss",
        "grouping_key": "group_id_near_0.9",
        "approved_cohort_feature_columns": list(FEATURE_CONFIG_C),
        "feature_columns_source": "Union of A/B/C; equals existing reduced 18-feature set",
        "configurations": {
            "A": {
                "name": FEATURE_CONFIG_NAMES["A"],
                "experiment": "Experiment A - uncertainty-only",
                "n_features": len(FEATURE_CONFIG_A),
                "features": list(FEATURE_CONFIG_A),
                "deployable_candidate": True,
                "caveats": [
                    "Model-internal uncertainty features only; still requires calibrated evaluation and leakage-safe preprocessing.",
                ],
            },
            "B": {
                "name": FEATURE_CONFIG_NAMES["B"],
                "experiment": "Experiment B - uncertainty plus schema/argument consistency ablation",
                "n_features": len(FEATURE_CONFIG_B),
                "features": list(FEATURE_CONFIG_B),
                "deployable_candidate": True,
                "caveats": [
                    "Schema/argument consistency features may act as rubric proxies; report ablation against Experiment A.",
                ],
            },
            "C": {
                "name": FEATURE_CONFIG_NAMES["C"],
                "experiment": "Experiment C - existing reduced feature set (caveated)",
                "n_features": len(FEATURE_CONFIG_C),
                "features": list(FEATURE_CONFIG_C),
                "deployable_candidate": False,
                "deployable_candidate_note": (
                    "Approved for Phase 2 comparison under explicit caveats, not an "
                    "automatically deployable feature set."
                ),
                "caveats": [
                    "Excludes the five parser-integrity indicators but retains schema/argument, length, call-count, and similarity features that may be rubric proxies or benchmark artifacts.",
                    "Zero direct overlap with the 31 forbidden columns does not establish deployability.",
                    "Phase 1 audit identified 24 deterministic gate rules across AST scopes and 14 correlated feature pairs (|r| >= 0.7).",
                    "Report correlated-feature ablation, univariate/leakage diagnostics, and subgroup error analysis alongside Experiment C results.",
                    "Three features have structural missingness in the frozen official cohort (6 rows each): schema_complexity, argument_count_ratio, query_tool_cosine. Preserve NaN; fit any imputation inside training folds only.",
                ],
            },
        },
        "full_23_feature_set": {
            "features": list(DIAGNOSTIC_ONLY_FULL_23_FEATURES),
            "status": "diagnostic_only_never_deployable",
            "reason": (
                "Adds five parser-integrity gate indicators that encode the "
                "response-integrity guard rule and can act as target proxies."
            ),
            "included_in_frozen_cohort_files": False,
        },
        "parser_integrity_gate_features_excluded_from_cohorts": list(
            PARSER_INTEGRITY_FEATURES
        ),
        "forbidden_predictors": list(FORBIDDEN_PREDICTORS),
        "forbidden_predictor_categories": FORBIDDEN_PREDICTOR_CATEGORIES,
        "non_predictive_metadata_allowed_in_cohort_files": (
            GROUPING_AND_ID_METADATA + TARGET_AND_PROVENANCE_METADATA
        ),
        "leakage_safeguard": (
            "assert_no_forbidden_predictors() must reject forbidden columns before "
            "any feature matrix is constructed."
        ),
    }


# ---------------------------------------------------------------------------
# Frozen cohort schemas and expected counts
# ---------------------------------------------------------------------------
COHORT_METADATA_PREFIX = [
    "id",
    "candidate_row_index",
    "evaluation_type",
    "label_status",
    "is_integrity_guard",
]
COHORT_METADATA_SUFFIX = [
    "y_loss",
    "category_short",
    "group_id",
    "group_id_exact",
    "group_id_near_0.9",
    "group_size_exact",
    "group_size_near_0.9",
    "source_group_size_exact",
    "source_group_size_near_0.9",
]
COHORT_COLUMNS: List[str] = (
    COHORT_METADATA_PREFIX + list(FEATURE_CONFIG_C) + COHORT_METADATA_SUFFIX
)

EXPECTED_COUNTS: Dict[str, Dict[str, int]] = {
    "official": {
        "rows": 2431,
        "y_loss_0": 1838,
        "y_loss_1": 593,
        "guards": 0,
        "near_groups": 2296,
        "exact_groups": 2310,
    },
    "sensitivity": {
        "rows": 2464,
        "y_loss_0": 1838,
        "y_loss_1": 626,
        "guards": 33,
        "near_groups": 2329,
    },
    "guard": {
        "rows": 33,
        "y_loss_0": 0,
        "y_loss_1": 33,
        "guards": 33,
        "near_groups": 33,
    },
}

# Allowed structural missingness in the 18-feature approved set.
EXPECTED_MISSING_COUNTS: Dict[str, Dict[str, int]] = {
    "official": {
        "schema_complexity": 6,
        "argument_count_ratio": 6,
        "query_tool_cosine": 6,
    },
    "sensitivity": {
        "schema_complexity": 6,
        "argument_count_ratio": 6,
        "query_tool_cosine": 6,
    },
    "guard": {},
}

# Semantic bounds for the 18 approved numeric features (non-missing values).
FEATURE_BOUNDS: Dict[str, Dict[str, Any]] = {
    "prompt_token_len": {"min": 1, "max": None, "inclusive_min": True},
    "gen_token_len": {"min": 1, "max": 1024, "inclusive_min": True},
    "num_available_tools": {"min": 1, "max": None, "inclusive_min": True},
    "num_pred_calls": {"min": 0, "max": None, "inclusive_min": True},
    "mean_log_prob": {"min": None, "max": 0, "inclusive_min": None},
    "min_token_prob": {"min": 0, "max": 1, "inclusive_min": True},
    "mean_entropy": {"min": 0, "max": None, "inclusive_min": True},
    "max_entropy": {"min": 0, "max": None, "inclusive_min": True},
    "mean_margin": {"min": 0, "max": 1, "inclusive_min": True},
    "name_mean_log_prob": {"min": None, "max": 0, "inclusive_min": None},
    "args_mean_log_prob": {"min": None, "max": 0, "inclusive_min": None},
    "name_in_schema_frac": {"min": 0, "max": 1, "inclusive_min": True},
    "required_coverage": {"min": 0, "max": 1, "inclusive_min": True},
    "unknown_param_frac": {"min": 0, "max": 1, "inclusive_min": True},
    "arg_grounding_frac": {"min": 0, "max": 1, "inclusive_min": True},
    "schema_complexity": {"min": 0, "max": None, "inclusive_min": True},
    "argument_count_ratio": {"min": 0, "max": None, "inclusive_min": True},
    "query_tool_cosine": {"min": -1, "max": 1, "inclusive_min": True},
}

SIMPLE_363 = "simple_363"
OFFICIAL_LABEL_STATUS = "official_ast_label"
GUARD_LABEL_STATUS = "ast_output_integrity_failure"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_exact(path: Path) -> pd.DataFrame:
    """Read CSV with all literal cells as strings (empty stays empty)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def _numeric_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[list(FEATURE_CONFIG_C)].apply(pd.to_numeric, errors="coerce")


def validate_numeric_bounds(df: pd.DataFrame) -> Dict[str, Any]:
    """Check all 18 approved feature columns are numeric, finite, and in bounds."""
    failures: List[Dict[str, Any]] = []
    numeric = _numeric_feature_frame(df)
    for feature in FEATURE_CONFIG_C:
        series = numeric[feature]
        raw = df[feature]
        nonmissing_mask = raw.astype(str).str.strip() != ""
        nonnumeric_mask = nonmissing_mask & series.isna()
        if nonnumeric_mask.any():
            failures.append(
                {
                    "feature": feature,
                    "check": "numeric_parse",
                    "count": int(nonnumeric_mask.sum()),
                    "examples": df.loc[nonnumeric_mask, "id"].head(5).tolist()
                    if "id" in df.columns
                    else [],
                }
            )
        finite_values = series.dropna()
        if len(finite_values):
            finite_mask = finite_values.map(lambda x: math.isfinite(float(x)))
            if not bool(finite_mask.all()):
                failures.append(
                    {
                        "feature": feature,
                        "check": "finite",
                        "count": int((~finite_mask).sum()),
                    }
                )
        bounds = FEATURE_BOUNDS[feature]
        lo, hi = bounds["min"], bounds["max"]
        if lo is not None:
            bad = finite_values < lo
            if bad.any():
                failures.append({"feature": feature, "check": "min", "min": lo, "count": int(bad.sum())})
        if hi is not None:
            bad = finite_values > hi
            if bad.any():
                failures.append({"feature": feature, "check": "max", "max": hi, "count": int(bad.sum())})
    return {
        "passed": len(failures) == 0,
        "n_features_checked": len(FEATURE_CONFIG_C),
        "features_checked": list(FEATURE_CONFIG_C),
        "failures": failures,
    }


def numeric_feature_summary(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Return deterministic min/max/missing summary for approved features."""
    numeric = _numeric_feature_frame(df)
    summary: Dict[str, Dict[str, Any]] = {}
    for feature in FEATURE_CONFIG_C:
        s = numeric[feature]
        nonmissing = s.dropna()
        summary[feature] = {
            "missing": int(s.isna().sum()),
            "min": None if len(nonmissing) == 0 else float(nonmissing.min()),
            "max": None if len(nonmissing) == 0 else float(nonmissing.max()),
        }
    return summary
