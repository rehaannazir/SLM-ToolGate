"""Shared paths, constants, and deterministic metric helpers for Phase 5.

Phase 5 experiments are exploratory and read-only with respect to every frozen
Phase 1-4 artifact.  No model is trained, no calibrator is refitted, no frozen
threshold is changed, and no frozen dataset/split file is regenerated.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd

from phase2_common import FEATURE_CONFIG_C, OFFICIAL_COHORT_CSV, ROOT, sha256_file
from phase3_common import GROUP_COLUMN, load_split_roles, write_json

PHASE5_RESULTS_DIR = ROOT / "results" / "phase5"
SCHEMA_DRIFT_DIR = PHASE5_RESULTS_DIR / "schema_drift"
WINDOW_DIR = PHASE5_RESULTS_DIR / "window_recalibration"
CROSS_MODEL_DIR = PHASE5_RESULTS_DIR / "cross_model"
PHASE5_REPORTS_DIR = ROOT / "reports" / "phase5"
PHASE5_FIGURES_DIR = PHASE5_REPORTS_DIR / "figures"
PHASE5_COMPARISON_CSV = PHASE5_RESULTS_DIR / "phase5_comparison.csv"
PHASE5_COMPARISON_SUMMARY_JSON = PHASE5_RESULTS_DIR / "phase5_comparison_summary.json"

RAW_MASTER_CSV = (
    ROOT
    / "data"
    / "raw"
    / "BFCL_ML_Project_V5_2"
    / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
)
PHASE4_EVAL_PREDICTIONS_CSV = (
    ROOT / "results" / "phase4" / "test_evaluation_predictions.csv"
)
PHASE3_CALIBRATED_CALIBRATION_CSV = (
    ROOT / "results" / "phase3" / "calibrated_calibration_predictions.csv"
)

FEATURES_18: tuple[str, ...] = tuple(FEATURE_CONFIG_C)
if len(FEATURES_18) != 18 or len(set(FEATURES_18)) != 18:
    raise RuntimeError("Phase 5 requires the exact 18-feature Configuration C")

SCHEMA_DRIFT_SEED = 20261230
SCHEMA_DRIFT_FRACTION = 0.20
WINDOW_K_VALUES: tuple[int, ...] = (50, 100, 200, 400)
WINDOW_REPEATS = 250
WINDOW_SEED_BASE = 20261230
PRIMARY_ALPHA = 0.05
PRIMARY_LAMBDA = 0.17501723653727247
GROUP_COL = GROUP_COLUMN  # "group_id_near_0.9"


def ensure_phase5_directories() -> None:
    for path in (
        PHASE5_RESULTS_DIR,
        SCHEMA_DRIFT_DIR,
        WINDOW_DIR,
        CROSS_MODEL_DIR,
        PHASE5_REPORTS_DIR,
        PHASE5_FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def relpath(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv_file(
    path: Path, frame: pd.DataFrame, *, float_format: str | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format=float_format,
    )


def write_text_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def deterministic_group_hash(group_ids: Iterable[str]) -> str:
    """Stable SHA-256 over sorted unique group identifiers."""
    unique = sorted({str(g) for g in group_ids})
    payload = "\n".join(unique).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_official_cohort() -> pd.DataFrame:
    return pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False)


def load_split_with_cohort() -> pd.DataFrame:
    cohort = load_official_cohort()
    split = pd.read_csv(
        ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv",
        low_memory=False,
    )
    if list(split.columns) != ["id", "candidate_row_index", GROUP_COL, "split"]:
        raise ValueError("Unexpected frozen split schema")
    if len(cohort) != 2431 or len(split) != 2431:
        raise ValueError("Unexpected frozen cohort/split row count")
    if set(cohort["id"]) != set(split["id"]):
        raise ValueError("Frozen split IDs do not match frozen cohort IDs")
    cohort_keep = [
        "id",
        *FEATURES_18,
        "y_loss",
        "category_short",
        "is_integrity_guard",
        "label_status",
    ]
    cohort_keep = [c for c in cohort_keep if c in cohort.columns]
    merged = split.merge(
        cohort[cohort_keep],
        on="id",
        how="left",
        validate="one_to_one",
    )
    if merged[GROUP_COL].nunique() < 2200:
        raise ValueError("Unexpected group count in frozen cohort")
    return merged


def load_test_frame_for_phase5() -> pd.DataFrame:
    """Frozen test 608-row frame with labels, features, and saved predictions.

    Labels are joined only for post-hoc Phase 5 evaluation; all frozen inputs
    remain unmodified.  Group and partition membership are verified.
    """
    split = load_split_with_cohort()
    test = split.loc[split["split"].eq("test")].copy().reset_index(drop=True)
    preds = pd.read_csv(
        PHASE4_EVAL_PREDICTIONS_CSV, float_precision="round_trip", low_memory=False
    )
    if len(test) != 608 or len(preds) != 608:
        raise ValueError("Unexpected locked-test row count")
    if test["id"].astype(str).tolist() != preds["id"].astype(str).tolist():
        raise ValueError("Locked-test IDs do not align with frozen Phase 4 predictions")
    for column in (
        "group_id_near_0.9",
        "category_short",
        "y_loss",
        "raw_probability",
        "calibrated_probability",
    ):
        if column not in preds.columns:
            raise ValueError(f"Missing Phase 4 prediction column: {column}")
    if not (
        test[GROUP_COL].astype(str).to_numpy()
        == preds[GROUP_COL].astype(str).to_numpy()
    ).all():
        raise ValueError("Locked-test groups do not align with Phase 4 predictions")
    baseline = preds[
        [
            "id",
            GROUP_COL,
            "category_short",
            "y_loss",
            "raw_probability",
            "calibrated_probability",
        ]
    ].copy()
    baseline = baseline.rename(
        columns={
            "raw_probability": "baseline_raw_probability",
            "calibrated_probability": "baseline_calibrated_probability",
        }
    )
    features = test[["id", *FEATURES_18]].copy()
    from_raw = pd.read_csv(
        RAW_MASTER_CSV, low_memory=False, usecols=["id", "tools_json", "parsed_calls_json"]
    )
    from_raw = from_raw[from_raw["id"].isin(set(baseline["id"]))].copy()
    if len(from_raw) != 608:
        raise ValueError("Expected 608 raw-master rows for locked test")
    out = baseline.merge(features, on="id", how="left", validate="one_to_one")
    out = out.merge(from_raw, on="id", how="left", validate="one_to_one")
    if out[["tools_json", "parsed_calls_json"]].isna().any().any():
        raise ValueError("Raw schema/call fields missing for locked-test rows")
    return out


def _parse_calls(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _parse_tools(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    return []


def compute_schema_features(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Recompute the schema-alignment features with the frozen definitions.

    Verified to reproduce the frozen values exactly on the unmodified locked
    test rows for name_in_schema_frac, required_coverage, and unknown_param_frac.
    """
    tool_map = {
        str(t.get("name")): (t.get("parameters") or {}) for t in tools
    }
    if not calls:
        return {
            "name_in_schema_frac": 0.0,
            "required_coverage": 0.0,
            "unknown_param_frac": 0.0,
        }
    name_hits = 0
    required_covs: List[float] = []
    unknown_fracs: List[float] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = str(call.get("name"))
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, Mapping):
            args = {}
        if name in tool_map:
            name_hits += 1
            params = tool_map[name] if isinstance(tool_map[name], Mapping) else {}
            props = params.get("properties") or {}
            if not isinstance(props, Mapping):
                props = {}
            required = params.get("required") or []
            if required:
                covered = sum(1 for key in required if key in args)
                required_covs.append(float(covered / len(required)))
            else:
                required_covs.append(1.0)
            total_args = len(args)
            unknown = sum(1 for key in args if key not in props)
            if total_args:
                unknown_fracs.append(float(unknown / total_args))
            else:
                unknown_fracs.append(0.0)
        else:
            required_covs.append(0.0)
            unknown_fracs.append(1.0)
    n_calls = len(calls)
    return {
        "name_in_schema_frac": float(name_hits / n_calls),
        "required_coverage": float(np.mean(required_covs)) if required_covs else 0.0,
        "unknown_param_frac": float(np.mean(unknown_fracs)) if unknown_fracs else 0.0,
    }


def parse_tools_and_calls(
    tools_json: Any, parsed_calls_json: Any
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return _parse_tools(tools_json), _parse_calls(parsed_calls_json)


def compute_group_policy_metrics(
    *,
    y_loss: Sequence[int],
    group_ids: Sequence[str],
    execute_mask: Sequence[bool],
    alpha: float = PRIMARY_ALPHA,
) -> Dict[str, Any]:
    """Compute coverage/risk metrics for one policy on a labelled evaluation set.

    Group-level loss follows Phase 3: L_g = mean_{i in g} 1[exec_i] * y_i.
    Evaluation corrected bound is the same Phase 3 finite-sample estimator
    applied to the evaluation groups; it is reported diagnostically and does
    not turn an exploratory evaluation into a new guarantee.
    """
    y = np.asarray(y_loss, dtype=float).reshape(-1)
    execute = np.asarray(execute_mask, dtype=bool).reshape(-1)
    groups = pd.Series([str(g) for g in group_ids], dtype=object)
    if len(y) != len(execute) or len(groups) != len(y):
        raise ValueError("Metric input length mismatch")
    if len(y) == 0:
        raise ValueError("Metric input must be non-empty")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("y_loss must be binary 0/1")

    group_codes, uniques = pd.factorize(groups, sort=True)
    n_groups = len(uniques)
    group_counts = np.bincount(group_codes, minlength=n_groups).astype(float)
    row_loss = execute.astype(float) * y
    group_losses = np.bincount(
        group_codes, weights=row_loss, minlength=n_groups
    ) / group_counts
    if ((group_losses < 0.0) | (group_losses > 1.0)).any():
        raise AssertionError("Group loss escaped [0, 1]")

    n_rows = int(len(y))
    executed_calls = int(execute.sum())
    executed_failures = int((execute & (y == 1)).sum())
    correctly_executed = int((execute & (y == 0)).sum())
    group_loss_sum = float(group_losses.sum())
    group_mean_loss = float(group_losses.mean())
    corrected_bound = float((1.0 + group_loss_sum) / (n_groups + 1.0))
    coverage = float(executed_calls / n_rows)
    joint_risk = float(executed_failures / n_rows)
    conditional = (
        float(executed_failures / executed_calls)
        if executed_calls > 0
        else float("nan")
    )
    group_has_exec = np.bincount(
        group_codes, weights=execute.astype(float), minlength=n_groups
    ) > 0
    group_has_fail = np.bincount(
        group_codes,
        weights=(execute & (y == 1)).astype(float),
        minlength=n_groups,
    ) > 0
    leak_tol = 1e-12
    return {
        "n_eval_rows": n_rows,
        "n_eval_groups": int(n_groups),
        "executed_calls": executed_calls,
        "abstained_calls": int(n_rows - executed_calls),
        "execution_coverage": coverage,
        "executed_failures": executed_failures,
        "correctly_executed_calls": correctly_executed,
        "empirical_joint_risk": joint_risk,
        "conditional_failure_rate": conditional,
        "group_mean_bounded_loss": group_mean_loss,
        "evaluation_corrected_bound": corrected_bound,
        "groups_with_executed_calls": int(group_has_exec.sum()),
        "groups_with_executed_failures": int(group_has_fail.sum()),
        "group_realized_risk_violation": bool(group_mean_loss > alpha + leak_tol),
        "row_joint_risk_violation": bool(joint_risk > alpha + leak_tol),
        "conditional_rate_exceeds_alpha": bool(
            not math.isnan(conditional) and conditional > alpha + leak_tol
        ),
        "evaluation_bound_violation": bool(corrected_bound > alpha + leak_tol),
    }


def verify_phase5_frozen_inputs() -> Dict[str, Any]:
    from gate.gate_config import verify_all_frozen_artifacts

    return verify_all_frozen_artifacts()


__all__ = [
    "CROSS_MODEL_DIR",
    "FEATURES_18",
    "GROUP_COL",
    "PHASE3_CALIBRATED_CALIBRATION_CSV",
    "PHASE4_EVAL_PREDICTIONS_CSV",
    "PHASE5_COMPARISON_CSV",
    "PHASE5_COMPARISON_SUMMARY_JSON",
    "PHASE5_FIGURES_DIR",
    "PHASE5_REPORTS_DIR",
    "PHASE5_RESULTS_DIR",
    "PRIMARY_ALPHA",
    "PRIMARY_LAMBDA",
    "RAW_MASTER_CSV",
    "SCHEMA_DRIFT_DIR",
    "SCHEMA_DRIFT_FRACTION",
    "SCHEMA_DRIFT_SEED",
    "WINDOW_DIR",
    "WINDOW_K_VALUES",
    "WINDOW_REPEATS",
    "WINDOW_SEED_BASE",
    "compute_group_policy_metrics",
    "compute_schema_features",
    "deterministic_group_hash",
    "ensure_phase5_directories",
    "load_official_cohort",
    "load_split_with_cohort",
    "load_test_frame_for_phase5",
    "parse_tools_and_calls",
    "read_json_file",
    "relpath",
    "sha256_file",
    "verify_phase5_frozen_inputs",
    "write_csv_file",
    "write_json",
    "write_text_file",
]
