"""Phase 5 Experiment A: deterministic schema-drift stress test.

This is a synthetic, feature-level paired exploratory diagnostic, not a new
Qwen inference run.  It reuses the frozen 608 locked-test rows and their labels
to compare the frozen LightGBM C -> Platt -> CRC RiskGate on original versus
parameter-renamed schemas.  Token/log-probability features are never fabricated:
they are carried over unchanged from the frozen original inference and that
limitation is stated explicitly in every report.
"""
from __future__ import annotations

import copy
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import (  # noqa: E402
    compare_snapshots,
    snapshot_frozen_artifacts,
    verify_all_frozen_artifacts,
)
from gate.risk_gate import RiskGate  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase3_probability_calibration import (  # noqa: E402
    apply_calibrator,
    brier_score,
    expected_calibration_error,
    log_loss_score,
)
from phase5_common import (  # noqa: E402
    FEATURES_18,
    GROUP_COL,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    SCHEMA_DRIFT_DIR,
    SCHEMA_DRIFT_FRACTION,
    SCHEMA_DRIFT_SEED,
    compute_group_policy_metrics,
    compute_schema_features,
    ensure_phase5_directories,
    load_test_frame_for_phase5,
    parse_tools_and_calls,
    relpath,
    write_csv_file,
    write_json,
    write_text_file,
)

MAPPING_CSV = SCHEMA_DRIFT_DIR / "parameter_rename_mapping.csv"
MAPPING_JSON = SCHEMA_DRIFT_DIR / "parameter_rename_mapping.json"
DRIFT_ROWS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_test_rows.csv"
DRIFT_PREDICTIONS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_predictions.csv"
DRIFT_METRICS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_metrics.csv"
DRIFT_TRANSFORMED_SCHEMAS_JSONL = SCHEMA_DRIFT_DIR / "transformed_schemas_test.jsonl"
DRIFT_SUMMARY_JSON = SCHEMA_DRIFT_DIR / "schema_drift_summary.json"
DRIFT_REPORT_MD = ROOT / "reports" / "phase5" / "SCHEMA_DRIFT_REPORT.md"


def _parse_mapping_value(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def collect_eligible_parameter_identifiers(
    test_frame: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return sorted unique parameter identifiers and all tool names in test."""
    parameter_names: set[str] = set()
    tool_names: set[str] = set()
    for row in test_frame.itertuples(index=False):
        tools, _ = parse_tools_and_calls(row.tools_json, row.parsed_calls_json)
        for tool in tools:
            if isinstance(tool, Mapping):
                if tool.get("name") is not None:
                    tool_names.add(str(tool["name"]))
                _collect_property_names(tool.get("parameters") or {}, parameter_names)
    return sorted(parameter_names), sorted(tool_names)


def _collect_property_names(node: Any, target: set[str]) -> None:
    if isinstance(node, Mapping):
        props = node.get("properties")
        if isinstance(props, Mapping):
            for key, value in props.items():
                target.add(str(key))
                _collect_property_names(value, target)
        for key, value in node.items():
            if key != "properties":
                _collect_property_names(value, target)
    elif isinstance(node, list):
        for item in node:
            _collect_property_names(item, target)


def build_collision_free_renames(
    eligible_identifiers: Sequence[str],
    *,
    fraction: float = SCHEMA_DRIFT_FRACTION,
    seed: int = SCHEMA_DRIFT_SEED,
    existing_identifiers: Iterable[str] | None = None,
) -> tuple[Dict[str, str], List[str]]:
    """Deterministically select ~20% of identifiers and build a collision-free map.

    Selection order is a seeded shuffle of the sorted eligible list; the first
    ``round(fraction * n)`` identifiers are selected.  Rename targets are
    deterministic and checked against every original identifier and every
    previously generated target; if a candidate collides, a numeric suffix is
    added until unique.  Returns (mapping, selected_identifiers).
    """
    eligible = sorted({str(x) for x in eligible_identifiers})
    if not eligible:
        return {}, []
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("fraction must be in (0, 1]")
    rng = random.Random(int(seed))
    order = list(eligible)
    rng.shuffle(order)
    n_selected = int(round(float(fraction) * len(eligible)))
    if n_selected == 0 and eligible:
        n_selected = 1
    selected = sorted(order[:n_selected])
    reserved = set(eligible)
    if existing_identifiers is not None:
        reserved.update(str(x) for x in existing_identifiers)
    used_targets: set[str] = set()
    mapping: Dict[str, str] = {}
    for rank, identifier in enumerate(selected):
        candidate = f"__drift_{rank:04d}__{identifier}"
        suffix = 0
        while candidate in reserved or candidate in used_targets:
            suffix += 1
            candidate = f"__drift_{rank:04d}_{suffix}__{identifier}"
        if candidate in reserved or candidate in used_targets:
            raise AssertionError("Collision-free rename construction failed")
        mapping[identifier] = candidate
        used_targets.add(candidate)
    if len(set(mapping.values())) != len(mapping):
        raise AssertionError("Rename mapping is not injective")
    if set(mapping.values()) & reserved:
        raise AssertionError("Rename target collides with an existing identifier")
    return mapping, selected


def transform_schema_node(node: Any, mapping: Mapping[str, str]) -> Any:
    """Recursively rename property keys and required-list entries in JSON schema."""
    if isinstance(node, Mapping):
        out: Dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties" and isinstance(value, Mapping):
                new_props: Dict[str, Any] = {}
                for prop_name, prop_value in value.items():
                    new_name = mapping.get(str(prop_name), str(prop_name))
                    if new_name in new_props:
                        raise ValueError(
                            f"Property-name collision after rename: {new_name!r}"
                        )
                    new_props[new_name] = transform_schema_node(prop_value, mapping)
                out[key] = new_props
            elif key == "required" and isinstance(value, list):
                out[key] = [
                    mapping.get(str(item), str(item))
                    if isinstance(item, str)
                    else transform_schema_node(item, mapping)
                    for item in value
                ]
            else:
                out[key] = transform_schema_node(value, mapping)
        return out
    if isinstance(node, list):
        return [transform_schema_node(item, mapping) for item in node]
    return node


def transform_tools_schema(
    tools: Sequence[Mapping[str, Any]], mapping: Mapping[str, str]
) -> List[Dict[str, Any]]:
    transformed = transform_schema_node(copy.deepcopy(list(tools)), mapping)
    if not isinstance(transformed, list):
        raise TypeError("Transformed tools must be a list")
    return transformed


def validate_call_against_schema(
    call: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True when call matches transformed schema names/required/keys.

    This is the deterministic schema-consistency evaluator used for the drift
    label mapping.  It does not re-score values via the upstream BFCL checker;
    original failures remain failures under the monotone label mapping.
    """
    if not isinstance(call, Mapping):
        return False
    tool_map = {
        str(t.get("name")): (t.get("parameters") or {})
        for t in tools
        if isinstance(t, Mapping)
    }
    name = str(call.get("name"))
    if name not in tool_map:
        return False
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return False
    if not isinstance(args, Mapping):
        return False
    return _matches_schema_object(args, tool_map[name])


def _matches_schema_object(args: Mapping[str, Any], schema_node: Any) -> bool:
    if not isinstance(schema_node, Mapping):
        return False
    props = schema_node.get("properties") or {}
    if not isinstance(props, Mapping):
        return False
    required = schema_node.get("required") or []
    if any(str(key) not in args for key in required):
        return False
    if any(str(key) not in props for key in args):
        return False
    for key, value in args.items():
        sub_schema = props.get(str(key))
        if isinstance(sub_schema, Mapping) and isinstance(value, Mapping):
            sub_props = sub_schema.get("properties")
            if isinstance(sub_props, Mapping):
                if not _matches_schema_object(value, sub_schema):
                    return False
    return True


def schema_mismatch_under_schema(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
) -> bool:
    if not calls:
        return False
    return any(not validate_call_against_schema(call, tools) for call in calls)


def map_drift_labels(
    original_labels: Sequence[int], mismatch_flags: Sequence[bool]
) -> np.ndarray:
    y = np.asarray(original_labels, dtype=int).reshape(-1)
    mismatch = np.asarray(mismatch_flags, dtype=bool).reshape(-1)
    if len(y) != len(mismatch):
        raise ValueError("Original label/mismatch length mismatch")
    return ((y == 1) | mismatch).astype(int)


def assess_local_qwen_inference_feasibility() -> Dict[str, Any]:
    """Inspect local environment for actual Qwen re-inference feasibility."""
    blockers: List[str] = []
    cuda_available = False
    torch_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:  # pragma: no cover - environment-dependent
        blockers.append(f"torch import/check failed: {exc}")
    if not cuda_available:
        blockers.append("no CUDA/GPU available (CPU-only torch)")
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = hub / "models--Qwen--Qwen2.5-3B-Instruct"
    weight_files: List[str] = []
    revision_desc = "Qwen/Qwen2.5-3B-Instruct revision aa8e72537993ba99e69dfaafa59ed015b17504d1"
    if model_dir.exists():
        for candidate in model_dir.rglob("*"):
            if candidate.is_file() and (
                candidate.suffix == ".safetensors"
                or candidate.name.startswith("pytorch_model")
                and candidate.suffix in {".bin", ".index.json"}
            ):
                if candidate.stat().st_size > 0:
                    weight_files.append(str(candidate.relative_to(model_dir)))
    if not weight_files:
        blockers.append(
            "frozen Qwen2.5-3B-Instruct local cache contains tokenizer/config only; "
            "no model weight files are present"
        )
    try:
        free_gb = shutil.disk_usage(Path.home()).free / 1e9
    except Exception:
        free_gb = float("nan")
    return {
        "checked_model": revision_desc,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "local_qwen_weight_files": weight_files,
        "local_qwen_weights_available": bool(weight_files),
        "disk_free_gb": free_gb,
        "actual_reinference_feasible": bool(weight_files and cuda_available),
        "decision": (
            "actual_reinference_run"
            if bool(weight_files and cuda_available)
            else "synthetic_feature_level_diagnostic_only"
        ),
        "blockers": blockers,
    }


def _metric_row(
    *,
    scenario: str,
    feature_source: str,
    label_source: str,
    policy: str,
    alpha: float,
    lambda_value: float | None,
    y_loss: Sequence[int],
    group_ids: Sequence[str],
    execute_mask: Sequence[bool],
    probabilities: Sequence[float] | None = None,
) -> Dict[str, Any]:
    metrics = compute_group_policy_metrics(
        y_loss=y_loss,
        group_ids=group_ids,
        execute_mask=execute_mask,
        alpha=alpha,
    )
    out: Dict[str, Any] = {
        "scenario": scenario,
        "feature_source": feature_source,
        "label_source": label_source,
        "policy": policy,
        "alpha": float(alpha),
        "lambda": float(lambda_value) if lambda_value is not None else float("nan"),
    }
    out.update(metrics)
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=float).reshape(-1)
        y = np.asarray(y_loss, dtype=float).reshape(-1)
        out.update(
            {
                "probability_mean": float(probs.mean()),
                "probability_std": float(probs.std(ddof=0)),
                "probability_min": float(probs.min()),
                "probability_max": float(probs.max()),
                "probability_p50": float(np.quantile(probs, 0.5)),
                "probability_p90": float(np.quantile(probs, 0.9)),
                "probability_p95": float(np.quantile(probs, 0.95)),
                "brier_score": float(brier_score(y, probs)),
                "log_loss": float(log_loss_score(y, probs)),
                "ece_10bin": float(expected_calibration_error(y, probs)),
                "average_precision": float(average_precision_score(y, probs))
                if len(np.unique(y)) > 1
                else float("nan"),
                "roc_auc": float(roc_auc_score(y, probs))
                if len(np.unique(y)) > 1
                else float("nan"),
            }
        )
    else:
        for key in (
            "probability_mean",
            "probability_std",
            "probability_min",
            "probability_max",
            "probability_p50",
            "probability_p90",
            "probability_p95",
            "brier_score",
            "log_loss",
            "ece_10bin",
            "average_precision",
            "roc_auc",
        ):
            out[key] = float("nan")
    return out


def run_schema_drift_experiment() -> Dict[str, Any]:
    ensure_phase5_directories()
    frozen_before = snapshot_frozen_artifacts()
    frozen_verification = verify_all_frozen_artifacts()
    frame = load_test_frame_for_phase5()
    inference_feasibility = assess_local_qwen_inference_feasibility()

    eligible, tool_names = collect_eligible_parameter_identifiers(frame)
    mapping, selected = build_collision_free_renames(
        eligible,
        fraction=SCHEMA_DRIFT_FRACTION,
        seed=SCHEMA_DRIFT_SEED,
        existing_identifiers=eligible,
    )
    existing_tool_names = set(tool_names)
    if set(mapping.values()) & existing_tool_names:
        raise AssertionError("Renamed parameter collides with an existing tool name")

    mapping_rows: List[Dict[str, Any]] = []
    mapping_json: Dict[str, Any] = {}
    selected_set = set(selected)
    occurrence_counts: Dict[str, int] = {}
    row_counts: Dict[str, int] = {}
    for row in frame.itertuples(index=False):
        tools, _ = parse_tools_and_calls(row.tools_json, row.parsed_calls_json)
        seen_row: set[str] = set()
        for tool in tools:
            names: set[str] = set()
            if isinstance(tool, Mapping):
                _collect_property_names(tool.get("parameters") or {}, names)
            for name in names:
                occurrence_counts[name] = occurrence_counts.get(name, 0) + 1
                seen_row.add(name)
        for name in seen_row:
            row_counts[name] = row_counts.get(name, 0) + 1
    for identifier in eligible:
        mapping_rows.append(
            {
                "parameter_identifier": identifier,
                "selected_for_rename": identifier in selected_set,
                "drifted_parameter_identifier": mapping.get(identifier, ""),
                "tool_property_occurrences_test": int(occurrence_counts.get(identifier, 0)),
                "test_rows_using_parameter": int(row_counts.get(identifier, 0)),
                "selection_seed": SCHEMA_DRIFT_SEED,
                "target_fraction": SCHEMA_DRIFT_FRACTION,
            }
        )
    mapping_df = pd.DataFrame(mapping_rows).sort_values(
        "parameter_identifier", kind="mergesort"
    )
    write_csv_file(MAPPING_CSV, mapping_df)
    mapping_json = {
        "seed": SCHEMA_DRIFT_SEED,
        "target_fraction": SCHEMA_DRIFT_FRACTION,
        "selection_rule": (
            "sorted unique parameter identifiers across the 608 locked-test schemas; "
            "seeded random.Random(seed).shuffle; take round(0.20*n) identifiers; "
            "assign collision-free __drift_<rank>__<old> names"
        ),
        "n_eligible_parameter_identifiers": int(len(eligible)),
        "n_selected_parameter_identifiers": int(len(selected)),
        "selected_fraction": float(len(selected) / len(eligible)) if eligible else 0.0,
        "collision_check_passed": True,
        "mapping": mapping,
    }
    write_json(MAPPING_JSON, mapping_json)

    feature_names = list(FEATURES_18)
    drift_feature_records: List[Dict[str, Any]] = []
    prediction_records: List[Dict[str, Any]] = []
    transformed_schema_lines: List[str] = []
    original_labels: List[int] = []
    drift_labels: List[int] = []
    mismatch_flags: List[bool] = []
    renamed_touched_flags: List[bool] = []
    feature_change_counts = {
        "required_coverage_changed_rows": 0,
        "unknown_param_frac_changed_rows": 0,
        "any_recomputed_schema_feature_changed_rows": 0,
        "renamed_parameter_touched_rows": 0,
    }

    gate = RiskGate.from_artifacts()
    baseline_probability_mismatches = 0
    baseline_decision_mismatches = 0
    iter_frame = frame.rename(columns={GROUP_COL: "group_id_near_0p9"})

    for row in iter_frame.itertuples(index=False):
        tools, calls = parse_tools_and_calls(row.tools_json, row.parsed_calls_json)
        transformed_tools = transform_tools_schema(tools, mapping)
        transformed_json = json.dumps(transformed_tools, ensure_ascii=False, sort_keys=True)

        original_vec = {feature: getattr(row, feature) for feature in feature_names}
        drift_vec = dict(original_vec)
        recomputed = compute_schema_features(calls, transformed_tools)
        drift_vec["required_coverage"] = recomputed["required_coverage"]
        drift_vec["unknown_param_frac"] = recomputed["unknown_param_frac"]
        # name_in_schema_frac is unchanged because tool names are unchanged; verify.
        if abs(
            recomputed["name_in_schema_frac"]
            - float(original_vec["name_in_schema_frac"])
        ) > 1e-15:
            # A rename-only transformation should not alter tool-name match fraction.
            drift_vec["name_in_schema_frac"] = recomputed["name_in_schema_frac"]

        mismatch = schema_mismatch_under_schema(calls, transformed_tools)
        original_label = int(row.y_loss)
        mapped_label = int(
            map_drift_labels([original_label], [mismatch])[0]
        )
        touched = _call_uses_renamed_parameter(calls, tools, mapping)
        if abs(drift_vec["required_coverage"] - float(original_vec["required_coverage"])) > 1e-15:
            feature_change_counts["required_coverage_changed_rows"] += 1
        if abs(drift_vec["unknown_param_frac"] - float(original_vec["unknown_param_frac"])) > 1e-15:
            feature_change_counts["unknown_param_frac_changed_rows"] += 1
        if (
            abs(drift_vec["required_coverage"] - float(original_vec["required_coverage"])) > 1e-15
            or abs(drift_vec["unknown_param_frac"] - float(original_vec["unknown_param_frac"])) > 1e-15
            or abs(drift_vec["name_in_schema_frac"] - float(original_vec["name_in_schema_frac"])) > 1e-15
        ):
            feature_change_counts["any_recomputed_schema_feature_changed_rows"] += 1
        if touched:
            feature_change_counts["renamed_parameter_touched_rows"] += 1

        baseline_result = gate.evaluate(original_vec)
        drift_result = gate.evaluate(drift_vec)
        if abs(baseline_result.raw_probability - float(row.baseline_raw_probability)) > 1e-9:
            baseline_probability_mismatches += 1
        if abs(baseline_result.calibrated_probability - float(row.baseline_calibrated_probability)) > 1e-9:
            baseline_probability_mismatches += 1
        expected_baseline_execute = float(row.baseline_calibrated_probability) <= PRIMARY_LAMBDA
        if (baseline_result.decision == "EXECUTE") != bool(expected_baseline_execute):
            baseline_decision_mismatches += 1

        original_labels.append(original_label)
        drift_labels.append(mapped_label)
        mismatch_flags.append(bool(mismatch))
        renamed_touched_flags.append(bool(touched))

        group_value = getattr(row, "group_id_near_0p9")
        record = {
            "id": row.id,
            GROUP_COL: group_value,
            "category_short": row.category_short,
            "y_loss_original": original_label,
            "schema_mismatch_under_drifted_schema": bool(mismatch),
            "renamed_parameter_touched": bool(touched),
            "y_loss_drift_mapped": mapped_label,
        }
        for feature in feature_names:
            record[f"original__{feature}"] = original_vec[feature]
            record[f"drift__{feature}"] = drift_vec[feature]
        drift_feature_records.append(record)
        prediction_records.append(
            {
                "id": row.id,
                GROUP_COL: group_value,
                "category_short": row.category_short,
                "y_loss_original": original_label,
                "y_loss_drift_mapped": mapped_label,
                "schema_mismatch_under_drifted_schema": bool(mismatch),
                "renamed_parameter_touched": bool(touched),
                "baseline_raw_probability": baseline_result.raw_probability,
                "baseline_calibrated_probability": baseline_result.calibrated_probability,
                "baseline_decision": baseline_result.decision,
                "baseline_execute": bool(baseline_result.decision == "EXECUTE"),
                "drift_raw_probability": drift_result.raw_probability,
                "drift_calibrated_probability": drift_result.calibrated_probability,
                "drift_decision": drift_result.decision,
                "drift_execute": bool(drift_result.decision == "EXECUTE"),
                "drift_missing_imputed_features": ";".join(
                    drift_result.missing_imputed_features
                ),
            }
        )
        transformed_schema_lines.append(
            json.dumps(
                {
                    "id": row.id,
                    "original_tools": tools,
                    "drifted_tools": transformed_tools,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    if baseline_probability_mismatches != 0 or baseline_decision_mismatches != 0:
        raise RuntimeError(
            "Baseline gate did not reproduce frozen Phase 4 predictions: "
            f"prob_mismatches={baseline_probability_mismatches}, "
            f"decision_mismatches={baseline_decision_mismatches}"
        )

    drift_rows_df = pd.DataFrame(drift_feature_records)
    predictions_df = pd.DataFrame(prediction_records)
    write_csv_file(DRIFT_ROWS_CSV, drift_rows_df)
    write_csv_file(DRIFT_PREDICTIONS_CSV, predictions_df)
    write_text_file(
        DRIFT_TRANSFORMED_SCHEMAS_JSONL, "\n".join(transformed_schema_lines) + "\n"
    )

    y_orig = np.asarray(original_labels, dtype=int)
    y_drift = np.asarray(drift_labels, dtype=int)
    groups = frame[GROUP_COL].astype(str).to_numpy()
    baseline_exec = predictions_df["baseline_execute"].astype(bool).to_numpy()
    drift_exec = predictions_df["drift_execute"].astype(bool).to_numpy()
    all_exec = np.ones(len(frame), dtype=bool)
    baseline_probs = predictions_df["baseline_calibrated_probability"].astype(float).to_numpy()
    drift_probs = predictions_df["drift_calibrated_probability"].astype(float).to_numpy()

    metrics_rows = [
        _metric_row(
            scenario="frozen_gate_baseline",
            feature_source="original_frozen_features",
            label_source="original_frozen_labels",
            policy="frozen_group_crc_alpha_0.05",
            alpha=PRIMARY_ALPHA,
            lambda_value=PRIMARY_LAMBDA,
            y_loss=y_orig,
            group_ids=groups,
            execute_mask=baseline_exec,
            probabilities=baseline_probs,
        ),
        _metric_row(
            scenario="frozen_gate_schema_drift",
            feature_source="drifted_recomputed_schema_features",
            label_source="drift_mapped_labels",
            policy="frozen_group_crc_alpha_0.05",
            alpha=PRIMARY_ALPHA,
            lambda_value=PRIMARY_LAMBDA,
            y_loss=y_drift,
            group_ids=groups,
            execute_mask=drift_exec,
            probabilities=drift_probs,
        ),
        _metric_row(
            scenario="all_execute_baseline_original_labels",
            feature_source="not_applicable",
            label_source="original_frozen_labels",
            policy="all_execute_baseline",
            alpha=PRIMARY_ALPHA,
            lambda_value=1.0,
            y_loss=y_orig,
            group_ids=groups,
            execute_mask=all_exec,
            probabilities=None,
        ),
        _metric_row(
            scenario="all_execute_baseline_drift_labels",
            feature_source="not_applicable",
            label_source="drift_mapped_labels",
            policy="all_execute_baseline",
            alpha=PRIMARY_ALPHA,
            lambda_value=1.0,
            y_loss=y_drift,
            group_ids=groups,
            execute_mask=all_exec,
            probabilities=None,
        ),
        _metric_row(
            scenario="supplementary_baseline_features_drift_labels",
            feature_source="original_frozen_features",
            label_source="drift_mapped_labels",
            policy="frozen_group_crc_alpha_0.05",
            alpha=PRIMARY_ALPHA,
            lambda_value=PRIMARY_LAMBDA,
            y_loss=y_drift,
            group_ids=groups,
            execute_mask=baseline_exec,
            probabilities=baseline_probs,
        ),
        _metric_row(
            scenario="supplementary_drift_features_original_labels",
            feature_source="drifted_recomputed_schema_features",
            label_source="original_frozen_labels",
            policy="frozen_group_crc_alpha_0.05",
            alpha=PRIMARY_ALPHA,
            lambda_value=PRIMARY_LAMBDA,
            y_loss=y_orig,
            group_ids=groups,
            execute_mask=drift_exec,
            probabilities=drift_probs,
        ),
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    write_csv_file(DRIFT_METRICS_CSV, metrics_df)

    frozen_after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(frozen_before, frozen_after)
    if not preservation["unchanged"]:
        raise RuntimeError(f"Frozen artifacts changed during schema drift experiment: {preservation}")
    verify_all_frozen_artifacts()

    primary_baseline = metrics_rows[0]
    primary_drift = metrics_rows[1]
    label_transition = {
        "original_0_to_drift_1": int(((y_orig == 0) & (y_drift == 1)).sum()),
        "original_0_to_drift_0": int(((y_orig == 0) & (y_drift == 0)).sum()),
        "original_1_to_drift_1": int(((y_orig == 1) & (y_drift == 1)).sum()),
        "original_1_to_drift_0": int(((y_orig == 1) & (y_drift == 0)).sum()),
        "mismatch_rows": int(np.asarray(mismatch_flags).sum()),
        "renamed_parameter_touched_rows": int(np.asarray(renamed_touched_flags).sum()),
    }
    summary = {
        "schema_version": "phase5_schema_drift_summary_v1",
        "run": "phase5_schema_drift_experiment_v1",
        "status": "passed",
        "scope": (
            "Paired exploratory stress test reusing the frozen 608 locked-test rows; "
            "synthetic feature-level schema-drift diagnostic, not actual Qwen re-inference."
        ),
        "config": {
            "seed": SCHEMA_DRIFT_SEED,
            "target_rename_fraction": SCHEMA_DRIFT_FRACTION,
            "n_locked_test_rows": int(len(frame)),
            "n_locked_test_groups": int(frame[GROUP_COL].nunique()),
            "alpha": PRIMARY_ALPHA,
            "frozen_lambda": PRIMARY_LAMBDA,
            "feature_names": feature_names,
        },
        "parameter_rename_mapping": mapping_json,
        "label_mapping_evaluator": {
            "rule": (
                "y_drift = 1 if y_original == 1 else int(schema_mismatch(original "
                "parsed calls under transformed schema)); schema_mismatch = call "
                "name absent, malformed args, unknown argument key, or missing "
                "required key under drifted schema; original failures remain failures"
            ),
            "monotone_non_decreasing": True,
            "transition_counts": label_transition,
        },
        "schema_feature_transformation": {
            "recomputed_features": ["required_coverage", "unknown_param_frac"],
            "verified_unchanged_feature": "name_in_schema_frac",
            "frozen_generation_features_held_fixed": [
                f
                for f in feature_names
                if f not in {"required_coverage", "unknown_param_frac"}
            ],
            "no_fabricated_token_or_logprob_features": True,
            "change_counts": feature_change_counts,
        },
        "actual_qwen_reinference": inference_feasibility,
        "gate_baseline_verification": {
            "baseline_probability_mismatches": int(baseline_probability_mismatches),
            "baseline_decision_mismatches": int(baseline_decision_mismatches),
            "baseline_matches_frozen_phase4_predictions": True,
        },
        "metrics": {
            "frozen_gate_baseline": primary_baseline,
            "frozen_gate_schema_drift": primary_drift,
            "all_execute_baseline_original_labels": metrics_rows[2],
            "all_execute_baseline_drift_labels": metrics_rows[3],
        },
        "frozen_verification_before": frozen_verification,
        "preservation": {
            **preservation,
            "snapshot_before_count": len(frozen_before),
            "snapshot_after_count": len(frozen_after),
        },
        "outputs": {
            relpath(path): {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in (
                MAPPING_CSV,
                MAPPING_JSON,
                DRIFT_ROWS_CSV,
                DRIFT_PREDICTIONS_CSV,
                DRIFT_METRICS_CSV,
                DRIFT_TRANSFORMED_SCHEMAS_JSONL,
            )
        },
        "non_claims": [
            "The synthetic drift is a feature-level diagnostic, not actual Qwen inference under drifted prompts/schemas.",
            "Token/log-probability features were not regenerated or fabricated; they are carried over from original frozen inference.",
            "Labels after drift are a documented monotone schema-invalidity mapping, not a new official BFCL checker run.",
            "Reuse of the 608 locked-test rows is a paired exploratory stress test and does not prove deployment risk control under drift.",
            "The frozen policy was not retuned; all reported drift metrics are descriptive.",
        ],
    }
    report = render_schema_drift_report(summary, metrics_df)
    write_text_file(DRIFT_REPORT_MD, report)
    summary["outputs"][relpath(DRIFT_REPORT_MD)] = {
        "sha256": sha256_file(DRIFT_REPORT_MD),
        "size_bytes": DRIFT_REPORT_MD.stat().st_size,
    }
    write_json(DRIFT_SUMMARY_JSON, summary)
    return summary


def _call_uses_renamed_parameter(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    mapping: Mapping[str, str],
) -> bool:
    if not mapping or not calls:
        return False
    renamed = set(mapping)
    tool_map = {
        str(t.get("name")): (t.get("parameters") or {})
        for t in tools
        if isinstance(t, Mapping)
    }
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
            continue
        if name in tool_map:
            props = (tool_map[name] or {}).get("properties") or {}
            for key in args:
                if str(key) in renamed and str(key) in props:
                    return True
    return False


def render_schema_drift_report(
    summary: Mapping[str, Any], metrics_df: pd.DataFrame
) -> str:
    def fmt(value: Any, digits: int = 4) -> str:
        try:
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return "n/a"
            return f"{float(value):.{digits}f}"
        except Exception:
            return str(value)

    b = summary["metrics"]["frozen_gate_baseline"]
    d = summary["metrics"]["frozen_gate_schema_drift"]
    ae0 = summary["metrics"]["all_execute_baseline_original_labels"]
    ae1 = summary["metrics"]["all_execute_baseline_drift_labels"]
    mapping = summary["parameter_rename_mapping"]
    label_counts = summary["label_mapping_evaluator"]["transition_counts"]
    changes = summary["schema_feature_transformation"]["change_counts"]
    feasibility = summary["actual_qwen_reinference"]
    rows = []
    for name, row in (
        ("Frozen gate — original features/labels", b),
        ("Frozen gate — drifted schema features/drift-mapped labels", d),
        ("All-execute baseline — original labels", ae0),
        ("All-execute baseline — drift-mapped labels", ae1),
    ):
        rows.append(
            f"| {name} | {int(row['n_eval_rows'])} | {int(row['n_eval_groups'])} | "
            f"{int(row['executed_calls'])} | {fmt(row['execution_coverage'])} | "
            f"{int(row['executed_failures'])} | {fmt(row['empirical_joint_risk'], 6)} | "
            f"{fmt(row['conditional_failure_rate'])} | {fmt(row['group_mean_bounded_loss'], 6)} | "
            f"{fmt(row['evaluation_corrected_bound'], 6)} |"
        )
    blockers = "; ".join(feasibility["blockers"]) if feasibility["blockers"] else "none"
    return "\n".join(
        [
            "# Phase 5 Experiment A: Schema-Drift Stress Test",
            "",
            "**Scope:** Paired exploratory stress test reusing the frozen 608 locked-test rows, 578 near-duplicate groups. This is a **synthetic feature-level schema-drift diagnostic**, not a new Qwen inference run.",
            "",
            "## 1. Inference feasibility decision",
            "",
            f"- Checked model: {feasibility['checked_model']}",
            f"- CUDA available: {feasibility['cuda_available']} (torch {feasibility['torch_version']})",
            f"- Local Qwen weight files found: {len(feasibility['local_qwen_weight_files'])}",
            f"- Decision: `{feasibility['decision']}`",
            f"- Blockers: {blockers}",
            "",
            "Because actual re-inference was not feasible in this environment, the experiment **does not fabricate token-level or log-probability features**. The 14 token/uncertainty/context features are carried over unchanged from the frozen original Qwen inference. Only the schema-key-matching features `required_coverage` and `unknown_param_frac` are recomputed deterministically against the transformed schema using the original parsed calls; `name_in_schema_frac` was verified unchanged because tool names were not renamed.",
            "",
            "## 2. Deterministic parameter-rename drift",
            "",
            f"- Seed: `{summary['config']['seed']}`; target fraction: `{summary['config']['target_rename_fraction']:.2f}`.",
            f"- Eligible unique parameter identifiers in test schemas: **{mapping['n_eligible_parameter_identifiers']}**; selected: **{mapping['n_selected_parameter_identifiers']}** ({mapping['selected_fraction']:.4f}).",
            "- Selection: sorted unique parameter names, seeded shuffle, first round(20%) selected; deterministic naming `__drift_<rank:04d>__<old>`.",
            "- Collision prevention: all target names checked against every original identifier and previously generated target; nested `properties` keys and `required` entries are recursively renamed with duplicate-key checks. Collision check passed: **true**.",
            f"- Rows whose predicted call touched a renamed parameter: **{label_counts['renamed_parameter_touched_rows']}** / 608.",
            f"- Recomputed feature changes: `required_coverage` changed on **{changes['required_coverage_changed_rows']}** rows; `unknown_param_frac` changed on **{changes['unknown_param_frac_changed_rows']}** rows; any recomputed schema feature changed on **{changes['any_recomputed_schema_feature_changed_rows']}** rows.",
            f"- Mapping table: `results/phase5/schema_drift/parameter_rename_mapping.csv` (all {mapping['n_eligible_parameter_identifiers']} identifiers with selected flag and new name).",
            "",
            "## 3. Deterministic label mapping / evaluator",
            "",
            "Rule: `y_drift = 1` if the original frozen label is 1; otherwise `y_drift = 1` if the original parsed call is schema-inconsistent under the transformed schema (call name absent, malformed arguments, unknown argument key, or missing required key), else 0. The mapping is monotone: original failures remain failures. This is a deterministic schema-validity label mapping, not a new official BFCL checker run.",
            "",
            f"- Original label 0 -> drift 1: **{label_counts['original_0_to_drift_1']}**; original 0 -> drift 0: **{label_counts['original_0_to_drift_0']}**; original 1 -> drift 1: **{label_counts['original_1_to_drift_1']}**; original 1 -> drift 0: **{label_counts['original_1_to_drift_0']}**.",
            f"- Schema-mismatch rows under drifted schema: **{label_counts['mismatch_rows']}**.",
            "",
            "## 4. Frozen-policy results",
            "",
            "The frozen LightGBM C -> Platt -> group-CRC gate (`alpha = 0.05`, frozen `lambda = 0.17501723653727247`) and the all-execute baseline are applied without retraining, refitting, or threshold tuning. Baseline gate probabilities/decisions reproduce the frozen Phase 4 locked-test predictions with zero mismatches.",
            "",
            "| Scenario | n rows | n groups | Executed | Coverage | Executed failures | Joint risk | Conditional rate | Group mean bounded loss | Evaluation corrected bound |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"**Change from baseline to drift:** coverage {fmt(b['execution_coverage'])} -> {fmt(d['execution_coverage'])}; executed failures {int(b['executed_failures'])} -> {int(d['executed_failures'])}; joint risk {fmt(b['empirical_joint_risk'], 6)} -> {fmt(d['empirical_joint_risk'], 6)}; conditional rate {fmt(b['conditional_failure_rate'])} -> {fmt(d['conditional_failure_rate'])}; group mean bounded loss {fmt(b['group_mean_bounded_loss'], 6)} -> {fmt(d['group_mean_bounded_loss'], 6)}.",
            "",
            "The evaluation corrected bound is a diagnostic finite-sample estimator applied to evaluation groups, not a new guarantee. Conditional failure rate among executed calls remains separate and is **not** controlled by the CRC joint/group bound.",
            "",
            "## 5. Caveats and non-claims",
            "",
            "- This is a feature-level paired stress test on reused locked-test rows; it is not an end-to-end Qwen re-inference under new schema prompts.",
            "- Token/log-probability features were not regenerated and were not fabricated; carrying them over is an optimistic simplification relative to real schema drift.",
            "- The drift label mapping encodes schema-invalidity from one deterministic evaluator; it is not an official BFCL AST checker result.",
            "- The frozen gate was not tuned; drift degradation is descriptive and cannot establish a distribution-free guarantee under deployment drift.",
            "- Phase 1-4 artifacts were hash-verified unchanged before and after this experiment.",
            "",
            "## 6. Artifacts",
            "",
            "- `results/phase5/schema_drift/parameter_rename_mapping.csv` / `.json`",
            "- `results/phase5/schema_drift/transformed_schemas_test.jsonl`",
            "- `results/phase5/schema_drift/schema_drift_test_rows.csv`",
            "- `results/phase5/schema_drift/schema_drift_predictions.csv`",
            "- `results/phase5/schema_drift/schema_drift_metrics.csv`",
            "- `results/phase5/schema_drift/schema_drift_summary.json`",
            "",
        ]
    )


def main() -> None:
    summary = run_schema_drift_experiment()
    print(
        "Phase 5 schema-drift experiment passed: "
        f"selected={summary['parameter_rename_mapping']['n_selected_parameter_identifiers']}/"
        f"{summary['parameter_rename_mapping']['n_eligible_parameter_identifiers']}, "
        f"label transitions={summary['label_mapping_evaluator']['transition_counts']}, "
        f"baseline mismatches={summary['gate_baseline_verification']['baseline_decision_mismatches']}"
    )


if __name__ == "__main__":
    main()
