"""Phase 5 schema-drift experiment tests."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import run_schema_drift_experiment as rsd  # noqa: E402
from phase5_common import (  # noqa: E402
    FEATURES_18,
    GROUP_COL,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    SCHEMA_DRIFT_FRACTION,
    SCHEMA_DRIFT_SEED,
    compute_schema_features,
    load_test_frame_for_phase5,
)


def test_01_parameter_rename_mapping_is_deterministic_and_collision_free() -> None:
    identifiers = [f"param_{i:02d}" for i in range(20)]
    m1, s1 = rsd.build_collision_free_renames(
        identifiers, fraction=0.20, seed=SCHEMA_DRIFT_SEED
    )
    m2, s2 = rsd.build_collision_free_renames(
        identifiers, fraction=0.20, seed=SCHEMA_DRIFT_SEED
    )
    assert m1 == m2 and s1 == s2
    assert len(s1) == 4 == len(m1)
    assert set(m1) == set(s1)
    assert len(set(m1.values())) == len(m1)
    assert set(m1.values()).isdisjoint(set(identifiers))
    assert s1 == sorted(s1)

    # Force a target-name collision by reserving the natural first target.
    collision_reserved = set(identifiers) | {"__drift_0000__param_00"}
    m3, s3 = rsd.build_collision_free_renames(
        identifiers,
        fraction=0.20,
        seed=SCHEMA_DRIFT_SEED,
        existing_identifiers=collision_reserved | {"__drift_0000__param_01"},
    )
    assert len(set(m3.values())) == len(m3)
    assert set(m3.values()).isdisjoint(collision_reserved)
    assert s3 == s1


def test_02_schema_transformation_recursively_renames_properties_and_required() -> None:
    tools = [
        {
            "name": "search",
            "description": "Search API",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer"},
                            "nested": {"type": "string"},
                        },
                        "required": ["limit"],
                    },
                },
                "required": ["query", "filters"],
            },
        },
        {"name": "other", "parameters": {"type": "object", "properties": {"keep": {"type": "string"}}}},
    ]
    original = copy.deepcopy(tools)
    mapping = {"query": "__drift_0000__query", "limit": "__drift_0001__limit"}
    transformed = rsd.transform_tools_schema(tools, mapping)
    assert tools == original  # input is not mutated
    search = transformed[0]
    assert search["name"] == "search" and search["description"] == "Search API"
    props = search["parameters"]["properties"]
    assert "__drift_0000__query" in props and "query" not in props
    nested = props["filters"]["properties"]
    assert "__drift_0001__limit" in nested and "limit" not in nested
    assert "nested" in nested
    assert search["parameters"]["required"] == ["__drift_0000__query", "filters"]
    assert props["filters"]["required"] == ["__drift_0001__limit"]
    # A property not in mapping remains unchanged in another tool.
    assert "keep" in transformed[1]["parameters"]["properties"]

    # A non-injective mapping onto an existing property must fail, not overwrite.
    with pytest.raises(ValueError):
        rsd.transform_schema_node(
            {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}},
            {"a": "b"},
        )
    with pytest.raises(ValueError):
        rsd.transform_schema_node(
            {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}},
            {"a": "x", "b": "x"},
        )


def test_03_call_validator_and_monotone_label_mapping() -> None:
    tools = [
        {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["q"],
            },
        }
    ]
    assert rsd.validate_call_against_schema({"name": "search", "arguments": {"q": "x"}}, tools)
    assert not rsd.validate_call_against_schema(
        {"name": "search", "arguments": {"q": "x", "bad": 1}}, tools
    )
    assert not rsd.validate_call_against_schema(
        {"name": "search", "arguments": {"limit": 1}}, tools
    )
    assert not rsd.validate_call_against_schema({"name": "missing", "arguments": {}}, tools)
    assert not rsd.validate_call_against_schema(
        {"name": "search", "arguments": "{not json"}, tools
    )
    assert rsd.schema_mismatch_under_schema([], tools) is False
    assert rsd.schema_mismatch_under_schema(
        [{"name": "search", "arguments": {"q": "x"}}, {"name": "bad", "arguments": {}}],
        tools,
    )

    mapped = rsd.map_drift_labels(
        [0, 0, 1, 1],
        [False, True, False, True],
    )
    assert mapped.tolist() == [0, 1, 1, 1]
    # Original failures can never transition to non-failure.
    assert rsd.map_drift_labels([1], [False]).tolist() == [1]
    assert rsd.map_drift_labels([1], [True]).tolist() == [1]
    with pytest.raises(ValueError):
        rsd.map_drift_labels([0, 1], [False])


def test_04_schema_feature_recomputation_matches_frozen_baseline() -> None:
    frame = load_test_frame_for_phase5()
    assert len(frame) == 608
    max_diffs = {
        "name_in_schema_frac": 0.0,
        "required_coverage": 0.0,
        "unknown_param_frac": 0.0,
    }
    for row in frame.itertuples(index=False):
        tools, calls = rsd.parse_tools_and_calls(row.tools_json, row.parsed_calls_json)
        got = compute_schema_features(calls, tools)
        for key in max_diffs:
            max_diffs[key] = max(max_diffs[key], abs(got[key] - float(getattr(row, key))))
    assert max_diffs["name_in_schema_frac"] <= 1e-15
    assert max_diffs["required_coverage"] <= 1e-15
    assert max_diffs["unknown_param_frac"] <= 1e-12


def test_05_schema_drift_outputs_and_frozen_baseline_reproduction() -> None:
    summary = json.loads(rsd.DRIFT_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["actual_qwen_reinference"]["actual_reinference_feasible"] is False
    assert summary["actual_qwen_reinference"]["decision"] == "synthetic_feature_level_diagnostic_only"
    assert summary["schema_feature_transformation"]["no_fabricated_token_or_logprob_features"] is True
    assert summary["gate_baseline_verification"]["baseline_probability_mismatches"] == 0
    assert summary["gate_baseline_verification"]["baseline_decision_mismatches"] == 0
    assert summary["preservation"]["unchanged"] is True
    assert summary["preservation"]["n_files_checked"] == 119
    cfg = summary["config"]
    assert cfg["seed"] == SCHEMA_DRIFT_SEED
    assert cfg["target_rename_fraction"] == SCHEMA_DRIFT_FRACTION
    assert cfg["alpha"] == PRIMARY_ALPHA
    assert cfg["frozen_lambda"] == PRIMARY_LAMBDA

    mapping = summary["parameter_rename_mapping"]
    assert mapping["collision_check_passed"] is True
    assert mapping["n_eligible_parameter_identifiers"] == 997
    assert mapping["n_selected_parameter_identifiers"] == 199
    assert abs(mapping["selected_fraction"] - 199 / 997) < 1e-12
    mapping_df = pd.read_csv(rsd.MAPPING_CSV)
    assert len(mapping_df) == 997
    assert int(mapping_df["selected_for_rename"].astype(bool).sum()) == 199
    selected = mapping_df[mapping_df["selected_for_rename"].astype(bool)]
    assert selected["drifted_parameter_identifier"].nunique() == 199
    assert set(selected["drifted_parameter_identifier"]).isdisjoint(
        set(mapping_df["parameter_identifier"])
    )

    predictions = pd.read_csv(rsd.DRIFT_PREDICTIONS_CSV, float_precision="round_trip")
    assert len(predictions) == 608
    assert predictions["id"].is_unique
    assert set(predictions["baseline_decision"]) <= {"EXECUTE", "ABSTAIN"}
    assert predictions["baseline_decision"].isin(["EXECUTE", "ABSTAIN"]).all()
    assert (predictions["baseline_decision"].eq("EXECUTE") == predictions["baseline_execute"]).all()
    assert (predictions["drift_decision"].eq("EXECUTE") == predictions["drift_execute"]).all()
    assert (predictions["y_loss_original"].eq(1) <= predictions["y_loss_drift_mapped"].eq(1)).all()

    rows = pd.read_csv(rsd.DRIFT_ROWS_CSV, float_precision="round_trip")
    assert len(rows) == 608
    # Only required_coverage and unknown_param_frac may change; all other 16 features exact.
    for feature in FEATURES_18:
        if feature in {"required_coverage", "unknown_param_frac"}:
            continue
        assert np.allclose(
            rows[f"original__{feature}"].to_numpy(dtype=float),
            rows[f"drift__{feature}"].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        ), feature
    changed = rows["original__required_coverage"] != rows["drift__required_coverage"]
    changed_unknown = rows["original__unknown_param_frac"] != rows["drift__unknown_param_frac"]
    assert int(changed.sum()) == summary["schema_feature_transformation"]["change_counts"][
        "required_coverage_changed_rows"
    ]
    assert int(changed_unknown.sum()) == summary["schema_feature_transformation"]["change_counts"][
        "unknown_param_frac_changed_rows"
    ]


def test_06_schema_drift_metrics_and_label_transitions() -> None:
    metrics = pd.read_csv(rsd.DRIFT_METRICS_CSV, float_precision="round_trip").set_index(
        "scenario"
    )
    b = metrics.loc["frozen_gate_baseline"]
    d = metrics.loc["frozen_gate_schema_drift"]
    ae0 = metrics.loc["all_execute_baseline_original_labels"]
    ae1 = metrics.loc["all_execute_baseline_drift_labels"]
    assert int(b["executed_calls"]) == 350 and int(b["executed_failures"]) == 24
    assert int(b["n_eval_groups"]) == 578 and int(b["n_eval_rows"]) == 608
    assert abs(float(b["execution_coverage"]) - 350 / 608) < 1e-15
    assert abs(float(b["empirical_joint_risk"]) - 24 / 608) < 1e-15
    assert abs(float(b["conditional_failure_rate"]) - 24 / 350) < 1e-15
    assert int(d["executed_calls"]) == 235 and int(d["executed_failures"]) == 37
    assert abs(float(d["execution_coverage"]) - 235 / 608) < 1e-15
    assert abs(float(d["empirical_joint_risk"]) - 37 / 608) < 1e-15
    assert abs(float(d["conditional_failure_rate"]) - 37 / 235) < 1e-15
    assert bool(d["group_realized_risk_violation"]) is True
    assert bool(d["evaluation_bound_violation"]) is True
    assert int(ae0["executed_calls"]) == 608 and int(ae0["executed_failures"]) == 148
    assert int(ae1["executed_calls"]) == 608 and int(ae1["executed_failures"]) == 346
    for frame in (b, d, ae0, ae1):
        assert 0.0 <= float(frame["execution_coverage"]) <= 1.0
        assert 0.0 <= float(frame["empirical_joint_risk"]) <= 1.0
        assert 0.0 <= float(frame["group_mean_bounded_loss"]) <= 1.0
        assert 0.0 <= float(frame["evaluation_corrected_bound"]) <= 1.0
        assert int(frame["n_eval_rows"]) == 608

    transitions = json.loads(rsd.DRIFT_SUMMARY_JSON.read_text(encoding="utf-8"))[
        "label_mapping_evaluator"
    ]["transition_counts"]
    assert transitions == {
        "original_0_to_drift_1": 198,
        "original_0_to_drift_0": 262,
        "original_1_to_drift_1": 148,
        "original_1_to_drift_0": 0,
        "mismatch_rows": 282,
        "renamed_parameter_touched_rows": 275,
    }
    report = rsd.DRIFT_REPORT_MD.read_text(encoding="utf-8")
    assert "synthetic feature-level schema-drift diagnostic" in report
    assert "does not fabricate" in report.lower()
    assert "Phase 1-4 artifacts were hash-verified unchanged" in report


def test_07_schema_drift_experiment_is_reproducible() -> None:
    before = {
        path: path.read_bytes()
        for path in (
            rsd.MAPPING_CSV,
            rsd.MAPPING_JSON,
            rsd.DRIFT_ROWS_CSV,
            rsd.DRIFT_PREDICTIONS_CSV,
            rsd.DRIFT_METRICS_CSV,
            rsd.DRIFT_TRANSFORMED_SCHEMAS_JSONL,
        )
    }
    summary = rsd.run_schema_drift_experiment()
    assert summary["status"] == "passed"
    assert summary["preservation"]["unchanged"] is True
    for path, content in before.items():
        assert path.read_bytes() == content, path
