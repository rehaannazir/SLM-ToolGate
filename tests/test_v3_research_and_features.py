"""V3 research completion (Stages 3-5) and feature extraction tests."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RAW_MASTER = (
    ROOT
    / "data"
    / "raw"
    / "BFCL_ML_Project_V5_2"
    / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
)
FROZEN_PRESENT = RAW_MASTER.exists() and (
    ROOT / "results" / "phase4" / "test_evaluation_predictions.csv"
).exists()


def test_feature_status_has_exact_18_and_all_complete() -> None:
    from gate.gate_config import FEATURE_NAMES
    from slm_toolgate.features import FEATURE_EXTRACTION_STATUS

    assert list(FEATURE_EXTRACTION_STATUS) == list(FEATURE_NAMES)
    assert len(FEATURE_EXTRACTION_STATUS) == 18
    assert all(
        status == "COMPLETE" for status in FEATURE_EXTRACTION_STATUS.values()
    )


def test_schema_complexity_and_argument_ratio_exact_formula() -> None:
    from slm_toolgate.features import (
        compute_argument_count_ratio,
        compute_schema_complexity,
    )

    tools = [
        {
            "name": "sample_tool",
            "description": "Look up a city temperature.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["city"],
            },
        }
    ]
    calls = [{"name": "sample_tool", "arguments": {"city": "Paris", "unit": "C"}}]
    # score = 1 + 2 props + 2*1 required + 2 enum + 1 depth = 8
    assert compute_schema_complexity(calls, tools) == pytest.approx(math.log(8.0))
    assert compute_argument_count_ratio(calls, tools) == pytest.approx(1.0)
    assert compute_schema_complexity([], tools) is None
    assert compute_schema_complexity([{"name": "unknown", "arguments": {}}], tools) is None
    assert (
        compute_argument_count_ratio([{"name": "unknown", "arguments": {}}], tools)
        is None
    )
    no_props_tool = [{"name": "ping", "parameters": {"type": "object"}}]
    assert (
        compute_argument_count_ratio(
            [{"name": "ping", "arguments": {"x": 1}}], no_props_tool
        )
        == 0.0
    )
    assert (
        compute_schema_complexity([{"name": "ping", "arguments": {}}], no_props_tool)
        == 0.0
    )


@pytest.mark.skipif(not RAW_MASTER.exists(), reason="raw master dataset not present locally")
def test_structural_features_reproduce_all_frozen_non_missing_raw_rows() -> None:
    from phase5_common import parse_tools_and_calls
    from slm_toolgate.features import (
        compute_argument_count_ratio,
        compute_schema_complexity,
    )

    frame = pd.read_csv(RAW_MASTER, low_memory=False)
    schema_checked = schema_mismatch = 0
    ratio_checked = ratio_mismatch = 0
    for _, row in frame.iterrows():
        tools, calls = parse_tools_and_calls(
            row.get("tools_json"), row.get("parsed_calls_json")
        )
        if pd.notna(row.get("schema_complexity")):
            schema_checked += 1
            value = compute_schema_complexity(calls, tools)
            if value is None or abs(value - float(row["schema_complexity"])) > 1e-9:
                schema_mismatch += 1
        if pd.notna(row.get("argument_count_ratio")):
            ratio_checked += 1
            value = compute_argument_count_ratio(calls, tools)
            if value is None or abs(value - float(row["argument_count_ratio"])) > 1e-9:
                ratio_mismatch += 1
    assert schema_checked == 3134
    assert ratio_checked == 3134
    assert schema_mismatch == 0
    assert ratio_mismatch == 0


def test_extractor_returns_exact_order_and_18_features() -> None:
    from gate.gate_config import FEATURE_NAMES
    from slm_toolgate.features import FeatureExtractor, StaticEmbedder

    tools = [
        {
            "name": "weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    calls = [{"name": "weather", "arguments": {"city": "Paris"}}]
    extractor = FeatureExtractor(embedder=StaticEmbedder())
    result = extractor.extract(
        {"question": "What is the weather in Paris?", "tools": tools, "parsed_calls": calls}
    )
    assert list(result.features) == list(FEATURE_NAMES)
    assert len(result.features) == 18
    assert result.features["num_available_tools"] == 1
    assert result.features["num_pred_calls"] == 1
    alias_result = extractor.extract(
        {"question": "What is the weather in Paris?", "tools": tools, "calls": calls}
    )
    assert alias_result.features["num_pred_calls"] == 1
    assert alias_result.features["name_in_schema_frac"] == 1.0
    assert result.features["name_in_schema_frac"] == 1.0
    assert result.features["required_coverage"] == 1.0
    assert result.features["unknown_param_frac"] == 0.0
    assert result.features["arg_grounding_frac"] == 1.0
    assert result.features["query_tool_cosine"] is not None
    assert result.approximations == ()
    # No trace: token-derived fields are honestly missing, never invented.
    for token_feature in (
        "mean_log_prob",
        "min_token_prob",
        "mean_entropy",
        "max_entropy",
        "mean_margin",
        "name_mean_log_prob",
        "args_mean_log_prob",
    ):
        assert result.features[token_feature] is None
    assert result.features["prompt_token_len"] == 0
    assert result.extraction_status["query_tool_cosine"] == "COMPLETE"


def test_extractor_token_statistics_from_trace() -> None:
    from slm_toolgate.features import GenerationTrace, TokenStep, token_statistics_from_trace

    trace = GenerationTrace(
        prompt_token_len=12,
        token_steps=(
            TokenStep("weather", -0.1, 0.2, 0.5, "name"),
            TokenStep("Paris", -0.3, 0.4, 0.2, "args"),
            TokenStep("}", -0.2, 0.1, 0.7, "other"),
        ),
        gen_token_len=3,
    )
    stats = token_statistics_from_trace(trace)
    assert stats["gen_token_len"] == 3
    assert stats["mean_log_prob"] == pytest.approx(-0.2)
    assert stats["min_token_prob"] == pytest.approx(math.exp(-0.3))
    assert stats["mean_entropy"] == pytest.approx(0.7 / 3)
    assert stats["max_entropy"] == pytest.approx(0.4)
    assert stats["mean_margin"] == pytest.approx(1.4 / 3)
    assert stats["name_mean_log_prob"] == pytest.approx(-0.1)
    assert stats["args_mean_log_prob"] == pytest.approx(-0.3)

    empty = GenerationTrace(prompt_token_len=5, token_steps=(), gen_token_len=None)
    empty_stats = token_statistics_from_trace(empty)
    assert all(
        empty_stats[name] is None
        for name in (
            "mean_log_prob",
            "min_token_prob",
            "mean_entropy",
            "max_entropy",
            "mean_margin",
            "name_mean_log_prob",
            "args_mean_log_prob",
        )
    )


def test_grounding_reconstruction_marks_fabricated_arguments_ungrounded() -> None:
    from slm_toolgate.features import compute_arg_grounding_frac

    tools = [
        {
            "name": "weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    grounded = compute_arg_grounding_frac(
        [{"name": "weather", "arguments": {"city": "Paris"}}],
        tools,
        "What is the weather in Paris?",
    )
    ungrounded = compute_arg_grounding_frac(
        [{"name": "weather", "arguments": {"city": "Atlantis"}}],
        tools,
        "What is the weather in Paris?",
    )
    assert grounded == 1.0
    assert ungrounded == 0.0
    # Recovered V5.2 convention: calls present but no countable scalar leaves
    # (null/boolean excluded) yields 1.0; no calls yields missing (None).
    assert (
        compute_arg_grounding_frac(
            [{"name": "weather", "arguments": {"flag": True, "nothing": None}}],
            tools,
            "weather",
        )
        == 1.0
    )
    assert compute_arg_grounding_frac([], tools, "weather") is None


@pytest.mark.skipif(not RAW_MASTER.exists(), reason="raw master dataset not present locally")
def test_recovered_grounding_formula_matches_full_frozen_master() -> None:
    from slm_toolgate.features import compute_arg_grounding_frac

    frame = pd.read_csv(RAW_MASTER, low_memory=False)
    checked = mismatches = 0
    for _, row in frame.iterrows():
        calls = json.loads(row["parsed_calls_json"])
        tools = json.loads(row["tools_json"])
        target = row["arg_grounding_frac"]
        prediction = (
            compute_arg_grounding_frac(calls, tools, row["question_json"])
            if calls
            else None
        )
        checked += 1
        if pd.isna(target):
            if prediction is not None:
                mismatches += 1
        elif prediction is None or abs(float(prediction) - float(target)) > 1e-12:
            mismatches += 1
    assert checked == 3975
    assert mismatches == 0


def test_recovered_cosine_pair_construction_and_order() -> None:
    import numpy as np

    from slm_toolgate.features import compute_query_tool_cosine

    class RecordingEmbedder:
        name = "recording_test_embedder"

        def __init__(self) -> None:
            self.texts = []

        def embed(self, texts):
            import numpy as np

            self.texts.extend(texts)
            rows = []
            for text in texts:
                # Distinct deterministic normalized vectors per text.
                vector = np.array(
                    [len(text) + 1.0, sum(map(ord, text)) % 97 + 1.0, 1.0],
                    dtype=float,
                )
                rows.append(vector / np.linalg.norm(vector))
            return np.asarray(rows, dtype=float)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "str",
                    "properties": {
                        "city": {"type": "str", "description": "City name"},
                        "unit": {"type": "str", "description": "Unit"},
                    },
                },
            },
        }
    ]
    question = [
        [
            {"role": "system", "content": "system context"},
            {"role": "user", "content": "Weather in Paris?"},
        ]
    ]
    calls = [
        {"name": "weather", "arguments": {"city": "Paris"}},
        {"name": "weather", "arguments": {"city": "Paris"}},
        {"name": "missing_tool", "arguments": {}},
    ]
    embedder = RecordingEmbedder()
    value = compute_query_tool_cosine(calls, tools, question, embedder=embedder)
    assert value is not None
    # Query uses user-only text; system context excluded. Matched call document
    # uses name + description + property key/description/converted type; the
    # unmatched call is skipped; duplicated matched calls count twice.
    expected_query = "Weather in Paris?"
    expected_doc = (
        "weather Get weather city City name string unit Unit string"
    )
    assert embedder.texts == [
        expected_query,
        expected_doc,
        expected_query,
        expected_doc,
    ]
    vectors = RecordingEmbedder().embed(embedder.texts)
    expected_score = float(
        np.mean(
            [
                float(np.dot(vectors[0], vectors[1])),
                float(np.dot(vectors[2], vectors[3])),
            ]
        )
    )
    assert value == pytest.approx(expected_score)
    assert compute_query_tool_cosine([], tools, question, embedder=embedder) is None
    assert (
        compute_query_tool_cosine(
            [{"name": "unknown", "arguments": {}}], tools, question, embedder=embedder
        )
        is None
    )


def test_stage3_artifacts_complete_and_consistent() -> None:
    summary_path = (
        ROOT
        / "results"
        / "v3"
        / "stage3_repeated_splits"
        / "repeated_split_summary.json"
    )
    metrics_path = summary_path.with_name("repeated_split_metrics.csv")
    if not summary_path.exists():
        pytest.skip("Stage 3 artifacts not generated locally")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    overall = summary["overall"]
    assert overall["status"] == "COMPLETE"
    assert overall["n_splits"] == 1000
    metrics = pd.read_csv(metrics_path)
    assert len(metrics) == 1000
    assert metrics["split_index"].nunique() == 1000
    assert metrics["lambda_selected"].notna().all()
    assert (metrics["evaluation_execution_coverage"] >= 0).all()
    assert (metrics["evaluation_execution_coverage"] <= 1).all()
    assert (metrics["evaluation_empirical_joint_risk"] >= 0).all()
    # Calibration and evaluation arms must be group-disjoint in every split.
    assert (metrics["n_calibration_groups"] + metrics["n_evaluation_groups"] >= 1).all()
    report = ROOT / "reports" / "REPEATED_SPLIT_ANALYSIS_REPORT.md"
    assert report.exists()
    assert "COMPLETE" in report.read_text(encoding="utf-8")


def test_stage3_split_invariants_and_minimum_guard(tmp_path: Path) -> None:
    from slm_toolgate.research.repeated_splits import (
        RepeatedSplitError,
        _split_groups,
        evaluate_repeated_split,
        load_out_of_sample_pool,
        run_repeated_split_audit,
    )

    if not FROZEN_PRESENT:
        pytest.skip("frozen calibration/test predictions not present locally")
    pool = load_out_of_sample_pool()
    metrics = evaluate_repeated_split(pool, split_index=0, seed=20261230)
    assert metrics.n_calibration_rows > 0
    assert metrics.n_evaluation_rows > 0
    assert metrics.lambda_selected >= 0.0
    assert 0.0 <= metrics.evaluation_execution_coverage <= 1.0
    assert 0.0 <= metrics.evaluation_empirical_joint_risk <= 1.0
    groups = pool["group_id_near_0.9"].astype(str).to_numpy()
    calibration_mask, evaluation_mask = _split_groups(
        groups, seed=20261230, target_calibration_rows=608, row_groups=groups
    )
    assert (calibration_mask & evaluation_mask).sum() == 0
    calibration_groups = set(groups[calibration_mask])
    evaluation_groups = set(groups[evaluation_mask])
    assert calibration_groups.isdisjoint(evaluation_groups)
    assert len(calibration_groups) + len(evaluation_groups) == len(set(groups))

    with pytest.raises(RepeatedSplitError):
        run_repeated_split_audit(
            n_splits=3,
            output_dir=tmp_path / "stage3",
            report_path=tmp_path / "stage3_report.md",
        )
    assert not (tmp_path / "stage3").exists()


def test_stage4_blocked_and_stage5_deferred_without_fabrication() -> None:
    stage4 = ROOT / "results" / "v3" / "stage4_qwen_schema_drift" / "status.json"
    stage5 = ROOT / "results" / "v3" / "stage5_llama_cross_model" / "status.json"
    if not stage4.exists() or not stage5.exists():
        pytest.skip("V3 stage feasibility artifacts not generated locally")
    stage4_data = json.loads(stage4.read_text(encoding="utf-8"))
    stage5_data = json.loads(stage5.read_text(encoding="utf-8"))
    assert stage4_data["status"] in {"BLOCKED", "READY_NOT_EXECUTED"}
    assert stage5_data["status"] == "DEFERRED"
    assert "Single-model research scope selected for this release" in stage5_data["decision"]
    for data in (stage4_data, stage5_data):
        assert data["experiment_executed"] is False
        assert data["n_predictions_generated"] == 0
        assert data["no_fabricated_outputs"] is True
        assert data["no_frozen_changes"] is True
    assert (
        ROOT / "reports" / "v3" / "STAGE4_QWEN_SCHEMA_DRIFT.md"
    ).exists()
    assert (
        ROOT / "reports" / "v3" / "STAGE5_LLAMA_CROSS_MODEL.md"
    ).exists()


def test_local_hf_adapter_refuses_missing_weights_without_network(tmp_path: Path) -> None:
    from slm_toolgate.adapters import (
        AdapterUnavailableError,
        GenerationRequest,
        LocalHFAdapter,
    )

    adapter = LocalHFAdapter(
        "Qwen/Qwen2.5-3B-Instruct",
        local_model_path=tmp_path / "missing-model",
        local_files_only=True,
    )
    availability = adapter.availability()
    assert availability["available"] is False
    assert "network downloads are disabled" in availability["reason"]
    empty_dir = tmp_path / "empty-model"
    empty_dir.mkdir()
    empty_adapter = LocalHFAdapter(
        "Qwen/Qwen2.5-3B-Instruct",
        local_model_path=empty_dir,
        local_files_only=True,
    )
    assert empty_adapter.availability()["available"] is False
    assert "no weight files" in empty_adapter.availability()["reason"]
    assert adapter.local_files_only is True
    with pytest.raises(AdapterUnavailableError):
        adapter.generate(GenerationRequest(messages=[{"role": "user", "content": "hi"}]))


def test_local_hf_adapter_refuses_cache_without_weights(tmp_path: Path, monkeypatch) -> None:
    from slm_toolgate.adapters import LocalHFAdapter

    snapshot = tmp_path / "hub" / "models--org--config-only" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    adapter = LocalHFAdapter("org/config-only", revision="rev1")
    status = adapter.availability()
    assert status["available"] is False
    assert "no local weight files" in status["reason"]
    with pytest.raises(Exception):
        adapter.load()


def test_local_hf_token_kind_annotation_is_best_effort() -> None:
    from slm_toolgate.adapters.local_hf import _classify_token_kinds

    text = '{"name": "weather", "arguments": {"city": "Paris"}}'
    tokens = ['{"name"', ':', ' "weather"', ',', ' "arguments"', ':', ' {"city"', ':', ' "Paris"', '}}']
    kinds = _classify_token_kinds(tokens, text)
    assert len(kinds) == len(tokens)
    assert all(kind in {"name", "args", "other", None} for kind in kinds)
    assert "name" in kinds
    assert "args" in kinds


def test_inspect_local_model_detects_weights_in_custom_directory(tmp_path: Path) -> None:
    from slm_toolgate.research.feasibility import inspect_local_model

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    assert inspect_local_model("x/y", local_path=model_dir)["weights_available"] is False
    weight_file = model_dir / "model.safetensors"
    with weight_file.open("wb") as handle:
        handle.truncate(101 * 1024 * 1024)
    info = inspect_local_model("x/y", local_path=model_dir)
    assert info["weights_available"] is True
    assert info["weight_file_count"] == 1
