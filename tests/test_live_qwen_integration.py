"""Tests for the live Qwen integration path (no real Qwen weights required).

These tests use deterministic fake torch tensors/tokenizer/model objects to
verify V5.2-aligned adapter trace semantics, parser strictness, fail-closed
feature/gate behavior, controlled execution/audit integration, and honest
status reporting. They do not constitute live Qwen inference evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FROZEN_PRESENT = all(
    (ROOT / relative).exists()
    for relative in (
        "models/lightgbm/C_lightgbm.joblib",
        "models/phase3/selected_calibrator.joblib",
        "results/phase3/crc_threshold_results.csv",
        "results/phase4/test_evaluation_predictions.csv",
        "data/processed/phase2_official_ast_v1.csv",
    )
)

VALID_RESPONSE_CHUNKS = [
    "<tool_call>",
    '{"name":',
    ' "add_numbers"',
    ", ",
    '"arguments":',
    ' {"a":',
    " 17",
    ", ",
    '"b":',
    " 25",
    "}",
    "}",
    "</tool_call>",
]

VOCAB_SIZE = 160
EOS_ID = 99
CHUNK_BASE_ID = 20


class FakeTokenizer:
    def __init__(self, chunks: List[str]) -> None:
        self.id_to_piece: Dict[int, str] = {
            CHUNK_BASE_ID + index: piece for index, piece in enumerate(chunks)
        }
        self.id_to_piece[EOS_ID] = "<|im_end|>"
        self.eos_token_id = EOS_ID
        self.pad_token_id = 0

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        return "PROMPT:<|im_start|>user\nhello<|im_end|>\nassistant\n"

    def __call__(
        self, text: str, *, return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor([[11, 12, 13]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }

    def decode(
        self,
        ids: Any,
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(self.id_to_piece.get(int(token_id), "") for token_id in values)


class FakeModel:
    def __init__(
        self,
        tokenizer: FakeTokenizer,
        chunks: List[str],
        *,
        append_eos: bool = True,
        retry_mode: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.chunks = chunks
        self.append_eos = append_eos
        self.retry_mode = retry_mode
        self.device = "cpu"
        self.generation_config = SimpleNamespace(eos_token_id=EOS_ID)
        self.generate_calls: List[Dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> Any:
        self.generate_calls.append(dict(kwargs))
        max_new = int(kwargs["max_new_tokens"])
        chunk_ids = [CHUNK_BASE_ID + index for index in range(len(self.chunks))]
        if self.retry_mode and max_new <= 2:
            generated = chunk_ids[:2]
            ended = False
        else:
            generated = list(chunk_ids)
            if self.append_eos:
                generated.append(EOS_ID)
            ended = self.append_eos
        sequences = torch.cat(
            [
                kwargs["input_ids"],
                torch.tensor([generated], dtype=torch.long),
            ],
            dim=1,
        )
        step_logits = []
        for token_id in generated:
            logits = torch.zeros((1, VOCAB_SIZE), dtype=torch.float32)
            alternate = (token_id + 1) % VOCAB_SIZE
            if alternate == token_id:
                alternate = (alternate + 1) % VOCAB_SIZE
            logits[0, int(token_id)] = 4.0
            logits[0, alternate] = 2.0
            step_logits.append(logits)
        del ended
        return SimpleNamespace(sequences=sequences, logits=tuple(step_logits))


def _make_adapter(
    chunks: Optional[List[str]] = None,
    *,
    append_eos: bool = True,
    retry_mode: bool = False,
    max_new_tokens_retry: int = 64,
) -> tuple[Any, FakeTokenizer, FakeModel]:
    from slm_toolgate.adapters import LocalHFAdapter

    selected_chunks = list(VALID_RESPONSE_CHUNKS if chunks is None else chunks)
    tokenizer = FakeTokenizer(selected_chunks)
    model = FakeModel(
        tokenizer,
        selected_chunks,
        append_eos=append_eos,
        retry_mode=retry_mode,
    )
    adapter = LocalHFAdapter(
        "Qwen/Qwen2.5-3B-Instruct",
        revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
        device="cpu",
        dtype="float32",
        max_new_tokens_retry=max_new_tokens_retry,
    )
    adapter._loaded = True
    adapter._tokenizer = tokenizer
    adapter._model = model
    return adapter, tokenizer, model


def test_v52_parser_strict_semantics() -> None:
    from slm_toolgate.adapters.parsing import parse_calls_from_text, parse_tool_calls

    raw = (
        "noise\n<tool_call>\n"
        '[{"name": "add_numbers", "arguments": {"a": 1, "b": 2}}, '
        '{"name": "echo_text", "parameters": "{\\"text\\": \\"hi\\"}"}]\n'
        "</tool_call>\n<tool_call>{\"name\": \"risk_band\", \"arguments\": {\"probability\": 0.4}}</tool_call>"
    )
    calls, blocks, diagnostics = parse_tool_calls(raw)
    assert [call["name"] for call in calls] == [
        "add_numbers",
        "echo_text",
        "risk_band",
    ]
    assert calls[1]["arguments"] == {"text": "hi"}
    assert len(blocks) == 2
    assert diagnostics == {
        "tool_call_attempted": 1,
        "malformed_tool_blocks": 0,
        "parse_complete": 1,
        "syntax_valid": 1,
    }
    # Invalid JSON string arguments are rejected, not silently coerced to {}.
    malformed = '<tool_call>{"name": "add_numbers", "arguments": "not json"}</tool_call>'
    bad_calls, bad_blocks, bad_diag = parse_tool_calls(malformed)
    assert bad_calls == []
    assert bad_blocks == []
    assert bad_diag["malformed_tool_blocks"] == 1
    assert bad_diag["parse_complete"] == 0
    assert bad_diag["syntax_valid"] == 0
    assert parse_calls_from_text(malformed) == []
    # Non-object arguments and missing/empty names are malformed.
    assert parse_calls_from_text('<tool_call>{"name": "x", "arguments": [1]}</tool_call>') == []
    assert parse_calls_from_text('<tool_call>{"name": "  ", "arguments": {}}</tool_call>') == []
    # Unclosed block and excess close tags increment malformed count.
    unclosed = parse_tool_calls('<tool_call>{"name": "x", "arguments": {}}')
    assert unclosed[0] == []
    assert unclosed[2]["malformed_tool_blocks"] == 1
    excess = parse_tool_calls('<tool_call>{"name": "x", "arguments": {}}</tool_call></tool_call>')
    assert excess[2]["malformed_tool_blocks"] == 1
    assert excess[2]["parse_complete"] == 0
    # Fallback only when tags are absent; wrapper compatibility preserved.
    fenced = parse_calls_from_text(
        'Here:\n```json\n[{"name": "weather", "arguments": {"city": "Paris"}}]\n```'
    )
    assert fenced == [{"name": "weather", "arguments": {"city": "Paris"}}]
    wrapped = parse_calls_from_text(
        '{"tool_calls": [{"function": {"name": "add", "arguments": "{\\"a\\": 1}"}}]}'
    )
    assert wrapped == [{"name": "add", "arguments": {"a": 1}}]
    assert parse_calls_from_text("[1, 2, 3]") == []


def test_v52_token_spans_and_span_token_indices() -> None:
    from slm_toolgate.adapters.parsing import (
        call_spans,
        parse_tool_calls,
        span_token_indices,
        token_char_ends,
    )

    tokenizer = FakeTokenizer(VALID_RESPONSE_CHUNKS)
    text = "".join(VALID_RESPONSE_CHUNKS)
    ids = [CHUNK_BASE_ID + index for index in range(len(VALID_RESPONSE_CHUNKS))]
    calls, blocks, _ = parse_tool_calls(text)
    assert calls == [{"name": "add_numbers", "arguments": {"a": 17, "b": 25}}]
    ends = token_char_ends(tokenizer, ids)
    assert ends[-1] == len(text)
    assert ends == sorted(ends)
    name_spans, arg_spans = call_spans(text, blocks)
    name_idx = span_token_indices(ends, name_spans)
    args_idx = span_token_indices(ends, arg_spans)
    assert name_idx == [2]
    assert args_idx == [5, 6, 7, 8, 9, 10, 11]
    assert 0 not in name_idx + args_idx
    assert 4 not in args_idx


def test_local_hf_adapter_v52_trace_margin_eos_and_kinds() -> None:
    from slm_toolgate.adapters import GenerationRequest

    adapter, _tokenizer, model = _make_adapter()
    result = adapter.generate(
        GenerationRequest(messages=[{"role": "user", "content": "add"}])
    )
    expected_text = "".join(VALID_RESPONSE_CHUNKS)
    assert result.text == expected_text
    assert result.model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert result.model_revision == "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    assert result.prompt_token_len == 3
    assert result.gen_token_len == len(VALID_RESPONSE_CHUNKS)
    assert EOS_ID not in result.generated_token_ids
    assert "<|im_end|>" not in result.text
    assert len(result.token_steps) == len(VALID_RESPONSE_CHUNKS)
    assert result.parsed_calls == (
        {"name": "add_numbers", "arguments": {"a": 17, "b": 25}},
    )
    assert result.ended_with_eos is True
    assert result.hit_max_tokens is False
    assert result.retry_count == 0
    assert result.tool_call_diagnostics["syntax_valid"] == 1
    assert result.tool_call_diagnostics["parse_complete"] == 1
    kinds = [step.kind for step in result.token_steps]
    assert kinds[2] == "name"
    assert all(kind == "args" for kind in kinds[5:12])
    assert kinds[0] == "other"
    # Margin must be top1-top2 *probability* from full-vocabulary softmax.
    first_logits = torch.zeros(VOCAB_SIZE)
    first_logits[CHUNK_BASE_ID] = 4.0
    first_logits[CHUNK_BASE_ID + 1] = 2.0
    probs = torch.softmax(first_logits, dim=-1)
    top2 = torch.topk(probs, k=2).values
    expected_margin = float((top2[0] - top2[1]).item())
    assert result.token_steps[0].margin == pytest.approx(expected_margin, abs=1e-6)
    assert 0.0 < result.token_steps[0].margin < 1.0
    # Sanity: this is not the old log-probability difference (logit gap = 2.0).
    assert result.token_steps[0].margin < 0.5
    call = model.generate_calls[0]
    assert call["max_new_tokens"] == 512
    assert call["do_sample"] is False
    assert call["repetition_penalty"] == 1.0
    assert call["return_dict_in_generate"] is True
    assert call["output_scores"] is True
    assert call["output_logits"] is True
    assert result.tool_call_diagnostics["token_stat_source"] == "logits"


def test_local_hf_adapter_retries_at_larger_budget_and_trims_eos() -> None:
    from slm_toolgate.adapters import GenerationRequest

    adapter, _tokenizer, model = _make_adapter(retry_mode=True, max_new_tokens_retry=64)
    result = adapter.generate(
        GenerationRequest(
            messages=[{"role": "user", "content": "add"}],
            max_new_tokens=2,
        )
    )
    assert [call["max_new_tokens"] for call in model.generate_calls] == [2, 64]
    assert result.retry_count == 1
    assert result.hit_max_tokens is False
    assert result.ended_with_eos is True
    assert result.gen_token_len == len(VALID_RESPONSE_CHUNKS)
    assert result.text == "".join(VALID_RESPONSE_CHUNKS)
    assert result.parsed_calls[0]["name"] == "add_numbers"


def test_local_hf_adapter_refuses_cuda_when_unavailable(tmp_path: Path, monkeypatch) -> None:
    from slm_toolgate.adapters import LocalHFAdapter

    model_dir = tmp_path / "fake-qwen"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with (model_dir / "model.safetensors").open("wb") as handle:
        handle.truncate(2 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    adapter = LocalHFAdapter(
        "Qwen/Qwen2.5-3B-Instruct",
        local_model_path=model_dir,
        device="cuda",
        dtype="float16",
        require_cuda=True,
    )
    status = adapter.availability()
    assert status["available"] is False
    assert status["cuda_available"] is False
    assert "CUDA GPU is unavailable" in status["reason"]
    assert "fall back to CPU" in status["reason"]


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_live_generation_trace_flows_through_features_gate_execution_audit(
    tmp_path: Path,
) -> None:
    from slm_toolgate.adapters import GenerationRequest
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        JsonlAuditLog,
        builtin_safe_tools,
    )
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import ProductionInferenceService

    adapter, _tokenizer, _model = _make_adapter()
    generation = adapter.generate(
        GenerationRequest(messages=[{"role": "user", "content": "add 17 and 25"}])
    )
    monitor_path = tmp_path / "monitoring.jsonl"
    audit_path = tmp_path / "audit.jsonl"
    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(monitor_path),
    )
    calls = list(generation.parsed_calls)
    assert calls == [{"name": "add_numbers", "arguments": {"a": 17, "b": 25}}]
    outcome = service.analyze_generation_result(
        question=[{"role": "user", "content": "Please add 17 and 25."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "add_numbers",
                    "description": "Add two numbers",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number"},
                            "b": {"type": "number"},
                        },
                        "required": ["a", "b"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        generation=generation,
        request_id="synthetic-trace-integration",
        client_id="pytest",
        metadata={"test": "synthetic_fake_model", "source": "not-live-qwen"},
    )
    assert outcome.status == "COMPLETE"
    assert outcome.error is None
    assert outcome.decision in {"EXECUTE", "ABSTAIN"}
    assert all(status == "COMPLETE" for status in outcome.extraction_status.values())
    assert all(value is not None for value in outcome.features.values())
    assert outcome.calibrated_probability is not None
    assert outcome.monitoring_recorded is True
    events = service.monitoring_store.load()
    assert len(events) == 1
    assert events[0]["request_id"] == "synthetic-trace-integration"
    assert events[0]["decision"] == outcome.decision
    assert events[0]["metadata"]["source"] == "not-live-qwen"

    executor = ControlledExecutor(
        builtin_safe_tools(),
        ExecutionPolicy(
            enabled=True,
            allowlist=("add_numbers",),
            require_execute_decision=True,
            max_calls=2,
            timeout_seconds=10.0,
        ),
        audit_log=JsonlAuditLog(audit_path),
    )
    execution = service.execute(outcome, calls, executor=executor)
    audit_events = JsonlAuditLog(audit_path).read_all()
    assert audit_events
    assert any(event["event_type"] == "execution_request" for event in audit_events)
    if outcome.decision == "EXECUTE":
        assert execution.status == "EXECUTED"
        assert execution.call_results[0].tool_name == "add_numbers"
        assert execution.call_results[0].output == {"sum": 42.0}
        call_events = [
            event for event in audit_events if event["event_type"] == "execution_call"
        ]
        assert call_events and call_events[0]["payload"]["isolation"] == "process"
    else:
        assert execution.status == "REJECTED"
        assert execution.reason == "gate_decision_not_execute"
        assert execution.call_results == []


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_malformed_live_call_is_not_coerced_and_fails_closed(tmp_path: Path) -> None:
    from slm_toolgate.adapters import GenerationRequest
    from slm_toolgate.execution import ControlledExecutor, ExecutionPolicy, builtin_safe_tools
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import ProductionInferenceService

    malformed_chunks = [
        "<tool_call>",
        '{"name": "add_numbers", ',
        '"arguments": "not json"}',
        "</tool_call>",
    ]
    adapter, _tokenizer, _model = _make_adapter(malformed_chunks)
    generation = adapter.generate(
        GenerationRequest(messages=[{"role": "user", "content": "add"}])
    )
    assert generation.parsed_calls == ()
    assert generation.tool_call_diagnostics["syntax_valid"] == 0
    assert generation.tool_call_diagnostics["malformed_tool_blocks"] >= 1
    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "monitoring.jsonl"),
    )
    outcome = service.analyze_generation_result(
        question=[{"role": "user", "content": "add numbers"}],
        tools=[
            {
                "name": "add_numbers",
                "description": "Add two numbers",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    "required": ["a", "b"],
                },
            }
        ],
        generation=generation,
        request_id="synthetic-malformed",
    )
    assert outcome.status == "BLOCKED"
    assert outcome.decision is None
    assert outcome.calibrated_probability is None
    assert "missing_required_features" in (outcome.error or "")
    assert "name_mean_log_prob" in outcome.rejected_features
    assert "args_mean_log_prob" in outcome.rejected_features
    assert service.monitoring_store.load() == []
    executor = ControlledExecutor(
        builtin_safe_tools(),
        ExecutionPolicy(
            enabled=True,
            allowlist=("add_numbers",),
            require_execute_decision=True,
        ),
    )
    execution = service.execute(outcome, list(generation.parsed_calls), executor=executor)
    assert execution.status == "REJECTED"
    assert execution.reason == "gate_decision_not_execute"


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_frozen_abstain_replay_is_explicitly_labelled_not_live(tmp_path: Path) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.live_demo import (
        FROZEN_ABSTAIN_RECORD_ID,
        FROZEN_REPLAY_LABEL,
        run_frozen_abstain_replay,
    )
    from slm_toolgate.services.production_inference import ProductionInferenceService

    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "monitoring.jsonl"),
    )
    path = tmp_path / "scenario_C_abstain.json"
    evidence = run_frozen_abstain_replay(
        service=service, output_path=path, record_id=FROZEN_ABSTAIN_RECORD_ID
    )
    assert evidence["mode"] == "frozen_benchmark_replay"
    assert evidence["live_qwen_inference"] is False
    assert evidence["banner"] == FROZEN_REPLAY_LABEL
    assert evidence["banner"] == "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE"
    assert evidence["outcome"]["status"] == "COMPLETE"
    assert evidence["outcome"]["decision"] == "ABSTAIN"
    assert evidence["outcome"]["lambda_value"] == pytest.approx(0.17501723653727247)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["live_qwen_inference"] is False
    events = service.monitoring_store.load()
    assert len(events) == 1
    assert events[0]["metadata"]["live_qwen_inference"] is False
    assert events[0]["metadata"]["banner"] == FROZEN_REPLAY_LABEL


def test_scenario_b_is_explicit_manual_security_test_not_live(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_demo import (
        SECURITY_TEST_LABEL,
        build_demo_executor,
        run_security_test_scenario_b,
    )

    audit_path = tmp_path / "audit.jsonl"
    executor = build_demo_executor(audit_path)
    path = tmp_path / "scenario_B_unknown_tool_rejection.json"
    evidence = run_security_test_scenario_b(
        executor=executor,
        output_path=path,
        request_id="security-test-pytest",
    )
    assert evidence["mode"] == "manual_security_test"
    assert evidence["live_qwen_inference"] is False
    assert evidence["security_test"] is True
    assert evidence["banner"] == SECURITY_TEST_LABEL
    assert SECURITY_TEST_LABEL == "SECURITY TEST — NOT LIVE QWEN INFERENCE"
    assert "NOT produced by Qwen or the frozen RiskGate" in evidence[
        "decision_input"
    ]["source"]
    malformed = evidence["parser_checks"]["malformed_arguments"]
    assert malformed["parsed_calls"] == []
    assert malformed["diagnostics"]["malformed_tool_blocks"] >= 1
    assert malformed["diagnostics"]["syntax_valid"] == 0
    assert malformed["rejected"] is True
    assert evidence["parser_checks"]["unknown_tool_well_formed"]["parsed_calls"] == [
        {"name": "unregistered_lookup", "arguments": {"record_id": "42"}}
    ]
    checks = evidence["rejection_checks"]
    assert checks["unknown_tool_rejected"] is True
    assert checks["unknown_tool_error"] == "tool_not_in_allowlist"
    assert checks["invalid_arguments_rejected"] is True
    assert "missing required argument 'b'" in (checks["invalid_arguments_error"] or "")
    assert checks["anything_executed"] is False
    assert evidence["execution"]["status"] == "REJECTED"
    assert evidence["execution"]["decision"] == "EXECUTE"
    assert evidence["audit_events"]
    assert all(
        event["request_id"] == "security-test-pytest"
        for event in evidence["audit_events"]
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["live_qwen_inference"] is False
    assert saved["banner"] == SECURITY_TEST_LABEL
    audit_events = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(event["event_type"] == "execution_request" for event in audit_events)
    assert any(event["event_type"] == "execution_result" for event in audit_events)
    # No execution_call event should be emitted for rejected calls.
    assert not any(event["event_type"] == "execution_call" for event in audit_events)


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_run_all_live_demo_writes_actual_evidence_files(tmp_path: Path) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.live_demo import run_all_live_demo
    from slm_toolgate.services.production_inference import ProductionInferenceService

    adapter, _tokenizer, _model = _make_adapter()
    out_dir = tmp_path / "live_demo"
    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(out_dir / "monitoring_events.jsonl"),
    )
    summary = run_all_live_demo(
        service=service,
        adapter=adapter,
        out_dir=out_dir,
        reset_outputs=True,
    )
    for name in (
        "runtime_info.json",
        "qwen_smoke_test.json",
        "live_inference_evidence.json",
        "feature_validation.json",
        "riskgate_decision.json",
        "execution_audit.json",
        "scenario_A_valid_execution.json",
        "scenario_B_unknown_tool_rejection.json",
        "scenario_C_abstain.json",
        "run_summary.json",
        "status.json",
        "monitoring_events.jsonl",
        "audit.jsonl",
    ):
        assert (out_dir / name).exists(), name
    assert summary["status"] == "COMPLETE"
    assert summary["live_inference_executed"] is True
    assert summary["claims"]["live_qwen_generation_ran"] is True
    assert summary["claims"]["live_feature_extraction_ran"] is True
    assert summary["claims"]["frozen_riskgate_ran"] is True
    assert summary["claims"]["controlled_execution_attempted"] is True
    assert summary["claims"]["scenario_b_is_manual_security_test"] is True
    assert summary["claims"]["scenario_b_live_qwen_inference"] is False
    assert summary["claims"]["scenario_b_unknown_tool_rejected"] is True
    assert summary["claims"]["scenario_b_anything_executed"] is False
    assert summary["scenario_c"]["mode"] in {
        "live_qwen_inference_abstain",
        "frozen_benchmark_replay",
    }
    smoke = json.loads((out_dir / "qwen_smoke_test.json").read_text(encoding="utf-8"))
    assert smoke["status"] == "COMPLETE"
    assert smoke["live_qwen_inference"] is True
    assert smoke["parsed_calls"] == [
        {"name": "add_numbers", "arguments": {"a": 17, "b": 25}}
    ]
    assert smoke["gen_token_len"] == len(VALID_RESPONSE_CHUNKS)
    live = json.loads(
        (out_dir / "live_inference_evidence.json").read_text(encoding="utf-8")
    )
    assert live["live_qwen_inference_executed"] is True
    assert live["scenario_ids"] == ["A"]
    assert "B" not in live["scenario_ids"]
    feature_validation = json.loads(
        (out_dir / "feature_validation.json").read_text(encoding="utf-8")
    )
    assert feature_validation["feature_count"] == 18
    assert feature_validation["all_features_complete"] is True
    assert feature_validation["all_features_present"] is True
    assert all(row["complete"] for row in feature_validation["rows"])
    assert feature_validation["invalid_bounds_features"] == []
    risk = json.loads((out_dir / "riskgate_decision.json").read_text(encoding="utf-8"))
    assert risk["evaluation_status"] == "COMPLETE"
    assert risk["decision"] in {"EXECUTE", "ABSTAIN"}
    assert risk["lambda_value"] == pytest.approx(0.17501723653727247)
    assert risk["alpha"] == pytest.approx(0.05)
    assert risk["frozen_gate"]["feature_count"] == 18
    threshold = risk["threshold_comparison"]
    assert threshold["execute_condition_satisfied"] is (
        risk["calibrated_probability"] <= risk["lambda_value"]
    )
    assert risk["decision"] == (
        "EXECUTE" if threshold["execute_condition_satisfied"] else "ABSTAIN"
    )
    audit = json.loads((out_dir / "execution_audit.json").read_text(encoding="utf-8"))
    assert audit["isolation"] == "process"
    assert audit["audit_event_count"] >= 3
    assert audit["scenario_execution_summaries"]["B"]["status"] == "REJECTED"
    assert audit["scenario_execution_summaries"]["B"]["decision"] == "EXECUTE"
    status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status["live_inference_executed"] is True
    assert status["end_to_end_live_status"] == "EXECUTED"
    scenario_b = json.loads(
        (out_dir / "scenario_B_unknown_tool_rejection.json").read_text(encoding="utf-8")
    )
    assert scenario_b["live_qwen_inference"] is False
    assert scenario_b["mode"] == "manual_security_test"


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_run_all_live_demo_records_generation_failure_honestly(
    tmp_path: Path, monkeypatch
) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.live_demo import run_all_live_demo
    from slm_toolgate.services.production_inference import ProductionInferenceService

    adapter, _tokenizer, model = _make_adapter()

    def _raise_generate(**_kwargs: Any) -> Any:
        raise RuntimeError("synthetic generation failure")

    monkeypatch.setattr(model, "generate", _raise_generate)
    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "monitoring_events.jsonl"),
    )
    out_dir = tmp_path / "live_demo_failure"
    summary = run_all_live_demo(
        service=service,
        adapter=adapter,
        out_dir=out_dir,
        reset_outputs=True,
    )
    assert summary["status"] == "FAILED"
    assert summary["live_inference_executed"] is False
    assert summary["end_to_end_live_status"] == "FAILED"
    assert summary["claims"]["live_qwen_generation_ran"] is False
    assert summary["claims"]["frozen_riskgate_ran"] is False
    assert summary["claims"]["scenario_a_tool_executed"] is False
    assert summary["claims"]["scenario_b_is_manual_security_test"] is True
    smoke = json.loads((out_dir / "qwen_smoke_test.json").read_text(encoding="utf-8"))
    assert smoke["status"] == "FAILED"
    assert smoke["live_qwen_inference"] is False
    assert smoke["raw_response"] is None
    live = json.loads(
        (out_dir / "live_inference_evidence.json").read_text(encoding="utf-8")
    )
    assert live["live_qwen_inference_executed"] is False
    assert live["mode"] == "live_qwen_inference_failed"
    scenario_a = json.loads(
        (out_dir / "scenario_A_valid_execution.json").read_text(encoding="utf-8")
    )
    assert scenario_a["mode"] == "live_qwen_inference_failed"
    assert "synthetic generation failure" in scenario_a["error"]
    assert scenario_a["outcome"] is None
    assert scenario_a["execution"]["status"] == "NOT_ATTEMPTED"
    feature_validation = json.loads(
        (out_dir / "feature_validation.json").read_text(encoding="utf-8")
    )
    assert feature_validation["all_features_complete"] is False
    assert feature_validation["feature_count"] == 0
    risk = json.loads((out_dir / "riskgate_decision.json").read_text(encoding="utf-8"))
    assert risk["evaluation_status"] == "NOT_EVALUATED"
    assert risk["decision"] is None
    status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "FAILED"
    assert status["live_inference_executed"] is False
    assert status["end_to_end_live_status"] == "FAILED"


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_live_no_tool_call_text_is_blocked_fail_closed(tmp_path: Path) -> None:
    from slm_toolgate.execution import ControlledExecutor, ExecutionPolicy, builtin_safe_tools
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.live_demo import run_live_scenario, scenario_a
    from slm_toolgate.services.production_inference import ProductionInferenceService

    adapter, _tokenizer, _model = _make_adapter(["I cannot call a tool for this request."])
    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "monitoring.jsonl"),
    )
    executor = ControlledExecutor(
        builtin_safe_tools(),
        ExecutionPolicy(
            enabled=True,
            allowlist=("add_numbers",),
            require_execute_decision=True,
        ),
    )
    path = tmp_path / "scenario_no_call.json"
    evidence = run_live_scenario(
        service=service,
        adapter=adapter,
        executor=executor,
        scenario=scenario_a(),
        output_path=path,
    )
    assert evidence.parsed_calls == []
    assert evidence.outcome["status"] == "BLOCKED"
    assert evidence.outcome["decision"] is None
    assert evidence.outcome["calibrated_probability"] is None
    assert "missing_required_features" in (evidence.outcome["error"] or "")
    assert evidence.execution["status"] == "REJECTED"
    assert evidence.execution["reason"] == "gate_decision_not_execute"
    assert evidence.generation["raw_response"] == "I cannot call a tool for this request."
    assert any("blocked" in note.lower() for note in evidence.notes)
    assert service.monitoring_store.load() == []


def test_live_demo_scenarios_and_environment_status_are_honest(tmp_path: Path) -> None:
    from slm_toolgate.services.live_demo import (
        DEMO_ALLOWLIST,
        PINNED_MODEL_ID,
        PINNED_MODEL_REVISION,
        SECURITY_TEST_LABEL,
        build_adapter,
        environment_status,
        scenario_a,
        scenario_b,
    )

    a = scenario_a()
    b = scenario_b()
    assert a.tools[0]["function"]["name"] == "add_numbers"
    assert "add_numbers" in DEMO_ALLOWLIST
    assert b.tools[0]["function"]["name"] == "unregistered_lookup"
    assert "unregistered_lookup" not in DEMO_ALLOWLIST
    assert "Manual negative security test" in b.title
    assert SECURITY_TEST_LABEL in b.expected_behavior
    adapter = build_adapter(local_model_path=tmp_path / "missing-qwen")
    assert adapter.model_id == PINNED_MODEL_ID
    assert adapter.model_revision == PINNED_MODEL_REVISION
    assert adapter.device == "cuda"
    assert adapter.dtype == "float16"
    assert adapter.require_cuda is True
    assert adapter.local_files_only is True
    assert adapter.max_new_tokens_retry == 1024
    status = environment_status(local_model_path=tmp_path / "missing-qwen")
    assert status["status"] == "BLOCKED"
    assert status["live_inference_executed"] is False
    assert status["end_to_end_live_status"] == "NOT_EXECUTED"
    assert status["no_fabricated_outputs"] is True
    assert status["blockers"]
    assert status["model"]["model_id"] == PINNED_MODEL_ID
    assert status["model"]["model_revision"] == PINNED_MODEL_REVISION
    assert status["model"]["dtype"] == "float16"
    assert status["model"]["quantization"] == "none"
    assert status["generation"]["seed"] == 42
    assert status["generation"]["max_new_tokens"] == 512
    assert status["generation"]["retry_max_new_tokens"] == 1024
    assert status["generation"]["repetition_penalty"] == 1.0
    assert status["embedding_model"]["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert (
        status["embedding_model"]["model_revision"]
        == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
