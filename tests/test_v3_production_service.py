"""V3 production inference service, V3 aggregate services, and delivery asset tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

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
    )
)


def _sample_tools():
    return [
        {
            "name": "weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["city"],
            },
        }
    ]


def _sample_calls():
    return [{"name": "weather", "arguments": {"city": "Paris", "unit": "C"}}]


def _sample_trace():
    from slm_toolgate.features import GenerationTrace, TokenStep

    return GenerationTrace(
        prompt_token_len=20,
        token_steps=(
            TokenStep("weather", -0.1, 0.2, 0.5, "name"),
            TokenStep("celsius", -0.2, 0.3, 0.4, "args"),
            TokenStep("}", -0.05, 0.1, 0.6, "other"),
        ),
        gen_token_len=3,
    )


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_precomputed_vector_matches_frozen_replay(tmp_path: Path) -> None:
    from slm_toolgate.data.data_repository import get_feature_vector
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import ProductionInferenceService

    store = MonitoringStore(tmp_path / "events.jsonl")
    service = ProductionInferenceService(monitoring_store=store)
    assert service.integrity_ok is True
    assert service.profile.name == "local_demo"
    outcome = service.evaluate_feature_vector(
        get_feature_vector("java_10"), request_id="req-precomp"
    )
    assert outcome.status == "COMPLETE"
    assert outcome.decision == "EXECUTE"
    assert outcome.policy == "group_crc_alpha_0.05"
    assert outcome.alpha == 0.05
    assert outcome.lambda_value == pytest.approx(0.17501723653727247)
    assert outcome.calibrated_probability < outcome.lambda_value
    assert outcome.feature_source == "precomputed_feature_vector"
    assert outcome.integrity_ok is True
    assert outcome.monitoring_recorded is True
    assert outcome.error is None
    assert set(outcome.features) == set(service._gate.config.feature_names)
    events = store.load()
    assert len(events) == 1
    event = events[0]
    assert event["request_id"] == "req-precomp"
    assert event["decision"] == "EXECUTE"
    # local_demo profile does not log feature vectors by default.
    assert event["features"] is None
    assert event["calibrated_probability"] == pytest.approx(outcome.calibrated_probability)
    for forbidden_key in ("question", "tools", "calls", "raw_response", "text"):
        assert forbidden_key not in event
    assert '"features": null' in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_blocks_bad_feature_vector(tmp_path: Path) -> None:
    from slm_toolgate.services.production_inference import ProductionInferenceService
    from slm_toolgate.monitoring import MonitoringStore

    service = ProductionInferenceService(
        monitoring_store=MonitoringStore(tmp_path / "events.jsonl")
    )
    vector = {name: 0.0 for name in service._gate.config.feature_names}
    vector["mean_log_prob"] = None
    outcome = service.evaluate_feature_vector(vector, request_id="bad")
    assert outcome.status == "BLOCKED"
    assert outcome.error
    assert "missing_required_features" in outcome.error
    assert "mean_log_prob" in outcome.rejected_features
    assert outcome.decision is None
    # Precomputed vector evaluation does not route to execution.
    execution = service.execute(outcome, _sample_calls())
    assert execution.status == "REJECTED"
    assert service.monitoring_store.load() == []


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_live_request_without_trace_is_blocked(tmp_path: Path) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import (
        InferenceRequest,
        ProductionInferenceService,
    )

    service = ProductionInferenceService(
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "events.jsonl"),
    )
    outcome = service.analyze(
        InferenceRequest(
            request_id="live-no-trace",
            question="What is the weather in Paris in Celsius?",
            tools=_sample_tools(),
            calls=_sample_calls(),
        )
    )
    assert outcome.status == "BLOCKED"
    assert outcome.error == "missing_generation_trace"
    assert outcome.decision is None
    assert "mean_log_prob" in outcome.rejected_features
    assert outcome.features["mean_log_prob"] is None
    assert outcome.monitoring_recorded is False
    assert service.monitoring_store.load() == []


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_live_verified_trace_completes_and_records(tmp_path: Path) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import (
        InferenceRequest,
        ProductionInferenceService,
    )

    store = MonitoringStore(tmp_path / "events.jsonl")
    service = ProductionInferenceService(embedder=StaticEmbedder(), monitoring_store=store)
    outcome = service.analyze(
        InferenceRequest(
            request_id="live-complete",
            question="What is the weather in Paris in Celsius?",
            tools=_sample_tools(),
            calls=_sample_calls(),
            trace=_sample_trace(),
            client_id="test-client",
            metadata={"source": "unit-test"},
        )
    )
    assert outcome.status == "COMPLETE"
    assert outcome.decision in {"EXECUTE", "ABSTAIN"}
    assert outcome.raw_probability is not None
    assert outcome.calibrated_probability is not None
    assert outcome.feature_source == "live_extraction"
    assert outcome.error is None
    assert outcome.features["name_mean_log_prob"] == pytest.approx(-0.1)
    assert outcome.features["args_mean_log_prob"] == pytest.approx(-0.2)
    assert outcome.features["arg_grounding_frac"] == 1.0
    assert outcome.features["name_in_schema_frac"] == 1.0
    assert all(
        status == "COMPLETE" for status in outcome.extraction_status.values()
    )
    assert outcome.monitoring_recorded is True
    events = store.load()
    assert len(events) == 1
    assert events[0]["request_id"] == "live-complete"
    assert events[0]["decision"] == outcome.decision


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_fails_closed_on_non_complete_status(
    tmp_path: Path, monkeypatch
) -> None:
    import slm_toolgate.features.extractor as extractor_module
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import (
        InferenceRequest,
        ProductionInferenceService,
    )

    statuses = dict(extractor_module.FEATURE_EXTRACTION_STATUS)
    statuses["query_tool_cosine"] = "PARTIAL"
    monkeypatch.setattr(extractor_module, "FEATURE_EXTRACTION_STATUS", statuses)
    store = MonitoringStore(tmp_path / "events.jsonl")
    service = ProductionInferenceService(embedder=StaticEmbedder(), monitoring_store=store)
    outcome = service.analyze(
        InferenceRequest(
            request_id="live-partial",
            question="What is the weather in Paris in Celsius?",
            tools=_sample_tools(),
            calls=_sample_calls(),
            trace=_sample_trace(),
            client_id="test-client",
            metadata={"source": "unit-test"},
        )
    )
    # Any non-COMPLETE feature stops the live pipeline before RiskGate scoring:
    # no probability, no normal monitoring event, and no tool execution.
    assert outcome.status == "BLOCKED"
    assert outcome.decision is None
    assert outcome.raw_probability is None
    assert outcome.calibrated_probability is None
    assert outcome.feature_source == "live_extraction"
    assert outcome.error and outcome.error.startswith(
        "partial_or_unverified_features_blocked"
    )
    assert outcome.rejected_features == ["query_tool_cosine"]
    assert outcome.extraction_status["query_tool_cosine"] == "PARTIAL"
    assert outcome.monitoring_recorded is False
    assert store.load() == []
    execution = service.execute(outcome, _sample_calls())
    assert execution.status == "REJECTED"
    assert execution.call_results == []


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_live_trace_missing_token_kinds_is_blocked(
    tmp_path: Path,
) -> None:
    from slm_toolgate.features import GenerationTrace, StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import (
        InferenceRequest,
        ProductionInferenceService,
    )

    store = MonitoringStore(tmp_path / "events.jsonl")
    service = ProductionInferenceService(embedder=StaticEmbedder(), monitoring_store=store)
    blocked = service.analyze(
        InferenceRequest(
            request_id="live-no-kind",
            question="What is the weather in Paris in Celsius?",
            tools=_sample_tools(),
            calls=_sample_calls(),
            trace=GenerationTrace(
                prompt_token_len=20,
                token_steps=tuple(
                    step.__class__(
                        token=step.token,
                        log_prob=step.log_prob,
                        entropy=step.entropy,
                        margin=step.margin,
                        kind=None,
                    )
                    for step in _sample_trace().token_steps
                ),
                gen_token_len=3,
            ),
        )
    )
    assert blocked.status == "BLOCKED"
    assert blocked.decision is None
    assert blocked.calibrated_probability is None
    assert "missing_required_features" in (blocked.error or "")
    assert "name_mean_log_prob" in blocked.rejected_features
    assert "args_mean_log_prob" in blocked.rejected_features
    assert blocked.monitoring_recorded is False
    assert store.load() == []


def test_analyze_generation_result_wrapper_and_call_parser() -> None:
    from slm_toolgate.adapters import GenerationResult, TokenStepRecord
    from slm_toolgate.services.production_inference import parse_calls_from_text

    calls = parse_calls_from_text(
        'Here you go:\n```json\n[{"name": "weather", "arguments": {"city": "Paris"}}]\n```'
    )
    assert calls == [{"name": "weather", "arguments": {"city": "Paris"}}]
    assert parse_calls_from_text(
        '{"tool_calls": [{"function": {"name": "add", "arguments": "{\\"a\\": 1}"}}]}'
    ) == [{"name": "add", "arguments": {"a": 1}}]
    assert parse_calls_from_text("no tool call here") == []
    assert parse_calls_from_text("") == []
    assert parse_calls_from_text("[1, 2, 3]") == []
    result = GenerationResult(
        text="ignored",
        prompt_token_len=3,
        gen_token_len=1,
        token_steps=(
            TokenStepRecord(
                token_id=1,
                token="x",
                log_prob=-0.1,
                entropy=0.2,
                margin=0.3,
                kind="name",
            ),
        ),
        model_id="test/model",
        model_revision="rev1",
        runtime="cpu/torch.float32",
    )
    assert result.metadata()["model_id"] == "test/model"


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_requires_api_key_in_protected_profile(tmp_path: Path) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.security import ApiKeyError
    from slm_toolgate.services.production_inference import (
        InferenceRequest,
        ProductionInferenceService,
    )

    with pytest.raises(ApiKeyError):
        ProductionInferenceService(
            profile_name="staging_controlled",
            embedder=StaticEmbedder(),
            monitoring_store=MonitoringStore(tmp_path / "events.jsonl"),
        )
    guard = None
    from slm_toolgate.security import SecurityGuard, get_runtime_profile

    profile = get_runtime_profile("staging_controlled")
    guard = SecurityGuard(profile, api_key="test-key")
    service = ProductionInferenceService(
        profile=profile,
        guard=guard,
        embedder=StaticEmbedder(),
        monitoring_store=MonitoringStore(tmp_path / "events.jsonl"),
    )
    request = InferenceRequest(
        request_id="auth-1",
        question="What is the weather in Paris in Celsius?",
        tools=_sample_tools(),
        calls=_sample_calls(),
        trace=_sample_trace(),
    )
    with pytest.raises(ApiKeyError):
        service.analyze(request)
    with pytest.raises(ApiKeyError):
        service.analyze(request, api_key="wrong")
    outcome = service.analyze(request, api_key="test-key")
    # Authentication succeeds, all 18 recovered features are COMPLETE, and the
    # authorized live request is scored by the frozen RiskGate.
    assert outcome.status == "COMPLETE"
    assert outcome.profile == "staging_controlled"
    assert outcome.error is None
    assert outcome.decision in {"EXECUTE", "ABSTAIN"}
    assert outcome.calibrated_probability is not None
    assert outcome.monitoring_recorded is True
    assert all(
        status == "COMPLETE" for status in outcome.extraction_status.values()
    )
    events = service.monitoring_store.load()
    assert len(events) == 1
    assert events[0]["request_id"] == "auth-1"


@pytest.mark.skipif(not FROZEN_PRESENT, reason="frozen model artifacts not present locally")
def test_production_service_controlled_execution_is_disabled_by_default(tmp_path: Path) -> None:
    from slm_toolgate.data.data_repository import get_feature_vector
    from slm_toolgate.monitoring import MonitoringStore
    from slm_toolgate.services.production_inference import ProductionInferenceService

    service = ProductionInferenceService(
        monitoring_store=MonitoringStore(tmp_path / "events.jsonl")
    )
    outcome = service.evaluate_feature_vector(get_feature_vector("java_10"))
    assert outcome.decision == "EXECUTE"
    result = service.execute(
        outcome,
        [{"name": "add_numbers", "arguments": {"a": 1, "b": 2}}],
    )
    assert result.status == "REJECTED"
    assert result.reason == "execution_disabled"

    from slm_toolgate.execution import ExecutionPolicy, JsonlAuditLog, builtin_safe_tools

    # Even an explicitly built allowlist executor still requires profile enablement.
    from slm_toolgate.execution import ControlledExecutor

    executor = ControlledExecutor(
        builtin_safe_tools(),
        ExecutionPolicy(enabled=True, allowlist=("add_numbers",)),
        audit_log=JsonlAuditLog(tmp_path / "audit.jsonl"),
    )
    enabled = service.execute(
        outcome,
        [{"name": "add_numbers", "arguments": {"a": 1, "b": 2}}],
        executor=executor,
    )
    assert enabled.status == "EXECUTED"
    assert enabled.call_results[0].output == {"sum": 3.0}


def test_v3_service_snapshots_are_consistent() -> None:
    from slm_toolgate.services import v3_service

    research = v3_service.research_status_snapshot()
    assert "stage3_repeated_splits" in research
    assert "stage4_qwen_schema_drift" in research
    assert "stage5_llama_cross_model" in research
    assert len(research["feature_extraction_status"]) == 18
    assert research["adjudication"]["status"] in {
        "INFRASTRUCTURE_READY_NO_LABELS",
        "LABELS_PRESENT",
    }
    ops = v3_service.operational_status_snapshot()
    assert ops["runtime_profile"]["name"] == "local_demo"
    assert ops["model_registry"]["ok"] is True
    assert ops["controlled_execution"] == "IMPLEMENTED_DISABLED_BY_DEFAULT"
    assert "summary" in ops["monitoring"]


def test_delivery_assets_are_present_and_safe() -> None:
    dockerfile = ROOT / "Dockerfile"
    compose = ROOT / "docker-compose.yml"
    dockerignore = ROOT / ".dockerignore"
    assert dockerfile.exists() and compose.exists() and dockerignore.exists()
    docker_text = dockerfile.read_text(encoding="utf-8")
    for required in ("FROM python:3.13-slim", "USER toolgate", "HEALTHCHECK", "CMD ["):
        assert required in docker_text
    ignore_text = dockerignore.read_text(encoding="utf-8")
    for excluded in ("data", "models", "results", ".env"):
        assert excluded in ignore_text.splitlines()
    compose_data = yaml.safe_load(compose.read_text(encoding="utf-8"))
    service = compose_data["services"]["toolguard"]
    assert service["read_only"] is True
    assert "ALL" in service["cap_drop"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert service["ports"] == ["127.0.0.1:8501:8501"]
    for volume in service["volumes"]:
        if isinstance(volume, str):
            assert volume.endswith(":ro") or volume.startswith("slm_toolgate_monitoring:")
        else:
            assert volume == {"type": "tmpfs", "target": "/tmp"}
    assert service["environment"]["SLM_TOOLGATE_PROFILE"] == "local_demo"
    assert (ROOT / "scripts" / "healthcheck.py").exists()
    assert (ROOT / "scripts" / "validate_project.py").exists()


def test_packaging_metadata_includes_all_v3_packages() -> None:
    import tomllib

    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert payload["project"]["version"] == "4.0.0rc1"
    packages = set(payload["tool"]["setuptools"]["packages"])
    required = {
        "slm_toolgate.adapters",
        "slm_toolgate.adjudication",
        "slm_toolgate.drift",
        "slm_toolgate.execution",
        "slm_toolgate.features",
        "slm_toolgate.monitoring",
        "slm_toolgate.registry",
        "slm_toolgate.research",
        "slm_toolgate.security",
        "slm_toolgate.services",
        "slm_toolgate.ui.pages",
    }
    assert required.issubset(packages)
    project = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    assert project["project"]["version"] == "4.0.0-rc.1"
