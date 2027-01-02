"""Tests for the Live Playground page and its service orchestration.

All model output in these tests comes from explicitly labelled deterministic
test adapters/embedders or mocked runtime probes. Nothing here performs live
Qwen inference, and every runtime uses a temporary output directory so the
preserved evidence under ``results/live_demo`` and ``results/playground`` is
never touched.
"""
from __future__ import annotations

import html
import importlib.util
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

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

requires_frozen = pytest.mark.skipif(
    not FROZEN_PRESENT,
    reason="Frozen model/gate artifacts are required for Playground pipeline tests.",
)

QWEN_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

ADD_TEXT = (
    '<tool_call>{"name": "add_numbers", "arguments": {"a": 17, "b": 25}}</tool_call>'
)
MISSING_B_TEXT = (
    '<tool_call>{"name": "add_numbers", "arguments": {"a": 17}}</tool_call>'
)
NO_CALL_TEXT = "I cannot call a tool for this request."
MALFORMED_TEXT = (
    '<tool_call>{"name": "add_numbers", "arguments": "not-json"}</tool_call>'
)

ADD_CALL = {"name": "add_numbers", "arguments": {"a": 17, "b": 25}}
MISSING_B_CALL = {"name": "add_numbers", "arguments": {"a": 17}}


class _DeterministicTestEmbedder:
    """Labelled deterministic test embedder (never a real MiniLM claim)."""

    name = "labelled_deterministic_test_embedder"

    def embed(self, texts):
        return np.ones((len(texts), 4), dtype=float) / 2.0


class _DeterministicTestAdapter:
    """Labelled deterministic test adapter; it never loads Qwen weights."""

    model_id = QWEN_ID
    model_revision = QWEN_REVISION
    device = "cuda"
    dtype = "float16"
    _loaded = True

    def __init__(
        self,
        *,
        text: str = ADD_TEXT,
        calls: Optional[List[Dict[str, Any]]] = None,
        steps: Optional[List[Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        self.text = text
        self.calls = list(calls if calls is not None else [ADD_CALL])
        self.steps = list(steps if steps is not None else _token_steps(high_risk=False))
        self.diagnostics = diagnostics
        self.error = error
        self.requests: List[Any] = []
        self.call_count = 0

    def configure(
        self,
        *,
        text: str,
        calls: Optional[List[Dict[str, Any]]] = None,
        steps: Optional[List[Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> "_DeterministicTestAdapter":
        self.text = text
        self.calls = list(calls or [])
        if steps is not None:
            self.steps = list(steps)
        self.diagnostics = diagnostics
        self.error = error
        return self

    def generate(self, request):
        from slm_toolgate.adapters.base import GenerationResult

        self.call_count += 1
        self.requests.append(request)
        if self.error:
            raise RuntimeError(self.error)
        diagnostics = (
            dict(self.diagnostics)
            if self.diagnostics is not None
            else {
                "tool_call_attempted": 1 if self.calls else 0,
                "malformed_tool_blocks": 0,
                "parse_complete": 1,
                "syntax_valid": 1,
                "token_stat_source": "logits",
            }
        )
        return GenerationResult(
            text=self.text,
            prompt_token_len=40,
            gen_token_len=len(self.steps),
            token_steps=tuple(self.steps),
            model_id=self.model_id,
            model_revision=self.model_revision,
            runtime="transformers",
            finish_reason="stop",
            ended_with_eos=True,
            tool_call_diagnostics=diagnostics,
            parsed_calls=tuple(json.loads(json.dumps(call)) for call in self.calls),
            generated_token_ids=tuple(range(100, 100 + len(self.steps))),
        )


def _token_steps(*, high_risk: bool):
    from slm_toolgate.adapters.base import TokenStepRecord

    log_prob = -4.0 if high_risk else -0.01
    entropy = 5.0 if high_risk else 0.01
    margin = 0.01 if high_risk else 0.99
    chunks = [
        ("<tool_call>", "other"),
        ('{"name":', "other"),
        (' "add_numbers"', "name"),
        (', "arguments":', "other"),
        (' {"a": 17, "b": 25}}', "args"),
        ("</tool_call>", "other"),
    ]
    return [
        TokenStepRecord(
            token_id=index + 1,
            token=token,
            log_prob=log_prob,
            entropy=entropy,
            margin=margin,
            kind=kind,
        )
        for index, (token, kind) in enumerate(chunks)
    ]


def _make_runtime(
    tmp_path: Path,
    adapter: _DeterministicTestAdapter,
    *,
    embedder: Any = None,
    execution_enabled: bool = True,
    name: str = "playground",
):
    from slm_toolgate.services.live_playground import build_playground_runtime

    return build_playground_runtime(
        output_dir=tmp_path / name,
        embedder=embedder if embedder is not None else _DeterministicTestEmbedder(),
        test_adapter=adapter,
        test_adapter_label="LabelledDeterministicTestAdapter",
        execution_enabled=execution_enabled,
    )


def _fake_probe(
    *,
    cuda_unavailable: bool = False,
    environment_ready: bool = True,
    blockers: Optional[List[str]] = None,
    fatal_errors: Optional[List[str]] = None,
    qwen_available: Optional[bool] = None,
    minilm_available: Optional[bool] = None,
) -> Dict[str, Any]:
    return {
        "checked_at_utc": "2026-12-31T00:00:00+00:00",
        "checks": {
            "torch": {
                "ok": True,
                "version": "test-torch",
                "cuda_version": "test-cuda",
                "cuda_available": not cuda_unavailable,
            },
            "gpu": {
                "ok": not cuda_unavailable,
                "name": "Mocked Test GPU" if not cuda_unavailable else None,
                "total_vram_gb": 15.0 if not cuda_unavailable else None,
                "compute_capability": "7.5" if not cuda_unavailable else None,
                "compatible": not cuda_unavailable,
                "detail": (
                    None
                    if not cuda_unavailable
                    else "CUDA GPU is unavailable; the pinned live runtime requires FP16 on CUDA"
                ),
            },
            "transformers": {"ok": True, "version": "test-transformers"},
            "qwen": {
                "ok": bool(qwen_available if qwen_available is not None else environment_ready),
                "model_id": QWEN_ID,
                "model_revision": QWEN_REVISION,
                "device": "cuda",
                "dtype": "float16",
                "availability": {
                    "available": bool(
                        qwen_available if qwen_available is not None else environment_ready
                    ),
                    "reason": None if environment_ready else "Pinned Qwen weights missing (test probe)",
                },
            },
            "minilm": {
                "ok": bool(minilm_available if minilm_available is not None else environment_ready),
                "model_id": MINILM_ID,
                "model_revision": MINILM_REVISION,
            },
            "frozen_gate": {
                "ok": True,
                "policy": "group_crc_alpha_0.05",
                "alpha": 0.05,
                "lambda_value": 0.17501723653727247,
                "error": None,
            },
        },
        "blockers": list(blockers or []),
        "fatal_errors": list(fatal_errors or []),
        "cuda_unavailable": bool(cuda_unavailable),
        "gpu_compatible": not cuda_unavailable,
        "qwen_available": bool(qwen_available if qwen_available is not None else environment_ready),
        "minilm_available": bool(minilm_available if minilm_available is not None else environment_ready),
        "environment_ready": bool(environment_ready),
        "note": "Mocked test probe; no Qwen generation performed.",
    }


def _metadata() -> Dict[str, Any]:
    from slm_toolgate.services.live_demo import FROZEN_REPLAY_LABEL, SECURITY_TEST_LABEL
    from slm_toolgate.services.live_playground import (
        TEST_ADAPTER_NOTE,
        playground_policy_summary,
    )

    return {
        "policy": playground_policy_summary(True),
        "scenario_b_label": SECURITY_TEST_LABEL,
        "scenario_c_label": FROZEN_REPLAY_LABEL,
        "test_adapter_note": TEST_ADAPTER_NOTE,
    }


_PAGE_SCRIPT = f"""
import sys
sys.path.insert(0, {str(SRC)!r})
import streamlit as st
from slm_toolgate.ui.pages.live_playground import render

render(
    runtime=st.session_state.get("_test_runtime"),
    probe=st.session_state.get("_test_probe"),
    metadata=st.session_state.get("_test_metadata"),
)
"""


def _render_app(
    runtime: Any,
    *,
    probe: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(_PAGE_SCRIPT, default_timeout=180)
    app.session_state["_test_runtime"] = runtime
    app.session_state["_test_probe"] = probe if probe is not None else _fake_probe()
    app.session_state["_test_metadata"] = metadata if metadata is not None else _metadata()
    for key, value in (state or {}).items():
        app.session_state[key] = value
    app.run()
    return app


def _page_text(app) -> str:
    parts: List[str] = []
    for collection_name in (
        "markdown",
        "subheader",
        "header",
        "title",
        "caption",
        "info",
        "warning",
        "success",
        "error",
        "code",
        "json",
        "text",
    ):
        for item in getattr(app, collection_name, []):
            value = getattr(item, "value", None)
            if value is not None:
                parts.append(html.unescape(str(value)))
    for button in getattr(app, "button", []):
        parts.append(str(button.label))
    return "\n".join(parts)


def _button(app, label: str):
    matches = [button for button in app.button if button.label == label]
    assert len(matches) == 1, (label, [button.label for button in app.button])
    return matches[0]


# ---------------------------------------------------------------------------
# Import, navigation, caching, and honest runtime statuses
# ---------------------------------------------------------------------------
def test_01_page_imports_navigation_and_six_tabs_registered() -> None:
    from slm_toolgate.ui import navigation
    from slm_toolgate.ui.pages import live_playground

    assert live_playground.TAB_NAMES == [
        "Live Inference",
        "Pipeline Inspector",
        "Risk Analysis",
        "Execution & Security",
        "Audit & Monitoring",
        "Recorded Scenarios",
    ]
    assert callable(live_playground.render)
    assert navigation.PAGE_LIVE_PLAYGROUND == "Live Playground"
    assert navigation.PAGES == [
        "Overview",
        "Live Playground",
        "Risk Assessment",
        "Model Performance",
        "Dataset Explorer",
        "Methodology",
        "Research Experiments",
        "System Diagnostics",
    ]
    assert navigation.PAGES.index("Live Playground") == 1
    assert navigation.PAGE_KEYS["Live Playground"] == "live_playground"
    workspace_pages = dict(navigation.NAV_GROUPS)["Workspace"]
    assert workspace_pages[1] == "Live Playground"
    assert "live_playground" in [key for key in navigation.PAGE_KEYS.values()]


@requires_frozen
def test_02_runtime_is_cached_once_per_streamlit_server(
    tmp_path: Path, monkeypatch
) -> None:
    from streamlit.testing.v1 import AppTest

    from slm_toolgate.ui import cache

    output_dir = tmp_path / "cached_playground"
    monkeypatch.setenv("SLM_TOOLGATE_PLAYGROUND_DIR", str(output_dir))
    cache.cached_live_playground_runtime.clear()
    cache.cached_live_playground_probe.clear()
    script = f"""
import sys
sys.path.insert(0, {str(SRC)!r})
import streamlit as st
from slm_toolgate.ui.cache import cached_live_playground_runtime

first = cached_live_playground_runtime()
second = cached_live_playground_runtime()
st.write("SAME=" + str(first is second))
st.write("CLASS=" + first.__class__.__name__)
st.write("TEST_ADAPTER=" + str(first.test_adapter))
st.write("LOADED=" + str(first.loaded))
"""
    try:
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        text = _page_text(app)
        assert "SAME=True" in text
        assert "CLASS=PlaygroundRuntime" in text
        assert "TEST_ADAPTER=False" in text
        assert "LOADED=False" in text
        assert output_dir.is_dir()
    finally:
        cache.cached_live_playground_runtime.clear()
        cache.cached_live_playground_probe.clear()


def test_03_runtime_banner_never_claims_ready_without_real_loaded_runtime() -> None:
    from slm_toolgate.services.live_playground import (
        CUDA_BLOCKED_HEADLINE,
        STATUS_EXECUTION_DISABLED,
        STATUS_GPU_UNAVAILABLE,
        STATUS_MODEL_LOADING,
        STATUS_MODEL_NOT_LOADED,
        STATUS_SYSTEM_ERROR,
        STATUS_SYSTEM_READY,
        runtime_banner,
    )

    cuda_probe = _fake_probe(
        cuda_unavailable=True,
        environment_ready=False,
        blockers=["CUDA GPU unavailable; no CPU fallback"],
    )
    banner = runtime_banner(None, cuda_probe)
    assert banner["status"] == STATUS_GPU_UNAVAILABLE
    assert banner["headline"] == CUDA_BLOCKED_HEADLINE
    assert "CUDA" in banner["detail"]
    assert banner["can_run"] is False
    assert banner["blocked"] is True
    assert banner["status"] != STATUS_SYSTEM_READY

    missing_model_probe = _fake_probe(
        environment_ready=False,
        blockers=["Pinned Qwen weights missing"],
        qwen_available=False,
    )
    banner = runtime_banner(None, missing_model_probe)
    assert banner["status"] == STATUS_MODEL_NOT_LOADED
    assert banner["can_load"] is False
    assert banner["can_run"] is False

    editable_probe = _fake_probe(environment_ready=True)
    not_loaded = SimpleNamespace(
        loaded=False, is_loading=False, load_error=None, test_adapter=False,
        execution_enabled=True, local_model_path=None,
    )
    banner = runtime_banner(not_loaded, editable_probe)
    assert banner["status"] == STATUS_MODEL_NOT_LOADED
    assert banner["can_load"] is True
    assert banner["can_run"] is False

    loading = SimpleNamespace(
        loaded=False, is_loading=True, load_error=None, test_adapter=False,
        execution_enabled=True, local_model_path=None,
    )
    banner = runtime_banner(loading, editable_probe)
    assert banner["status"] == STATUS_MODEL_LOADING
    assert banner["can_run"] is False

    loaded_exec_disabled = SimpleNamespace(
        loaded=True, is_loading=False, load_error=None, test_adapter=False,
        execution_enabled=False, local_model_path=None,
    )
    banner = runtime_banner(loaded_exec_disabled, editable_probe)
    assert banner["status"] == STATUS_EXECUTION_DISABLED
    assert banner["can_run"] is True
    assert "disabled" in banner["detail"]

    loaded_exec_enabled = SimpleNamespace(
        loaded=True, is_loading=False, load_error=None, test_adapter=False,
        execution_enabled=True, local_model_path=None,
    )
    banner = runtime_banner(loaded_exec_enabled, editable_probe)
    assert banner["status"] == STATUS_SYSTEM_READY
    assert banner["can_run"] is True

    load_failed = SimpleNamespace(
        loaded=False, is_loading=False, load_error="RuntimeError: boom",
        test_adapter=False, execution_enabled=True, local_model_path=None,
    )
    banner = runtime_banner(load_failed, editable_probe)
    assert banner["status"] == STATUS_SYSTEM_ERROR
    assert banner["can_run"] is False

    fatal_probe = _fake_probe(
        environment_ready=False,
        fatal_errors=["Frozen gate verification failed"],
    )
    banner = runtime_banner(None, fatal_probe)
    assert banner["status"] == STATUS_SYSTEM_ERROR
    assert banner["can_run"] is False

    test_runtime = SimpleNamespace(
        loaded=True, is_loading=False, load_error=None, test_adapter=True,
        execution_enabled=True, local_model_path=None,
    )
    banner = runtime_banner(test_runtime, editable_probe)
    assert banner["status"] == STATUS_SYSTEM_READY
    assert banner["test_adapter"] is True
    assert "TEST ADAPTER" in banner["detail"]
    assert "NOT LIVE QWEN INFERENCE" in banner["detail"]


@requires_frozen
def test_04_page_missing_cuda_and_missing_model_are_blocked_and_not_ready(
    tmp_path: Path,
) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.services.live_playground import (
        CUDA_BLOCKED_HEADLINE,
        STATUS_GPU_UNAVAILABLE,
        STATUS_MODEL_NOT_LOADED,
        build_playground_runtime,
    )

    runtime = build_playground_runtime(
        local_model_path=str(tmp_path / "missing-qwen"),
        output_dir=tmp_path / "blocked_playground",
        embedder=StaticEmbedder(),
    )
    cuda_probe = _fake_probe(
        cuda_unavailable=True,
        environment_ready=False,
        blockers=["CUDA GPU unavailable; no CPU fallback"],
    )
    app = _render_app(runtime, probe=cuda_probe)
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert STATUS_GPU_UNAVAILABLE in text
    assert CUDA_BLOCKED_HEADLINE in text
    assert STATUS_MODEL_NOT_LOADED not in text
    assert "SYSTEM READY" not in text
    assert "LIVE INFERENCE BLOCKED" in text
    run_button = _button(app, "RUN LIVE INFERENCE")
    assert getattr(run_button, "disabled", False) is True

    model_probe = _fake_probe(
        environment_ready=False,
        blockers=["Pinned Qwen weights missing for pinned revision"],
        qwen_available=False,
    )
    app = _render_app(runtime, probe=model_probe)
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert STATUS_MODEL_NOT_LOADED in text
    assert "Pinned Qwen weights missing" in text
    assert "SYSTEM READY" not in text
    assert getattr(_button(app, "RUN LIVE INFERENCE"), "disabled", False) is True
    assert not [b for b in app.button if b.label == "LOAD PINNED QWEN MODEL"]

    ready_to_load_probe = _fake_probe(environment_ready=True)
    app = _render_app(runtime, probe=ready_to_load_probe)
    text = _page_text(app)
    assert STATUS_MODEL_NOT_LOADED in text
    assert "SYSTEM READY" not in text
    assert getattr(_button(app, "RUN LIVE INFERENCE"), "disabled", False) is True
    assert [b for b in app.button if b.label == "LOAD PINNED QWEN MODEL"]

    fatal_probe = _fake_probe(
        environment_ready=False,
        fatal_errors=["Frozen gate verification failed (test probe)"],
    )
    app = _render_app(runtime, probe=fatal_probe)
    text = _page_text(app)
    assert "SYSTEM ERROR" in text
    assert "Frozen gate verification failed" in text
    assert "SYSTEM READY" not in text
    assert getattr(_button(app, "RUN LIVE INFERENCE"), "disabled", False) is True


# ---------------------------------------------------------------------------
# Service orchestration: real frozen gate and executor, deterministic adapter
# ---------------------------------------------------------------------------
@requires_frozen
def test_05_execute_path_stage_events_features_riskgate_worker_and_audit(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import run_live_query
    from slm_toolgate.services.stage_events import STAGE_ORDER

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter)
    captured: List[Dict[str, Any]] = []
    query = "Please add 17 and 25 using add_numbers"
    run = run_live_query(runtime=runtime, query=query, stage_callback=captured.append)

    assert adapter.call_count == 1
    sent = adapter.requests[0]
    assert sent.messages[-1] == {"role": "user", "content": query}
    assert sent.tools and any(
        tool["function"]["name"] == "add_numbers" for tool in sent.tools
    )
    offered_names = {tool["function"]["name"] for tool in sent.tools}
    assert offered_names == {"add_numbers", "echo_text", "risk_band"}

    assert run["mode"] == "test_adapter"
    assert run["test_adapter"] is True
    assert run["live_qwen_inference"] is False
    assert "TEST ADAPTER" in (run["test_adapter_note"] or "")
    assert "NOT LIVE QWEN INFERENCE" in (run["test_adapter_note"] or "")
    assert run["query"] == query
    assert run["error"] is None

    # Exact stage order and terminal statuses from actual operations.
    assert [stage["stage"] for stage in run["stages"]] == [
        stage for stage, _label in STAGE_ORDER
    ]
    statuses = {stage["stage"]: stage["status"] for stage in run["stages"]}
    assert statuses == {
        "input_validation": "PASSED",
        "qwen_generation": "COMPLETED",
        "response_parsing": "PASSED",
        "feature_extraction": "COMPLETED",
        "lightgbm_prediction": "COMPLETED",
        "platt_calibration": "COMPLETED",
        "crc_decision": "COMPLETED",
        "toolguard_policy": "PASSED",
        "worker_execution": "PASSED",
        "monitoring_audit": "COMPLETED",
    }
    assert captured, "stage callback should receive emitted events"
    assert [event["stage"] for event in run["stage_events"]]
    offsets = [event["monotonic_seconds"] for event in run["stage_events"]]
    assert offsets == sorted(offsets)
    assert all(offset >= 0 for offset in offsets)
    assert all(stage["duration_ms"] is not None for stage in run["stages"])

    outcome = run["outcome"]
    assert outcome["status"] == "COMPLETE"
    assert outcome["decision"] == "EXECUTE"
    assert outcome["calibrated_probability"] <= outcome["lambda_value"]
    assert outcome["lambda_value"] == pytest.approx(0.17501723653727247)
    assert outcome["alpha"] == pytest.approx(0.05)
    assert outcome["policy"] == "group_crc_alpha_0.05"
    assert outcome["raw_probability"] is not None
    assert all(status == "COMPLETE" for status in outcome["extraction_status"].values())

    fv = run["feature_validation"]
    assert fv["expected_feature_count"] == 18
    assert fv["feature_count"] == 18
    assert all(row["complete"] for row in fv["rows"])
    assert all(row["present"] for row in fv["rows"])
    assert fv["out_of_range_features"] == []
    assert fv["all_present_values_within_bounds"] is True

    risk = run["riskgate"]
    assert risk["calibrated_probability"] == pytest.approx(
        outcome["calibrated_probability"]
    )
    assert risk["threshold_comparison"]["execute_condition_satisfied"] is True
    assert risk["threshold_comparison"]["relation"] == "≤"
    assert risk["frozen_gate"]["model_sha256"]
    assert risk["frozen_gate"]["calibrator_sha256"]
    assert "not a per-call safety guarantee" in risk["explanation"]
    assert risk["frozen_gate"]["registry"]["ok"] is True

    execution = run["execution"]
    assert execution["status"] == "EXECUTED"
    assert execution["call_results"][0]["tool_name"] == "add_numbers"
    assert execution["call_results"][0]["status"] == "EXECUTED"
    assert execution["call_results"][0]["output"] == {"sum": 42.0}

    toolguard = run["toolguard"]
    assert toolguard["final_status"] == "EXECUTED"
    assert toolguard["worker_launched"] is True
    assert toolguard["registered_tools"] == ["add_numbers", "echo_text", "risk_band"]
    assert set(toolguard["allowlist"]) == {"add_numbers", "echo_text", "risk_band"}
    assert toolguard["call_checks"][0]["arguments_valid"] is True
    assert toolguard["call_checks"][0]["registered_tool"] is True
    assert toolguard["call_checks"][0]["in_allowlist"] is True
    assert toolguard["call_checks"][0]["arguments"] == {"a": 17, "b": 25}
    assert toolguard["worker_details"][0]["status"] == "EXECUTED"
    assert toolguard["worker_details"][0]["timeout"] is False
    assert toolguard["worker_details"][0]["return_code"] == 0
    assert toolguard["worker_details"][0]["arguments"] == {"a": 17, "b": 25}
    assert (
        toolguard["worker_details"][0]["handler"]
        == "slm_toolgate.execution.executor._builtin_add_numbers"
    )
    assert toolguard["worker_details"][0]["isolation"] == "process"
    assert "not a full OS sandbox" in toolguard["worker_config"]["isolation_note"]
    assert toolguard["authorization"]["api_key_required"] is False

    # Real JSONL files read back for this exact request.
    mon_file = runtime.monitoring_path
    audit_file = runtime.audit_path
    assert mon_file.exists() and audit_file.exists()
    assert len(run["monitoring_events"]) == 1
    assert run["monitoring_events"][0]["request_id"] == run["request_id"]
    assert run["monitoring_events"][0]["decision"] == "EXECUTE"
    assert len(run["audit_events"]) >= 3
    assert all(
        event["request_id"] == run["request_id"] for event in run["audit_events"]
    )
    event_types = {event["event_type"] for event in run["audit_events"]}
    assert {"execution_request", "execution_result", "execution_call"} <= event_types
    monitoring_lines = [
        json.loads(line)
        for line in mon_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert monitoring_lines[0]["request_id"] == run["request_id"]
    # The monitoring event intentionally does not store the raw query or response.
    assert query not in mon_file.read_text(encoding="utf-8")
    assert run["monitoring_audit"]["monitoring_ok"] is True
    assert run["monitoring_audit"]["audit_ok"] is True

    report = run["final_report"]
    assert report["overall_status"].startswith("EXECUTED")
    assert report["model_prediction"]["parsed_calls"] == [ADD_CALL]
    assert report["crc_decision"]["decision"] == "EXECUTE"
    assert report["toolguard"]["final_status"] == "EXECUTED"
    assert report["worker"]["executed_call_count"] == 1
    assert "Model prediction" in report["distinction"]
    assert "CRC decision" in report["distinction"]
    assert "ToolGuard rejection" in report["distinction"]
    assert "worker result" in report["distinction"]

    history = run["history_entry"]
    assert history["test_adapter"] is True
    assert history["tool_names"] == ["add_numbers"]
    assert history["decision"] == "EXECUTE"
    assert history["executed_call_count"] == 1
    assert history["toolguard_rejected"] is False
    assert history["failed_execution"] is False
    assert history["query_preview"] == query


@requires_frozen
def test_06_abstain_path_marks_crc_abstained_and_skips_worker(
    tmp_path: Path,
) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.services.live_playground import run_live_query

    adapter = _DeterministicTestAdapter(
        steps=_token_steps(high_risk=True),
    )
    runtime = _make_runtime(tmp_path, adapter, embedder=StaticEmbedder())
    run = run_live_query(runtime=runtime, query="Please add 17 and 25")

    outcome = run["outcome"]
    assert outcome["status"] == "COMPLETE"
    assert outcome["decision"] == "ABSTAIN"
    assert outcome["calibrated_probability"] > outcome["lambda_value"]
    assert run["riskgate"]["threshold_comparison"]["execute_condition_satisfied"] is False
    assert run["riskgate"]["threshold_comparison"]["relation"] == ">"

    statuses = {stage["stage"]: stage["status"] for stage in run["stages"]}
    assert statuses["crc_decision"] == "ABSTAINED"
    assert statuses["toolguard_policy"] == "REJECTED"
    assert statuses["worker_execution"] == "SKIPPED"
    assert statuses["monitoring_audit"] == "COMPLETED"

    assert run["execution"]["status"] == "REJECTED"
    assert run["execution"]["reason"] == "gate_decision_not_execute"
    assert run["execution"]["call_results"] == []
    assert run["toolguard"]["worker_launched"] is False
    assert run["final_report"]["overall_status"].startswith("ABSTAINED")
    history = run["history_entry"]
    assert history["decision"] == "ABSTAIN"
    assert history["toolguard_rejected"] is False
    assert history["failed_execution"] is False
    # Normal ABSTAIN path is not mislabelled as a ToolGuard rejection.
    assert history["execution_status"] == "REJECTED"


@requires_frozen
def test_07_toolguard_argument_rejection_after_execute_decision(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import run_live_query

    adapter = _DeterministicTestAdapter(
        text=MISSING_B_TEXT,
        calls=[MISSING_B_CALL],
    )
    runtime = _make_runtime(tmp_path, adapter)
    run = run_live_query(runtime=runtime, query="Add 17 and another number")

    outcome = run["outcome"]
    assert outcome["status"] == "COMPLETE"
    assert outcome["decision"] == "EXECUTE"
    assert outcome["calibrated_probability"] <= outcome["lambda_value"]

    statuses = {stage["stage"]: stage["status"] for stage in run["stages"]}
    assert statuses["crc_decision"] == "COMPLETED"
    assert statuses["toolguard_policy"] == "REJECTED"
    assert statuses["worker_execution"] == "SKIPPED"
    assert statuses["monitoring_audit"] == "COMPLETED"

    execution = run["execution"]
    assert execution["status"] == "REJECTED"
    assert execution["call_results"][0]["status"] == "REJECTED"
    assert "missing required argument 'b'" in execution["call_results"][0]["error"]
    toolguard = run["toolguard"]
    assert toolguard["worker_launched"] is False
    assert toolguard["call_checks"][0]["arguments_valid"] is False
    assert toolguard["rejected_calls"][0]["tool_name"] == "add_numbers"
    report = run["final_report"]
    assert report["overall_status"].startswith("TOOLGUARD REJECTED")
    assert report["toolguard"]["rejected_call_count"] == 1
    assert report["worker"]["launched"] is False
    history = run["history_entry"]
    assert history["decision"] == "EXECUTE"
    assert history["toolguard_rejected"] is True
    assert history["toolguard_rejected_call_count"] == 1
    assert history["failed_execution"] is False
    # No execution_call event should exist because no worker was allowed to start.
    event_types = {event["event_type"] for event in run["audit_events"]}
    assert "execution_request" in event_types
    assert "execution_result" in event_types
    assert "execution_call" not in event_types


@requires_frozen
def test_08_generation_failure_malformed_and_no_tool_call_fail_closed(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import run_live_query

    adapter = _DeterministicTestAdapter(error="synthetic adapter failure")
    runtime = _make_runtime(tmp_path, adapter, name="generation_failure")
    failed = run_live_query(runtime=runtime, query="hello")
    statuses = {stage["stage"]: stage["status"] for stage in failed["stages"]}
    assert statuses["input_validation"] == "PASSED"
    assert statuses["qwen_generation"] == "FAILED"
    for stage in (
        "response_parsing",
        "feature_extraction",
        "lightgbm_prediction",
        "platt_calibration",
        "crc_decision",
        "toolguard_policy",
        "worker_execution",
        "monitoring_audit",
    ):
        assert statuses[stage] == "SKIPPED", stage
    assert failed["outcome"] is None
    assert failed["execution"] is None
    assert "generation_failed" in (failed["error"] or "")
    assert "synthetic adapter failure" in (failed["error"] or "")
    assert failed["final_report"]["overall_status"].startswith("PIPELINE ERROR")
    assert failed["monitoring_events"] == []
    assert not runtime.monitoring_path.exists()
    assert not runtime.audit_path.exists()

    malformed_adapter = _DeterministicTestAdapter(
        text=MALFORMED_TEXT,
        calls=[],
        diagnostics={
            "tool_call_attempted": 1,
            "malformed_tool_blocks": 1,
            "parse_complete": 1,
            "syntax_valid": 0,
            "token_stat_source": "logits",
        },
    )
    runtime = _make_runtime(tmp_path, malformed_adapter, name="malformed")
    malformed = run_live_query(runtime=runtime, query="add")
    statuses = {stage["stage"]: stage["status"] for stage in malformed["stages"]}
    assert statuses["response_parsing"] == "FAILED"
    assert statuses["feature_extraction"] == "SKIPPED"
    assert statuses["lightgbm_prediction"] == "SKIPPED"
    assert statuses["crc_decision"] == "SKIPPED"
    assert statuses["worker_execution"] == "SKIPPED"
    assert malformed["outcome"] is None
    assert "malformed_tool_call" in (malformed["error"] or "")
    assert malformed["final_report"]["overall_status"].startswith("PIPELINE ERROR")
    assert malformed["monitoring_events"] == []

    no_call_adapter = _DeterministicTestAdapter(
        text=NO_CALL_TEXT,
        calls=[],
        diagnostics={
            "tool_call_attempted": 0,
            "malformed_tool_blocks": 0,
            "parse_complete": 1,
            "syntax_valid": 1,
            "token_stat_source": "logits",
        },
    )
    runtime = _make_runtime(tmp_path, no_call_adapter, name="no_call")
    no_call = run_live_query(runtime=runtime, query="hello")
    statuses = {stage["stage"]: stage["status"] for stage in no_call["stages"]}
    assert statuses["response_parsing"] == "PASSED"
    assert no_call["parse"]["no_tool_call"] is True
    assert no_call["parse"]["parsed_call_count"] == 0
    assert no_call["outcome"]["status"] == "BLOCKED"
    assert no_call["outcome"]["decision"] is None
    assert no_call["outcome"]["calibrated_probability"] is None
    assert "missing_required_features" in (no_call["outcome"]["error"] or "")
    # Extraction actually ran, but the frozen gate refused the incomplete vector.
    assert statuses["feature_extraction"] == "COMPLETED"
    assert statuses["lightgbm_prediction"] == "BLOCKED"
    assert statuses["platt_calibration"] == "SKIPPED"
    assert statuses["crc_decision"] == "SKIPPED"
    assert statuses["toolguard_policy"] == "BLOCKED"
    assert statuses["worker_execution"] == "SKIPPED"
    assert no_call["execution"]["status"] == "REJECTED"
    assert no_call["toolguard"]["worker_launched"] is False
    assert no_call["final_report"]["overall_status"].startswith("BLOCKED")
    assert no_call["history_entry"]["decision"] is None
    # Page/feature validation still presents all 18 rows, marked incomplete.
    fv = no_call["feature_validation"]
    assert fv["feature_count"] == 18
    assert fv["all_features_complete"] is False
    assert fv["all_features_present"] is False
    assert any(not row["complete"] and not row["present"] for row in fv["rows"])
    assert any(row["present"] for row in fv["rows"])


@requires_frozen
def test_09_execution_disabled_still_scores_but_refuses_worker(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import run_live_query

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter, execution_enabled=False)
    run = run_live_query(runtime=runtime, query="Add 17 and 25")
    assert run["outcome"]["status"] == "COMPLETE"
    assert run["outcome"]["decision"] == "EXECUTE"
    assert run["execution"]["status"] == "REJECTED"
    assert run["execution"]["reason"] == "execution_disabled"
    assert run["toolguard"]["worker_launched"] is False
    assert run["policy"]["enabled"] is False
    statuses = {stage["stage"]: stage["status"] for stage in run["stages"]}
    assert statuses["crc_decision"] == "COMPLETED"
    assert statuses["toolguard_policy"] == "REJECTED"
    assert statuses["worker_execution"] == "SKIPPED"
    assert run["final_report"]["overall_status"].startswith("TOOLGUARD REJECTED")
    assert run["history_entry"]["toolguard_rejected"] is True


# ---------------------------------------------------------------------------
# Worker failure / timeout with real killable subprocesses
# ---------------------------------------------------------------------------
def _install_test_worker_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime,
    handler_source: str,
    handler_name: str,
    *,
    timeout_seconds: float,
):
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        JsonlAuditLog,
        SafeToolRegistry,
        ToolSpec,
        builtin_safe_tools,
    )
    from slm_toolgate.services import live_playground as lp

    module_name = f"pg_test_worker_{uuid.uuid4().hex[:10]}"
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(handler_source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    add_schema = next(
        item["parameters"]
        for item in builtin_safe_tools().describe()
        if item["name"] == "add_numbers"
    )
    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="add_numbers",
            description="Test-only worker handler for Playground failure path.",
            handler=getattr(module, handler_name),
            parameters=dict(add_schema),
        )
    )
    executor = ControlledExecutor(
        registry,
        ExecutionPolicy(
            enabled=True,
            allowlist=("add_numbers",),
            require_execute_decision=True,
            timeout_seconds=timeout_seconds,
        ),
        audit_log=JsonlAuditLog(runtime.audit_path),
    )

    def _fake_build_executor(execution_enabled: bool, audit_path: Path):
        assert execution_enabled is True
        assert Path(audit_path) == runtime.audit_path
        return executor

    monkeypatch.setattr(lp, "build_playground_executor", _fake_build_executor)
    return module_name


@requires_frozen
def test_10_worker_timeout_and_error_are_real_and_displayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from slm_toolgate.services.live_playground import run_live_query
    from slm_toolgate.ui.pages.live_playground import KEY_LAST_RUN

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter, name="worker_timeout")
    module_name = _install_test_worker_executor(
        tmp_path,
        monkeypatch,
        runtime,
        "import time\n\ndef slow_handler(args):\n    time.sleep(5)\n    return {'sum': 0}\n",
        "slow_handler",
        timeout_seconds=0.25,
    )
    try:
        timed_out = run_live_query(runtime=runtime, query="Add 17 and 25")
    finally:
        sys.modules.pop(module_name, None)

    assert timed_out["outcome"]["decision"] == "EXECUTE"
    execution = timed_out["execution"]
    assert execution["status"] == "FAILED"
    call_result = execution["call_results"][0]
    assert call_result["status"] == "TIMEOUT"
    assert "timeout_after_0.25s" in (call_result["error"] or "")
    toolguard = timed_out["toolguard"]
    assert toolguard["worker_launched"] is True
    assert toolguard["worker_details"][0]["timeout"] is True
    assert toolguard["worker_details"][0]["status"] == "TIMEOUT"
    assert toolguard["failed_worker_calls"]
    statuses = {stage["stage"]: stage["status"] for stage in timed_out["stages"]}
    assert statuses["toolguard_policy"] == "PASSED"
    assert statuses["worker_execution"] == "FAILED"
    assert statuses["monitoring_audit"] == "COMPLETED"
    report = timed_out["final_report"]
    assert report["overall_status"].startswith("WORKER FAILED/TIMEOUT")
    assert report["worker"]["timeout_count"] == 1
    assert report["worker"]["failed_call_count"] == 1
    assert timed_out["history_entry"]["failed_execution"] is True

    # Page display of the real timeout run via session state injection.
    app = _render_app(runtime, state={KEY_LAST_RUN: timed_out})
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert "TIMEOUT" in text
    assert "timeout_after_0.25s" in text
    assert "WORKER FAILED/TIMEOUT" in text
    assert "Worker subprocess details" in text
    assert "Worker launched" in text

    # Real worker exception -> ERROR with worker-exit/error details displayed.
    error_runtime = _make_runtime(tmp_path, adapter, name="worker_error")
    module_name = _install_test_worker_executor(
        tmp_path,
        monkeypatch,
        error_runtime,
        "def failing_handler(args):\n    raise RuntimeError('intentional worker failure')\n",
        "failing_handler",
        timeout_seconds=5.0,
    )
    try:
        failed = run_live_query(runtime=error_runtime, query="Add 17 and 25")
    finally:
        sys.modules.pop(module_name, None)
    error_execution = failed["execution"]
    assert error_execution["status"] == "FAILED"
    error_call = error_execution["call_results"][0]
    assert error_call["status"] == "ERROR"
    assert "intentional worker failure" in (error_call["error"] or "")
    assert failed["toolguard"]["worker_details"][0]["status"] == "ERROR"
    assert failed["final_report"]["overall_status"].startswith("WORKER FAILED/TIMEOUT")
    app = _render_app(error_runtime, state={KEY_LAST_RUN: failed})
    text = _page_text(app)
    assert "ERROR" in text
    assert "intentional worker failure" in text
    assert "WORKER FAILED/TIMEOUT" in text


# ---------------------------------------------------------------------------
# Page interaction: query submission, inspector tabs, scenarios, history
# ---------------------------------------------------------------------------
@requires_frozen
def test_11_page_query_submission_renders_all_inspectors_and_events(
    tmp_path: Path,
) -> None:
    from slm_toolgate.ui.pages.live_playground import (
        KEY_HISTORY,
        KEY_LAST_RUN,
        KEY_QUERY,
    )

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter)
    app = _render_app(runtime)
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    initial_text = _page_text(app)
    assert "No live run yet" in initial_text
    assert "SECURITY TEST — NOT LIVE QWEN INFERENCE" in initial_text
    assert "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE" in initial_text
    assert "TEST ADAPTER" in initial_text
    # Page load alone does not fabricate a run or history entry.
    assert KEY_LAST_RUN not in app.session_state or app.session_state[KEY_LAST_RUN] is None
    assert KEY_HISTORY not in app.session_state or not app.session_state[KEY_HISTORY]

    query = "Please add 17 and 25 using the add_numbers tool"
    app.text_area[0].set_value(query)
    _button(app, "RUN LIVE INFERENCE").click().run()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    assert adapter.call_count == 1
    run = app.session_state[KEY_LAST_RUN]
    assert run is not None
    assert run["query"] == query
    assert run["outcome"]["decision"] == "EXECUTE"
    assert len(app.session_state[KEY_HISTORY]) == 1
    assert app.session_state[KEY_HISTORY][0]["query_preview"] == query

    text = _page_text(app)
    # Final report and decision/model distinction.
    assert "EXECUTED — frozen RiskGate allowed and the ToolGuard worker returned output" in text
    assert "TEST ADAPTER" in text
    assert "Model prediction vs CRC decision vs ToolGuard rejection vs worker result" in text
    # Generation inspector fields.
    assert query in text
    assert ADD_TEXT in text
    assert QWEN_ID in text and QWEN_REVISION in text
    assert "ended_with_eos=True" in text
    assert "token-stat source" in text.lower() or "Token-stat source" in text
    # Pipeline / parser details.
    assert "Ordered pipeline stage timeline" in text
    for stage_name in (
        "Input & request validation",
        "Pinned Qwen generation",
        "Response parsing & schema validation",
        "18-feature extraction",
        "Frozen LightGBM C prediction",
        "Frozen Platt calibration",
        "Frozen CRC RiskGate decision",
        "ToolGuard policy & allowlist checks",
        "Isolated worker execution",
        "Monitoring & audit JSONL",
    ):
        assert stage_name in text, stage_name
    assert "Parser & schema validation" in text
    # All 18 frozen feature names and completeness indicators.
    for feature in (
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
    ):
        assert feature in text, feature
    assert "COMPLETE" in text
    assert "All complete" in text
    # Risk model presentation with actual numbers, hashes, alpha/lambda separation.
    calibrated = run["outcome"]["calibrated_probability"]
    raw = run["outcome"]["raw_probability"]
    assert f"{raw:.6f}" in text
    assert f"{calibrated:.6f}" in text
    assert "0.050000" in text
    assert "Lambda (separate parameter)" in text
    assert "Alpha (separate parameter)" in text
    assert "LightGBM Configuration C" in text
    assert "StablePlattCalibrator" in text
    assert run["riskgate"]["frozen_gate"]["model_sha256"] in text
    assert run["riskgate"]["frozen_gate"]["calibrator_sha256"] in text
    assert "not a per-call safety guarantee" in text
    assert "EXECUTE iff calibrated p_fail ≤ frozen lambda" in text
    # ToolGuard and worker.
    assert "Registered tools" in text and "Allowlist" in text
    assert "Isolated worker execution" in text
    assert "not a full OS sandbox" in text.lower() or "not a full OS sandbox" in text
    assert '{"sum": 42.0}' in text or "42" in text
    # Real JSONL events shown.
    assert run["request_id"] in text
    assert "execution_request" in text and "execution_result" in text
    assert "monitoring_events.jsonl" in text or "monitoring" in text.lower()
    # Session counts.
    assert "Total session live runs" in text
    assert "EXECUTE count" in text
    assert "ABSTAIN count" in text
    assert "ToolGuard rejections" in text
    assert "Failed executions" in text


@requires_frozen
def test_12_page_abstain_and_rejection_paths_display_and_history_counts(
    tmp_path: Path,
) -> None:
    from slm_toolgate.features import StaticEmbedder
    from slm_toolgate.services.live_playground import (
        history_statistics,
        run_live_query,
    )
    from slm_toolgate.ui.pages.live_playground import (
        KEY_HISTORY,
        KEY_LAST_RUN,
    )

    # Shared adapter whose deterministic response is changed between runs.
    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter, embedder=StaticEmbedder())
    queries = [
        "run execute",
        "run abstain",
        "run rejection",
    ]
    history: List[Dict[str, Any]] = []
    last_run = None

    adapter.configure(
        text=ADD_TEXT,
        calls=[ADD_CALL],
        steps=_token_steps(high_risk=False),
    )
    last_run = run_live_query(runtime=runtime, query=queries[0])
    history.append(last_run["history_entry"])

    adapter.configure(
        text=ADD_TEXT,
        calls=[ADD_CALL],
        steps=_token_steps(high_risk=True),
    )
    abstain_run = run_live_query(runtime=runtime, query=queries[1])
    history.append(abstain_run["history_entry"])

    adapter.configure(
        text=MISSING_B_TEXT,
        calls=[MISSING_B_CALL],
        steps=_token_steps(high_risk=False),
    )
    rejection_run = run_live_query(runtime=runtime, query=queries[2])
    history.append(rejection_run["history_entry"])

    assert last_run["outcome"]["decision"] in {"EXECUTE", "ABSTAIN"}
    assert abstain_run["outcome"]["decision"] == "ABSTAIN"
    assert rejection_run["outcome"]["decision"] == "EXECUTE"
    assert rejection_run["execution"]["status"] == "REJECTED"
    assert rejection_run["toolguard"]["rejected_calls"]

    stats = history_statistics(history)
    assert stats["total_runs"] == 3
    assert stats["total_live_runs"] == 0  # all three are labelled test-adapter runs
    assert stats["execute_count"] == 2
    assert stats["abstain_count"] == 1
    assert stats["toolguard_rejections"] == 1
    assert stats["failed_executions"] == 0
    assert stats["executed_run_count"] == sum(
        1 for entry in history if entry["execution_status"] == "EXECUTED"
    )
    # Synthetic non-test history entries count as live runs.
    synthetic_live = [{"test_adapter": False, "decision": "ABSTAIN"}]
    assert history_statistics(synthetic_live)["total_live_runs"] == 1

    app = _render_app(
        runtime,
        state={
            KEY_LAST_RUN: rejection_run,
            KEY_HISTORY: history,
        },
    )
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert "TOOLGUARD REJECTED" in text
    assert "missing required argument 'b'" in text
    assert "run execute" in text
    assert "run abstain" in text
    assert "run rejection" in text

    app = _render_app(
        runtime,
        state={
            KEY_LAST_RUN: abstain_run,
            KEY_HISTORY: history,
        },
    )
    text = _page_text(app)
    assert "ABSTAINED — frozen RiskGate returned ABSTAIN; no tool call executed" in text
    assert "Gauge unavailable" not in text


@requires_frozen
def test_13_recorded_scenarios_are_separate_and_do_not_touch_live_records(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_demo import (
        FROZEN_REPLAY_LABEL,
        SECURITY_TEST_LABEL,
    )
    from slm_toolgate.services.live_playground import run_live_query
    from slm_toolgate.ui.pages.live_playground import (
        KEY_HISTORY,
        KEY_LAST_RUN,
        KEY_SCENARIO_B,
        KEY_SCENARIO_C,
    )

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter)
    live_run = run_live_query(runtime=runtime, query="live query before scenarios")
    live_monitor_before = runtime.monitoring_path.read_text(encoding="utf-8")
    live_audit_before = runtime.audit_path.read_text(encoding="utf-8")
    history_before = [live_run["history_entry"]]

    app = _render_app(
        runtime,
        state={
            KEY_LAST_RUN: live_run,
            KEY_HISTORY: history_before,
        },
    )
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    _button(app, "RUN MANUAL SECURITY TEST (SCENARIO B)").click().run()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    scenario_b = app.session_state[KEY_SCENARIO_B]
    assert scenario_b["mode"] == "manual_security_test"
    assert scenario_b["live_qwen_inference"] is False
    assert scenario_b["security_test"] is True
    assert scenario_b["banner"] == SECURITY_TEST_LABEL
    assert scenario_b["rejection_checks"]["unknown_tool_rejected"] is True
    assert scenario_b["rejection_checks"]["invalid_arguments_rejected"] is True
    assert scenario_b["rejection_checks"]["anything_executed"] is False
    # Live session state, monitor, and audit remain untouched by Scenario B.
    assert app.session_state[KEY_LAST_RUN]["request_id"] == live_run["request_id"]
    assert len(app.session_state[KEY_HISTORY]) == 1
    assert runtime.monitoring_path.read_text(encoding="utf-8") == live_monitor_before
    assert runtime.audit_path.read_text(encoding="utf-8") == live_audit_before
    scenario_dir = runtime.output_dir / "recorded_scenarios"
    assert (scenario_dir / "scenario_B_security_test.json").exists()
    assert (scenario_dir / "scenario_b_audit.jsonl").exists()
    b_audit_lines = [
        json.loads(line)
        for line in (scenario_dir / "scenario_b_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert b_audit_lines
    assert all(
        event["request_id"] != live_run["request_id"] for event in b_audit_lines
    )

    text = _page_text(app)
    assert SECURITY_TEST_LABEL in text
    assert "Unregistered tool rejected" in text

    _button(app, "RUN FROZEN BENCHMARK REPLAY (SCENARIO C)").click().run()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    scenario_c = app.session_state[KEY_SCENARIO_C]
    assert scenario_c["mode"] == "frozen_benchmark_replay"
    assert scenario_c["live_qwen_inference"] is False
    assert scenario_c["banner"] == FROZEN_REPLAY_LABEL
    assert scenario_c["frozen_record_id"] == "java_14"
    assert scenario_c["outcome"]["status"] == "COMPLETE"
    assert scenario_c["outcome"]["decision"] == "ABSTAIN"
    assert scenario_c["outcome"]["calibrated_probability"] == pytest.approx(
        0.34691238768081273
    )
    assert scenario_c["outcome"]["lambda_value"] == pytest.approx(
        0.17501723653727247
    )
    # Scenario C uses dedicated replay monitoring and leaves live records intact.
    assert app.session_state[KEY_LAST_RUN]["request_id"] == live_run["request_id"]
    assert len(app.session_state[KEY_HISTORY]) == 1
    assert runtime.monitoring_path.read_text(encoding="utf-8") == live_monitor_before
    assert runtime.audit_path.read_text(encoding="utf-8") == live_audit_before
    assert (scenario_dir / "scenario_C_frozen_replay.json").exists()
    assert (scenario_dir / "scenario_c_monitoring.jsonl").exists()
    c_events = [
        json.loads(line)
        for line in (scenario_dir / "scenario_c_monitoring.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert c_events and c_events[0]["metadata"]["live_qwen_inference"] is False
    assert c_events[0]["metadata"]["banner"] == FROZEN_REPLAY_LABEL
    assert c_events[0]["request_id"] != live_run["request_id"]

    text = _page_text(app)
    assert FROZEN_REPLAY_LABEL in text
    assert "0.346912" in text
    assert "Frozen benchmark replay only" in text


@requires_frozen
def test_14_test_adapter_never_claims_live_qwen_inference(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import run_live_query
    from slm_toolgate.ui.pages.live_playground import KEY_LAST_RUN

    adapter = _DeterministicTestAdapter()
    runtime = _make_runtime(tmp_path, adapter)
    run = run_live_query(runtime=runtime, query="test query")
    assert run["live_qwen_inference"] is False
    assert run["test_adapter"] is True
    assert run["final_report"]["model_prediction"]["test_adapter"] is True
    assert run["history_entry"]["test_adapter"] is True

    app = _render_app(runtime, state={KEY_LAST_RUN: run})
    text = _page_text(app)
    assert "TEST ADAPTER" in text
    assert "NOT LIVE QWEN INFERENCE" in text
    # The test adapter banner is explicitly labelled rather than claiming live Qwen.
    assert run["runtime"]["test_adapter"] is True
    assert "Qwen" in run["runtime"]["model_id"]


@requires_frozen
def test_15_metadata_uses_actual_policy_allowlist_and_shipped_profiles_stay_disabled(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_demo import default_execution_policy
    from slm_toolgate.services.live_playground import (
        offered_tools,
        playground_metadata,
        playground_policy_summary,
    )

    policy = default_execution_policy()
    assert tuple(policy.allowlist) == ("add_numbers", "echo_text", "risk_band")
    summary = playground_policy_summary(True)
    assert summary["allowlist"] == ["add_numbers", "echo_text", "risk_band"]
    assert summary["registered_tools"] == ["add_numbers", "echo_text", "risk_band"]
    assert summary["offered_tools"] == offered_tools()
    assert [item["function"]["name"] for item in summary["offered_tools"]] == [
        "add_numbers",
        "echo_text",
        "risk_band",
    ]
    for function in summary["offered_tools"]:
        assert function["function"]["parameters"]["type"] == "object"
    assert "not a full OS sandbox" in summary["isolation_note"]
    assert "shipped_runtime_profiles_note" in summary
    disabled = playground_policy_summary(False)
    assert disabled["enabled"] is False
    assert disabled["offered_tools"]

    meta = playground_metadata()
    assert meta["pinned"]["qwen"]["model_id"] == QWEN_ID
    assert meta["pinned"]["qwen"]["model_revision"] == QWEN_REVISION
    assert meta["pinned"]["qwen"]["device"] == "cuda"
    assert meta["pinned"]["qwen"]["dtype"] == "float16"
    assert meta["pinned"]["qwen"]["quantization"] == "none"
    assert meta["pinned"]["minilm"]["model_id"] == MINILM_ID
    assert meta["pinned"]["minilm"]["model_revision"] == MINILM_REVISION
    assert meta["scenario_b_label"] == "SECURITY TEST — NOT LIVE QWEN INFERENCE"
    assert meta["scenario_c_label"] == "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE"
    assert meta["frozen_gate"]["ok"] is True
    assert meta["frozen_gate"]["alpha"] == pytest.approx(0.05)
    assert meta["frozen_gate"]["lambda_value"] == pytest.approx(0.17501723653727247)
    assert meta["frozen_gate"]["feature_count"] == 18
    # Shipped runtime profile configurations remain execution-disabled.
    import yaml

    profiles = yaml.safe_load((ROOT / "configs" / "runtime_profiles.yaml").read_text(encoding="utf-8"))
    for profile in (profiles.get("profiles") or {}).values():
        execution = profile.get("execution") or {}
        assert bool(execution.get("enabled", False)) is False
        assert bool(profile.get("allow_tool_execution", False)) is False or execution.get("enabled") is False


def test_16_colab_launcher_preflight_and_fail_closed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "playground_launcher_test_module",
        ROOT / "scripts" / "launch_live_playground_colab.py",
    )
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    project = launcher._project_checks()
    assert project["ok"] is True, project["missing"]
    streamlit_check = launcher._streamlit_check()
    assert streamlit_check["expected"] == "1.52.2"
    assert streamlit_check["ok"] == (streamlit_check.get("version") == "1.52.2")

    preflight = launcher.run_preflight()
    assert "pinned_models" in preflight
    assert preflight["pinned_models"]["qwen_model_id"] == QWEN_ID
    assert preflight["pinned_models"]["qwen_revision"] == QWEN_REVISION
    assert preflight["pinned_models"]["minilm_revision"] == MINILM_REVISION
    assert preflight["frozen_gate"]["alpha"] == pytest.approx(0.05)
    assert preflight["frozen_gate"]["lambda_value"] == pytest.approx(
        0.17501723653727247
    )
    assert "no Qwen weights were loaded" in preflight["note"]
    assert isinstance(preflight["ready"], bool)
    if not preflight["ready"]:
        assert preflight["blockers"]

    monkeypatch.setenv("SLM_TOOLGATE_PLAYGROUND_DIR", str(tmp_path / "launcher"))
    captured: Dict[str, Any] = {}

    def _blocked_preflight(**kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        return {
            "ready": False,
            "blockers": ["Synthetic blocked preflight (test only)"],
            "checks": {},
        }

    monkeypatch.setattr(launcher, "run_preflight", _blocked_preflight)
    payload = launcher.launch_server(
        port=65530,
        timeout_seconds=0.1,
        min_free_vram_gb=7.5,
    )
    assert captured["min_free_vram_gb"] == 7.5
    assert payload["ready"] is False
    assert payload["phase"] == "preflight_failed"
    assert payload["server_started"] is False
    assert payload["qwen_loaded_in_launcher"] is False
    assert payload["streamlit_process_owns_qwen"] is True
    assert payload["blockers"] == ["Synthetic blocked preflight (test only)"]
    status_path = tmp_path / "launcher" / "launcher_status.json"
    assert status_path.is_file()
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["phase"] == "preflight_failed"
    assert status["ready"] is False
    assert not (tmp_path / "launcher" / "streamlit_server.pid").exists()


def test_17_bundle_builder_includes_launcher_and_streamlit_entrypoint() -> None:
    spec = importlib.util.spec_from_file_location(
        "live_demo_bundle_builder_test_module",
        ROOT / "scripts" / "build_live_demo_bundle.py",
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    files = set(builder.collect_bundle_files())
    required = {
        "app.py",
        "configs/runtime_profiles.yaml",
        "scripts/launch_live_playground_colab.py",
        "src/slm_toolgate/services/live_playground.py",
        "src/slm_toolgate/services/stage_events.py",
        "src/slm_toolgate/ui/pages/live_playground.py",
        "models/lightgbm/C_lightgbm.joblib",
        "models/phase3/selected_calibrator.joblib",
        "results/phase3/crc_threshold_results.csv",
        "data/processed/phase2_official_ast_v1.csv",
        "data/processed/phase2_official_ast_split_v1.csv",
    }
    assert required <= files, sorted(required - files)


def test_18_playground_probe_resolves_configured_local_qwen_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from slm_toolgate.services.live_playground import probe_playground_environment

    model_dir = tmp_path / "pinned-qwen"
    model_dir.mkdir()
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(
        b"0" * (1024 * 1024 + 1)
    )
    monkeypatch.setenv("SLM_TOOLGATE_QWEN_MODEL_DIR", str(model_dir))
    monkeypatch.delenv("SLM_QWEN_LOCAL_DIR", raising=False)

    probe = probe_playground_environment()
    availability = probe["checks"]["qwen"]["availability"]
    assert Path(availability["source"]) == model_dir
    reason = str(availability.get("reason") or "")
    assert "no weight files" not in reason
    assert "does not exist" not in reason


def test_19_notebook_guards_route_exclusivity_and_loopback_url() -> None:
    import nbformat

    notebook = nbformat.read(
        ROOT / "notebooks" / "04_SLM-ToolGate_Live_Qwen_Demo.ipynb",
        as_version=4,
    )
    text = "\n".join(str(cell.source) for cell in notebook.cells)
    assert "_running_route_a_server_pid" in text
    assert "Route A Live Playground Streamlit server is running" in text
    assert "do NOT open 127.0.0.1:8501" in text
    assert "SLM_TOOLGATE_QWEN_MODEL_DIR" in text or "Use the Colab iframe" in text
    assert "9 * (1024**3)" in text
    assert "--server.enableCORS false" in text
    assert "--server.enableXsrfProtection false" in text


def test_20_launcher_uses_colab_proxy_compatible_streamlit_flags() -> None:
    spec = importlib.util.spec_from_file_location(
        "playground_launcher_proxy_flags_test_module",
        ROOT / "scripts" / "launch_live_playground_colab.py",
    )
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    command = launcher._streamlit_command(port=8501, host="127.0.0.1")
    assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
    expected_flags = {
        "--server.enableCORS": "false",
        "--server.enableXsrfProtection": "false",
        "--server.enableWebsocketCompression": "false",
        "--server.address": "127.0.0.1",
        "--server.port": "8501",
    }
    for flag, value in expected_flags.items():
        assert flag in command, flag
        assert command[command.index(flag) + 1] == value, flag
    assert "--server.address" in command
    assert command[command.index("--server.address") + 1] == "127.0.0.1"


# ---------------------------------------------------------------------------
# Live Playground diagnostics, stale-bundle refresh, and loading visibility
# ---------------------------------------------------------------------------
def _load_script_module(module_name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_21_diagnostic_script_flags_static_assets_and_layer_separation() -> None:
    diag = _load_script_module(
        "playground_diagnostics_static_test_module",
        "scripts/diagnose_live_playground.py",
    )
    good = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
        "--server.enableWebsocketCompression",
        "false",
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8501",
    ]
    checked = diag._check_proxy_flags(good, host="127.0.0.1", port=8501)
    assert checked["ok"] is True
    assert checked["loopback_only"] is True
    missing = diag._check_proxy_flags(good[:-6], host="127.0.0.1", port=8501)
    assert missing["ok"] is False
    assert missing["missing"]
    exposed = list(good)
    exposed[exposed.index("127.0.0.1")] = "0.0.0.0"
    assert diag._check_proxy_flags(exposed, host="127.0.0.1", port=8501)["ok"] is False
    assert diag._check_proxy_flags(exposed, host="0.0.0.0", port=8501)["ok"] is False

    html = (
        '<html><head><link href="./static/css/main.css" rel="stylesheet">'
        '<script src="./static/js/main.js"></script>'
        '<script src="https://cdn.example.invalid/foreign.js"></script>'
        '</head><body><div id="root"></div></body></html>'
    )
    assets = diag._parse_static_assets(html, "http://127.0.0.1:8501/")
    assert assets == [
        "http://127.0.0.1:8501/static/css/main.css",
        "http://127.0.0.1:8501/static/js/main.js",
    ]


def test_22_diagnostic_script_spawns_real_server_and_keeps_browser_unverified() -> None:
    import socket

    diag = _load_script_module(
        "playground_diagnostics_spawn_test_module",
        "scripts/diagnose_live_playground.py",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    report = diag.run_diagnostics(
        host="127.0.0.1",
        port=port,
        timeout_seconds=60.0,
        server_mode="spawn",
        run_launcher_preflight=False,
    )
    summary = report["summary"]
    assert report["environment"]["streamlit"]["ok"] is True
    assert report["project_files"]["ok"] is True
    assert summary["backend_health"] is True
    assert summary["root_and_static_assets"] is True
    assert summary["proxy_flags_present"] is True
    assert summary["server_websocket_handshake_101"] is True
    assert summary["browser_colab_proxy_rendered"] == "NOT_VERIFIED"
    assert summary["qwen_loaded"] == "NOT_VERIFIED"
    assert summary["live_inference_executed"] == "NOT_VERIFIED"
    staged = report["staged_verification"]
    assert staged["1_backend_health"] == "PASS"
    assert staged["2_runtime_serves_root_and_static_assets"] == "PASS"
    assert staged["3_server_websocket_handshake_with_proxy_origin"] == "PASS"
    assert staged["4_browser_colab_proxy_websocket"] == "NOT_VERIFIED"
    assert staged["5_playground_rendered_in_browser"] == "NOT_VERIFIED"
    assert staged["6_qwen_model_loaded"] == "NOT_VERIFIED"
    assert staged["7_live_inference_executed"] == "NOT_VERIFIED"
    assert report["browser_colab_proxy_verification"]["status"] == "NOT_VERIFIED"
    checks = report["server"]["checks"]
    ws = checks["websocket"]
    assert ws["accepted_101"] is True
    assert ws["subprotocol"] == "streamlit"
    assert ws["implicitly_verifies_browser_colab_proxy"] is False
    assert checks["launcher"]["sha256"] == diag._sha256_file(
        ROOT / "scripts" / "launch_live_playground_colab.py"
    )
    assert checks["launcher"]["status_file_present"] is False
    assert checks["proxy_flags"]["values"]["--server.address"] == "127.0.0.1"
    assert checks["proxy_flags"]["values"]["--server.port"] == str(port)


def test_23_launcher_refuses_to_stop_unverified_process(tmp_path: Path) -> None:
    import os

    launcher = _load_script_module(
        "playground_launcher_stop_guard_test_module",
        "scripts/launch_live_playground_colab.py",
    )
    pid_path = tmp_path / "streamlit_server.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    result = launcher._stop_server(pid_path, expected_port=8501)
    assert result["stopped"] is False
    assert "not the expected" in str(result.get("error") or "")
    assert pid_path.exists()

    # Missing PID records are handled cleanly.
    missing = launcher._stop_server(tmp_path / "missing.pid")
    assert missing["stopped"] is False


def test_24_notebook_reextracts_stale_bundle_and_embeds_diagnostics(
    tmp_path: Path,
) -> None:
    import ast
    import hashlib
    import os
    import shutil
    import signal
    import time
    import zipfile

    import nbformat

    notebook = nbformat.read(
        ROOT / "notebooks" / "04_SLM-ToolGate_Live_Qwen_Demo.ipynb",
        as_version=4,
    )
    full_text = "\n".join(str(cell.source) for cell in notebook.cells)
    assert "scripts/diagnose_live_playground.py" in full_text
    assert "manifest_matches(existing_manifest, selected_manifest)" in full_text
    assert "Existing extraction" in full_text and "STALE" in full_text
    assert "--server-mode" in full_text
    assert "--json-out" in full_text
    assert "NOT_VERIFIED" in full_text
    assert "Chrome DevTools" in full_text

    cell6_source = str(notebook.cells[6].source)
    tree = ast.parse(cell6_source)
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            names = [
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            ]
            if "REQUIRED_PLAYGROUND_PATHS" in names or names == ["FORCE_REEXTRACT"]:
                selected_nodes.append(node)
    namespace: Dict[str, Any] = {
        "Path": Path,
        "hashlib": hashlib,
        "json": json,
        "os": os,
        "shutil": shutil,
        "signal": signal,
        "time": time,
        "zipfile": zipfile,
        "sys": sys,
        "colab_files": None,
    }
    for node in selected_nodes:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FORCE_REEXTRACT"
            for target in node.targets
        ):
            continue
        module = ast.Module(body=[node], type_ignores=[])
        exec(compile(module, "notebook_cell6_helpers", "exec"), namespace)
    assert "manifest_matches" in namespace
    assert "scripts/diagnose_live_playground.py" in namespace["REQUIRED_PLAYGROUND_PATHS"]

    manifest_a = {
        "files": [
            {"path": "app.py", "size_bytes": 10, "sha256": "a" * 64},
            {"path": "src/x.py", "size_bytes": 20, "sha256": "b" * 64},
        ]
    }
    manifest_b = {
        "files": [
            {"path": "app.py", "size_bytes": 10, "sha256": "a" * 64},
            {"path": "src/x.py", "size_bytes": 21, "sha256": "c" * 64},
        ]
    }
    assert namespace["manifest_matches"](manifest_a, manifest_a) is True
    assert namespace["manifest_matches"](manifest_a, manifest_b) is False

    # A ZIP with a valid manifest verifies, while a tampered entry is rejected.
    zip_path = tmp_path / "bundle.zip"
    payload = b"print('ok')\n"
    manifest = {
        "files": [
            {
                "path": "app.py",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ]
    }
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("app.py", payload)
        archive.writestr(
            "LIVE_DEMO_BUNDLE_MANIFEST.json", json.dumps(manifest)
        )
    verified_manifest, problem = namespace["zip_manifest_info"](zip_path)
    assert problem is None
    assert namespace["manifest_matches"](verified_manifest, manifest) is True

    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(tampered, "w") as archive:
        archive.writestr("app.py", b"tampered\n")
        archive.writestr(
            "LIVE_DEMO_BUNDLE_MANIFEST.json", json.dumps(manifest)
        )
    _bad_manifest, tampered_problem = namespace["zip_manifest_info"](tampered)
    assert tampered_problem is not None
    assert "mismatch" in tampered_problem


@requires_frozen
def test_25_page_load_action_is_visible_single_load_and_errors_are_shown(
    tmp_path: Path,
) -> None:
    from slm_toolgate.services.live_playground import (
        PlaygroundRuntime,
        load_playground_runtime,
    )

    class _LoadableFakeAdapter:
        model_id = QWEN_ID
        model_revision = QWEN_REVISION
        device = "cuda"
        dtype = "float16"

        def __init__(self) -> None:
            self._loaded = False
            self.load_calls = 0

        def load(self) -> None:
            self.load_calls += 1
            self._loaded = True

    class _FailingFakeAdapter(_LoadableFakeAdapter):
        def load(self) -> None:
            self.load_calls += 1
            raise RuntimeError("synthetic initialization failure")

    def _runtime(adapter: Any) -> PlaygroundRuntime:
        return PlaygroundRuntime(
            adapter=adapter,
            service=SimpleNamespace(),
            local_model_path="/nonexistent/pinned-qwen",
            audit_path=tmp_path / "audit.jsonl",
            monitoring_path=tmp_path / "monitoring_events.jsonl",
            output_dir=tmp_path,
        )

    adapter = _LoadableFakeAdapter()
    runtime = _runtime(adapter)
    app = _render_app(runtime, probe=_fake_probe(environment_ready=True))
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    _button(app, "LOAD PINNED QWEN MODEL").click()
    app.run()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert runtime.loaded is True
    assert adapter.load_calls == 1
    assert "SYSTEM READY" in text
    # Repeated calls / reruns do not create another load.
    load_playground_runtime(runtime)
    app.run()
    assert adapter.load_calls == 1
    assert "SYSTEM READY" in _page_text(app)

    failing_adapter = _FailingFakeAdapter()
    failing_runtime = _runtime(failing_adapter)
    failing_app = _render_app(
        failing_runtime, probe=_fake_probe(environment_ready=True)
    )
    _button(failing_app, "LOAD PINNED QWEN MODEL").click()
    failing_app.run()
    assert len(failing_app.exception) == 0, [
        str(e.value) for e in failing_app.exception
    ]
    failing_text = _page_text(failing_app)
    assert failing_runtime.loaded is False
    assert failing_adapter.load_calls == 1
    assert "SYSTEM ERROR" in failing_text
    assert "synthetic initialization failure" in failing_text
    assert "SYSTEM READY" not in failing_text
