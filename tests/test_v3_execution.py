"""V3 controlled tool execution and audit log tests."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _test_slow_tool(args):
    time.sleep(10.0)
    return {"ok": True}


def _test_boom(args):
    raise RuntimeError("boom")


def _test_special(args):
    return {"ok": True}


def _test_large_output(args):
    return {"text": "x" * 5000}


def _executor(tmp_path: Path, **policy_kwargs):
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        JsonlAuditLog,
        builtin_safe_tools,
    )

    defaults = dict(
        enabled=True,
        allowlist=("echo_text", "add_numbers", "risk_band"),
        require_execute_decision=True,
        max_calls=4,
        timeout_seconds=1.0,
        max_argument_bytes=4096,
    )
    defaults.update(policy_kwargs)
    audit = JsonlAuditLog(tmp_path / "audit.jsonl")
    return (
        ControlledExecutor(builtin_safe_tools(), ExecutionPolicy(**defaults), audit_log=audit),
        audit,
    )


def test_execution_disabled_by_default_rejects(tmp_path: Path) -> None:
    from slm_toolgate.execution import ExecutionRequest

    executor, audit = _executor(tmp_path, enabled=False)
    result = executor.execute(
        ExecutionRequest(
            request_id="req-1",
            decision="EXECUTE",
            calls=[{"name": "echo_text", "arguments": {"text": "hi"}}],
        )
    )
    assert result.status == "REJECTED"
    assert result.reason == "execution_disabled"
    assert result.call_results == []
    assert [event.event_type for event in audit.events()] == [
        "execution_request",
        "execution_result",
    ]


def test_non_execute_decision_is_never_run(tmp_path: Path) -> None:
    from slm_toolgate.execution import ExecutionRequest

    executor, audit = _executor(tmp_path)
    result = executor.execute(
        ExecutionRequest(
            request_id="req-2",
            decision="ABSTAIN",
            calls=[{"name": "echo_text", "arguments": {"text": "hi"}}],
        )
    )
    assert result.status == "REJECTED"
    assert result.reason == "gate_decision_not_execute"
    assert result.call_results == []
    assert all(
        event.payload.get("status") != "EXECUTED" for event in audit.events()
    )


def test_allowlist_and_argument_validation(tmp_path: Path) -> None:
    from slm_toolgate.execution import ExecutionRequest

    executor, audit = _executor(
        tmp_path, allowlist=("add_numbers",), max_calls=2, max_argument_bytes=200
    )
    calls = [
        {"name": "echo_text", "arguments": {"text": "not allowed"}},
        {"name": "add_numbers", "arguments": {"a": 2}},
    ]
    result = executor.execute(
        ExecutionRequest(request_id="req-3", decision="EXECUTE", calls=calls)
    )
    assert result.status == "REJECTED"
    assert [item.status for item in result.call_results] == ["REJECTED", "REJECTED"]
    assert result.call_results[0].error == "tool_not_in_allowlist"
    assert "missing required argument" in (result.call_results[1].error or "")

    too_many = executor.execute(
        ExecutionRequest(
            request_id="req-4",
            decision="EXECUTE",
            calls=[
                {"name": "add_numbers", "arguments": {"a": 1, "b": 2}},
                {"name": "add_numbers", "arguments": {"a": 1, "b": 2}},
                {"name": "add_numbers", "arguments": {"a": 1, "b": 2}},
            ],
        )
    )
    assert too_many.status == "REJECTED"
    assert too_many.reason.startswith("max_calls_exceeded")

    empty = executor.execute(
        ExecutionRequest(request_id="req-5", decision="EXECUTE", calls=[])
    )
    assert empty.status == "REJECTED"
    assert empty.reason == "no_calls"
    assert audit.read_all()


def test_successful_execution_and_partial_results(tmp_path: Path) -> None:
    from slm_toolgate.execution import ExecutionRequest

    executor, audit = _executor(tmp_path)
    result = executor.execute(
        ExecutionRequest(
            request_id="req-6",
            decision="EXECUTE",
            calls=[
                {"name": "add_numbers", "arguments": {"a": 2, "b": 3.5}},
                {"name": "risk_band", "arguments": {"probability": 0.9}},
                {"name": "add_numbers", "arguments": {"a": "bad", "b": 1}},
            ],
        )
    )
    assert result.status == "PARTIAL"
    assert result.call_results[0].status == "EXECUTED"
    assert result.call_results[0].output == {"sum": 5.5}
    assert result.call_results[1].status == "EXECUTED"
    assert result.call_results[1].output == {"band": "high", "probability": 0.9}
    assert result.call_results[2].status == "REJECTED"
    assert "must be of type number" in (result.call_results[2].error or "")
    assert result.audit_event_count == len(audit.events())
    rows = audit.read_all()
    assert len(rows) == len(audit.events())
    assert rows[-1]["event_type"] == "execution_result"


def test_argument_json_string_and_out_of_range_validation(tmp_path: Path) -> None:
    from slm_toolgate.execution import (
        ExecutionRequest,
        validate_arguments,
        builtin_safe_tools,
    )

    registry = builtin_safe_tools()
    assert registry.names() == ["add_numbers", "echo_text", "risk_band"]
    schema = registry.get("risk_band").parameters
    assert validate_arguments({"probability": 0.5}, schema) == []
    assert validate_arguments({"probability": 2.0}, schema)
    assert validate_arguments({"probability": 0.5, "extra": 1}, schema)
    assert validate_arguments([], schema) == ["arguments must be a JSON object"]

    executor, _ = _executor(tmp_path)
    result = executor.execute(
        ExecutionRequest(
            request_id="req-7",
            decision="EXECUTE",
            calls=[
                {"name": "add_numbers", "arguments": '{"a": 1, "b": 2}'},
                {"name": "add_numbers", "arguments": "{not json"},
            ],
        )
    )
    assert result.call_results[0].status == "EXECUTED"
    assert result.call_results[0].output == {"sum": 3.0}
    assert result.call_results[1].status == "REJECTED"

    # ExecutionPolicy.max_string_length is enforced for top-level and nested
    # string leaves, not a hard-coded 4096 constant.
    assert validate_arguments(
        {"text": "x" * 17}, {"type": "object"}, max_string_length=16
    )
    assert validate_arguments(
        {"text": "ok", "nested": {"inner": ["y" * 17]}},
        {"type": "object"},
        max_string_length=16,
    )
    shortened, _ = _executor(tmp_path, max_string_length=16)
    limited = shortened.execute(
        ExecutionRequest(
            request_id="req-limit",
            decision="EXECUTE",
            calls=[{"name": "echo_text", "arguments": {"text": "x" * 17}}],
        )
    )
    assert limited.status == "REJECTED"
    assert "maximum string length 16" in (limited.call_results[0].error or "")


def test_timeout_and_handler_error_statuses(tmp_path: Path) -> None:
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        ExecutionRequest,
        JsonlAuditLog,
        SafeToolRegistry,
        ToolSpec,
    )

    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="slow_tool",
            description="sleep",
            handler=_test_slow_tool,
            parameters={"type": "object", "properties": {}, "required": []},
        )
    )
    registry.register(
        ToolSpec(
            name="boom",
            description="raise",
            handler=_test_boom,
            parameters={"type": "object", "properties": {}, "required": []},
        )
    )
    executor = ControlledExecutor(
        registry,
        ExecutionPolicy(
            enabled=True,
            allowlist=("slow_tool", "boom"),
            timeout_seconds=2.0,
        ),
        audit_log=JsonlAuditLog(tmp_path / "audit.jsonl"),
    )
    started = time.perf_counter()
    result = executor.execute(
        ExecutionRequest(
            request_id="req-8",
            decision="EXECUTE",
            calls=[
                {"name": "slow_tool", "arguments": {}},
                {"name": "boom", "arguments": {}},
            ],
        )
    )
    elapsed = time.perf_counter() - started
    # The 10-second handler is killed at the 2.0-second process timeout;
    # elapsed time must be far below the full handler sleep.
    assert elapsed < 7.0
    assert [item.status for item in result.call_results] == ["TIMEOUT", "ERROR"]
    assert result.status == "FAILED"
    assert "RuntimeError" in (result.call_results[1].error or "")
    assert result.call_results[0].error == "timeout_after_2.0s"


def test_process_isolation_rejects_non_importable_handlers_and_bounds_output(
    tmp_path: Path,
) -> None:
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        ExecutionRequest,
        JsonlAuditLog,
        SafeToolRegistry,
        ToolSpec,
    )

    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="lambda_tool",
            description="not isolatable",
            handler=lambda args: {"ok": True},
            parameters={"type": "object", "properties": {}, "required": []},
        )
    )
    registry.register(
        ToolSpec(
            name="large_output",
            description="large",
            handler=_test_large_output,
            parameters={"type": "object", "properties": {}, "required": []},
        )
    )
    audit = JsonlAuditLog(tmp_path / "audit.jsonl")
    executor = ControlledExecutor(
        registry,
        ExecutionPolicy(
            enabled=True,
            allowlist=("lambda_tool", "large_output"),
            timeout_seconds=2.0,
            max_output_bytes=128,
        ),
        audit_log=audit,
    )
    result = executor.execute(
        ExecutionRequest(
            request_id="req-isolation",
            decision="EXECUTE",
            calls=[
                {"name": "lambda_tool", "arguments": {}},
                {"name": "large_output", "arguments": {}},
            ],
        )
    )
    assert result.call_results[0].status == "ERROR"
    assert "handler_not_isolatable" in (result.call_results[0].error or "")
    assert result.call_results[1].status == "ERROR"
    assert "output_exceeded_limit" in (result.call_results[1].error or "")
    call_events = [
        event for event in audit.events() if event.event_type == "execution_call"
    ]
    assert all(event.payload["isolation"] == "process" for event in call_events)


def test_approval_required_tool(tmp_path: Path) -> None:
    from slm_toolgate.execution import (
        ControlledExecutor,
        ExecutionPolicy,
        ExecutionRequest,
        JsonlAuditLog,
        SafeToolRegistry,
        ToolSpec,
    )

    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="special",
            description="requires approval",
            handler=_test_special,
            parameters={"type": "object", "properties": {}, "required": []},
            requires_approval=True,
        )
    )
    executor = ControlledExecutor(
        registry,
        ExecutionPolicy(
            enabled=True,
            allowlist=("special",),
            allow_requires_approval=False,
        ),
        audit_log=JsonlAuditLog(tmp_path / "audit.jsonl"),
    )
    denied = executor.execute(
        ExecutionRequest(
            request_id="req-9",
            decision="EXECUTE",
            calls=[{"name": "special", "arguments": {}}],
            approved=True,
        )
    )
    assert denied.status == "REJECTED"
    assert denied.call_results[0].error == "approval_required"


def test_audit_redacts_sensitive_keys_and_truncates() -> None:
    from slm_toolgate.execution import redact_arguments, stable_hash

    payload = {
        "api_key": "sk-secret",
        "nested": {"password": "p", "ok": "x" * 300},
        "items": [{"access_token": "t"}, "y" * 300],
        "normal": 42,
    }
    redacted = redact_arguments(payload)
    encoded = json.dumps(redacted)
    assert "sk-secret" not in encoded
    assert '"p"' not in json.dumps(redacted["nested"])
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"]["password"] == "[REDACTED]"
    assert redacted["items"][0]["access_token"] == "[REDACTED]"
    assert redacted["items"][1].endswith("...[truncated]")
    assert redacted["normal"] == 42
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert len(stable_hash({"a": 1})) == 64


def test_registry_duplicate_registration_and_validation(tmp_path: Path) -> None:
    from slm_toolgate.execution import SafeToolRegistry, ToolExecutionError, ToolSpec

    registry = SafeToolRegistry()
    spec = ToolSpec(name="t", description="d", handler=lambda args: {})
    registry.register(spec)
    with pytest.raises(ToolExecutionError):
        registry.register(spec)
    with pytest.raises(ToolExecutionError):
        registry.register(ToolSpec(name="", description="", handler=lambda args: {}))
    with pytest.raises(ToolExecutionError):
        registry.register(ToolSpec(name="x", description="", handler="not callable"))  # type: ignore[arg-type]
    with pytest.raises(ToolExecutionError):
        from slm_toolgate.execution import ControlledExecutor, ExecutionPolicy, JsonlAuditLog

        ControlledExecutor(
            registry,
            ExecutionPolicy(enabled=True, max_calls=0),
            audit_log=JsonlAuditLog(tmp_path / "a.jsonl"),
        )
