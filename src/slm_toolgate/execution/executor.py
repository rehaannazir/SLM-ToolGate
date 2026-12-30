"""Allowlist-only controlled execution gated by the frozen risk decision."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .audit import JsonlAuditLog, redact_arguments, stable_hash

_SRC_ROOT = Path(__file__).resolve().parents[2]
_WORKER_BOOTSTRAP = (
    "import sys; "
    "from slm_toolgate.execution.worker import main; "
    "sys.exit(main())"
)


class ToolExecutionError(RuntimeError):
    """Raised for invalid execution policy or tool definition."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: Callable[[Dict[str, Any]], Any]
    parameters: Dict[str, Any] = field(default_factory=dict)
    side_effect_level: str = "pure"
    requires_approval: bool = False


@dataclass(frozen=True)
class ExecutionPolicy:
    enabled: bool = False
    allowlist: tuple[str, ...] = ()
    require_execute_decision: bool = True
    max_calls: int = 8
    timeout_seconds: float = 2.0
    max_argument_bytes: int = 16_384
    max_string_length: int = 4_096
    max_output_bytes: int = 65_536
    allow_requires_approval: bool = False


@dataclass(frozen=True)
class ExecutionRequest:
    request_id: str
    decision: str
    calls: List[Dict[str, Any]]
    approved: bool = False


@dataclass(frozen=True)
class ExecutionCallResult:
    index: int
    tool_name: str
    status: str
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionResult:
    request_id: str
    decision: str
    status: str
    call_results: List[ExecutionCallResult]
    reason: str
    total_duration_ms: float
    audit_event_count: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "decision": self.decision,
            "status": self.status,
            "call_results": [item.as_dict() for item in self.call_results],
            "reason": self.reason,
            "total_duration_ms": self.total_duration_ms,
            "audit_event_count": self.audit_event_count,
        }


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _iter_argument_strings(value: Any, seen: Optional[set] = None) -> Iterable[str]:
    """Yield every string leaf in an argument value (cycle-safe)."""
    if seen is None:
        seen = set()
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, (bytes, bytearray)):
        yield value.decode("utf-8", errors="replace")
        return
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            return
        seen.add(marker)
        for key, item in value.items():
            if isinstance(key, str):
                yield key
            yield from _iter_argument_strings(item, seen)
        seen.discard(marker)
        return
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in seen:
            return
        seen.add(marker)
        for item in value:
            yield from _iter_argument_strings(item, seen)
        seen.discard(marker)


def validate_arguments(
    arguments: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    max_string_length: int = 4096,
) -> List[str]:
    """Validate the minimal supported JSON-schema subset.

    String length limits apply recursively to every string leaf in the
    argument payload, not only top-level properties. ``max_string_length`` is
    supplied by the active ``ExecutionPolicy``.
    """
    errors: List[str] = []
    if not isinstance(arguments, Mapping):
        return ["arguments must be a JSON object"]
    if max_string_length <= 0:
        errors.append("maximum string length policy must be positive")
    elif any(len(text) > max_string_length for text in _iter_argument_strings(arguments)):
        errors.append(
            f"argument string exceeds maximum string length {max_string_length}"
        )
    schema_type = schema.get("type")
    if isinstance(schema_type, str) and not _type_matches(arguments, schema_type):
        return [f"arguments must be of type {schema_type}"]
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if isinstance(required, list):
        for key in required:
            if key not in arguments:
                errors.append(f"missing required argument {key!r}")
    additional = schema.get("additionalProperties", True)
    if additional is False and isinstance(properties, Mapping):
        for key in arguments:
            if key not in properties:
                errors.append(f"unexpected argument {key!r}")
    if isinstance(properties, Mapping):
        for key, prop_schema in properties.items():
            if key not in arguments or not isinstance(prop_schema, Mapping):
                continue
            expected = prop_schema.get("type")
            if isinstance(expected, str) and not _type_matches(arguments[key], expected):
                errors.append(f"argument {key!r} must be of type {expected}")
            if "enum" in prop_schema and arguments[key] not in prop_schema["enum"]:
                errors.append(f"argument {key!r} is not in allowed enum")
            minimum = prop_schema.get("minimum")
            maximum = prop_schema.get("maximum")
            if isinstance(arguments[key], (int, float)) and not isinstance(arguments[key], bool):
                if minimum is not None and arguments[key] < minimum:
                    errors.append(f"argument {key!r} below minimum")
                if maximum is not None and arguments[key] > maximum:
                    errors.append(f"argument {key!r} above maximum")
            if isinstance(arguments[key], str):
                if len(arguments[key]) > max_string_length:
                    errors.append(
                        f"argument {key!r} exceeds maximum string length "
                        f"{max_string_length}"
                    )
            if isinstance(arguments[key], list):
                max_items = prop_schema.get("maxItems")
                if max_items is not None and len(arguments[key]) > max_items:
                    errors.append(f"argument {key!r} exceeds maxItems")
    return errors


class SafeToolRegistry:
    """Allowlist registry of pure local handlers."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not isinstance(spec.name, str):
            raise ToolExecutionError("Tool name must be a non-empty string")
        if not callable(spec.handler):
            raise ToolExecutionError(f"Tool {spec.name!r} handler is not callable")
        if spec.name in self._tools:
            raise ToolExecutionError(f"Tool {spec.name!r} is already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def describe(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
                "side_effect_level": spec.side_effect_level,
                "requires_approval": spec.requires_approval,
            }
            for spec in self._tools.values()
        ]


def _builtin_echo_text(args: Dict[str, Any]) -> Dict[str, Any]:
    return {"text": str(args["text"])}


def _builtin_add_numbers(args: Dict[str, Any]) -> Dict[str, Any]:
    return {"sum": float(args["a"]) + float(args["b"])}


def _builtin_risk_band(args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "band": "high" if float(args["probability"]) >= 0.5 else "low",
        "probability": float(args["probability"]),
    }


def builtin_safe_tools() -> SafeToolRegistry:
    """Register only pure, side-effect-free demonstration tools.

    Handlers are top-level module functions so they can be executed in a
    separate, killable worker process on Windows and POSIX hosts.
    """
    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="echo_text",
            description="Return the provided text unchanged.",
            handler=_builtin_echo_text,
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            name="add_numbers",
            description="Add two finite numbers.",
            handler=_builtin_add_numbers,
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            name="risk_band",
            description="Map a probability to a descriptive risk band (no decision).",
            handler=_builtin_risk_band,
            parameters={
                "type": "object",
                "properties": {
                    "probability": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    }
                },
                "required": ["probability"],
                "additionalProperties": False,
            },
        )
    )
    return registry


def _handler_import_target(handler: Callable[..., Any]) -> tuple[str, str]:
    """Return importable (module, qualname) for a handler, rejecting closures."""
    module_name = str(getattr(handler, "__module__", "") or "")
    qualname = str(getattr(handler, "__qualname__", "") or "")
    if (
        not module_name
        or module_name == "__main__"
        or not qualname
        or "<lambda>" in qualname
        or "<locals>" in qualname
    ):
        raise ToolExecutionError(
            "handler_not_isolatable: process execution requires an importable "
            "top-level handler (lambdas/local closures are rejected fail-closed)"
        )
    return module_name, qualname


def _isolated_worker_env(handler: Callable[..., Any]) -> Dict[str, str]:
    """Build a minimal child environment without inherited secrets."""
    module_name = str(getattr(handler, "__module__", "") or "")
    paths: List[str] = [str(_SRC_ROOT)]
    module = sys.modules.get(module_name)
    module_file = getattr(module, "__file__", None)
    if module_file:
        try:
            root = Path(module_file).resolve().parent
            for _ in module_name.split(".")[:-1]:
                root = root.parent
            paths.append(str(root))
        except Exception:
            pass
    # Preserve order while de-duplicating.
    seen = set()
    ordered = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    env: Dict[str, str] = {
        "PYTHONPATH": os.pathsep.join(ordered),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    if "SYSTEMROOT" not in env and os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return env


def _execute_in_worker_process(
    handler: Callable[..., Any],
    arguments: Mapping[str, Any],
    *,
    timeout_seconds: float,
    max_output_bytes: int,
) -> tuple[str, Any, Optional[str]]:
    """Run one allowlisted handler in a fresh killable subprocess.

    Returns ``(status, output, error)`` where status is ``EXECUTED``,
    ``TIMEOUT`` or ``ERROR``. The child receives only JSON arguments through
    stdin and returns one JSON object on stdout. Timeout kills the entire
    child process, providing real isolation on Windows where threads cannot be
    forcibly terminated.
    """
    module_name, qualname = _handler_import_target(handler)
    payload = json.dumps(
        {"module": module_name, "qualname": qualname, "arguments": dict(arguments)},
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    env = _isolated_worker_env(handler)
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(
            [sys.executable, "-c", _WORKER_BOOTSTRAP],
            stdin=subprocess.PIPE,
            stdout=stdout_file,
            stderr=stderr_file,
            cwd=tempfile.gettempdir(),
            env=env,
        )
        try:
            process.communicate(input=payload, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.communicate(timeout=5)
            except Exception:
                pass
            return "TIMEOUT", None, f"timeout_after_{timeout_seconds}s"
        stdout_file.seek(0)
        raw = stdout_file.read(max_output_bytes + 1)
        stderr_file.seek(0)
        stderr_raw = stderr_file.read(4096)
    if len(raw) > max_output_bytes:
        return "ERROR", None, f"output_exceeded_limit:{max_output_bytes}"
    if process.returncode != 0:
        detail = stderr_raw.decode("utf-8", errors="replace").strip()[:200]
        return (
            "ERROR",
            None,
            f"worker_exit_{process.returncode}: {detail}" if detail else f"worker_exit_{process.returncode}",
        )
    try:
        response = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return "ERROR", None, f"invalid_worker_response:{type(exc).__name__}"
    if not isinstance(response, dict):
        return "ERROR", None, "invalid_worker_response:not_object"
    if not response.get("ok"):
        return (
            "ERROR",
            None,
            f"{response.get('error_type', 'WorkerError')}: {response.get('error_message', '')}"[:500],
        )
    if "result" not in response:
        return "ERROR", None, "invalid_worker_response:missing_result"
    result = response["result"]
    if isinstance(result, str) and len(result.encode("utf-8")) > max_output_bytes:
        # Worker already bounded the JSON document; this is a defensive check.
        return "ERROR", None, f"output_exceeded_limit:{max_output_bytes}"
    return "EXECUTED", result, None


class ControlledExecutor:
    """Executes allowlisted pure tools only after an explicit EXECUTE gate decision."""

    def __init__(
        self,
        registry: SafeToolRegistry,
        policy: ExecutionPolicy,
        *,
        audit_log: Optional[JsonlAuditLog] = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.audit_log = audit_log or JsonlAuditLog()
        if policy.max_calls <= 0:
            raise ToolExecutionError("max_calls must be positive")
        if policy.timeout_seconds <= 0:
            raise ToolExecutionError("timeout_seconds must be positive")
        if policy.max_output_bytes <= 0:
            raise ToolExecutionError("max_output_bytes must be positive")

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        started = time.perf_counter()
        request_id = request.request_id or uuid.uuid4().hex
        self.audit_log.append(
            "execution_request",
            request_id,
            {
                "decision": request.decision,
                "n_calls": len(request.calls),
                "approved": bool(request.approved),
                "calls_hash": stable_hash(request.calls),
                "redacted_calls": redact_arguments(request.calls),
            },
        )
        if not self.policy.enabled:
            return self._finish(
                request_id,
                request.decision,
                "REJECTED",
                [],
                "execution_disabled",
                started,
            )
        if self.policy.require_execute_decision and request.decision != "EXECUTE":
            return self._finish(
                request_id,
                request.decision,
                "REJECTED",
                [],
                "gate_decision_not_execute",
                started,
            )
        if len(request.calls) == 0:
            return self._finish(
                request_id, request.decision, "REJECTED", [], "no_calls", started
            )
        if len(request.calls) > self.policy.max_calls:
            return self._finish(
                request_id,
                request.decision,
                "REJECTED",
                [],
                f"max_calls_exceeded:{len(request.calls)}>{self.policy.max_calls}",
                started,
            )

        results: List[ExecutionCallResult] = []
        allowlist = set(self.policy.allowlist)
        for index, call in enumerate(request.calls):
            call_started = time.perf_counter()
            if not isinstance(call, Mapping):
                results.append(
                    ExecutionCallResult(
                        index, "", "REJECTED", error="call must be an object"
                    )
                )
                continue
            tool_name = str(call.get("name", ""))
            arguments = call.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    arguments = None
            if not isinstance(arguments, Mapping):
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="arguments must be a JSON object",
                    )
                )
                continue
            if tool_name not in allowlist:
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="tool_not_in_allowlist",
                    )
                )
                continue
            spec = self.registry.get(tool_name)
            if spec is None:
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="tool_not_registered",
                    )
                )
                continue
            if spec.requires_approval and not (
                request.approved and self.policy.allow_requires_approval
            ):
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="approval_required",
                    )
                )
                continue
            encoded = json.dumps(arguments, default=str).encode("utf-8")
            if len(encoded) > self.policy.max_argument_bytes:
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="arguments_too_large",
                    )
                )
                continue
            errors = validate_arguments(
                arguments,
                spec.parameters,
                max_string_length=self.policy.max_string_length,
            )
            if errors:
                results.append(
                    ExecutionCallResult(
                        index,
                        tool_name,
                        "REJECTED",
                        error="; ".join(errors),
                    )
                )
                continue
            safe_args = dict(arguments)
            try:
                status, output, error = _execute_in_worker_process(
                    spec.handler,
                    safe_args,
                    timeout_seconds=self.policy.timeout_seconds,
                    max_output_bytes=self.policy.max_output_bytes,
                )
            except ToolExecutionError as exc:
                status, output, error = "ERROR", None, str(exc)
            except Exception as exc:
                status, output, error = (
                    "ERROR",
                    None,
                    f"worker_launch_error: {type(exc).__name__}: {str(exc)[:200]}",
                )
            duration_ms = (time.perf_counter() - call_started) * 1000.0
            serialisable_output = output
            try:
                json.dumps(output, default=str)
            except Exception:
                serialisable_output = str(output)
            call_result = ExecutionCallResult(
                index=index,
                tool_name=tool_name,
                status=status,
                output=serialisable_output,
                error=error,
                duration_ms=round(duration_ms, 4),
            )
            results.append(call_result)
            self.audit_log.append(
                "execution_call",
                request_id,
                {
                    "index": index,
                    "tool_name": tool_name,
                    "status": status,
                    "error": error,
                    "arguments_hash": stable_hash(arguments),
                    "redacted_arguments": redact_arguments(arguments),
                    "duration_ms": call_result.duration_ms,
                    "isolation": "process",
                },
            )

        any_executed = any(item.status == "EXECUTED" for item in results)
        any_failed = any(item.status in {"ERROR", "TIMEOUT"} for item in results)
        any_rejected = any(item.status == "REJECTED" for item in results)
        if any_failed:
            overall = "PARTIAL" if any_executed else "FAILED"
        elif any_rejected:
            overall = "PARTIAL" if any_executed else "REJECTED"
        else:
            overall = "EXECUTED"
        return self._finish(
            request_id,
            request.decision,
            overall,
            results,
            "completed",
            started,
        )

    def _finish(
        self,
        request_id: str,
        decision: str,
        status: str,
        results: List[ExecutionCallResult],
        reason: str,
        started: float,
    ) -> ExecutionResult:
        total_duration_ms = round((time.perf_counter() - started) * 1000.0, 4)
        result = ExecutionResult(
            request_id=request_id,
            decision=decision,
            status=status,
            call_results=results,
            reason=reason,
            total_duration_ms=total_duration_ms,
            audit_event_count=len(self.audit_log.events()),
        )
        self.audit_log.append(
            "execution_result",
            request_id,
            {
                "status": status,
                "reason": reason,
                "n_results": len(results),
                "total_duration_ms": total_duration_ms,
            },
        )
        result = ExecutionResult(
            request_id=result.request_id,
            decision=result.decision,
            status=result.status,
            call_results=result.call_results,
            reason=result.reason,
            total_duration_ms=result.total_duration_ms,
            audit_event_count=len(self.audit_log.events()),
        )
        return result
