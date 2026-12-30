"""Allowlist-only controlled execution gated by the frozen risk decision."""
from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .audit import JsonlAuditLog, redact_arguments, stable_hash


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


def builtin_safe_tools() -> SafeToolRegistry:
    """Register only pure, side-effect-free demonstration tools."""
    registry = SafeToolRegistry()
    registry.register(
        ToolSpec(
            name="echo_text",
            description="Return the provided text unchanged.",
            handler=lambda args: {"text": str(args["text"])},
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
            handler=lambda args: {"sum": float(args["a"]) + float(args["b"])},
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
            handler=lambda args: {
                "band": "high"
                if float(args["probability"]) >= 0.5
                else "low",
                "probability": float(args["probability"]),
            },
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
        pool = ThreadPoolExecutor(max_workers=min(4, max(1, len(request.calls))))
        try:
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
                        future = pool.submit(spec.handler, safe_args)
                        output = future.result(timeout=self.policy.timeout_seconds)
                        status = "EXECUTED"
                        error = None
                    except FutureTimeout:
                        output = None
                        status = "TIMEOUT"
                        error = f"timeout_after_{self.policy.timeout_seconds}s"
                    except Exception as exc:
                        output = None
                        status = "ERROR"
                        error = f"{type(exc).__name__}: {str(exc)[:200]}"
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
                        },
                    )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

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
