"""Controlled, audited tool execution for V3.

Execution is opt-in, allowlist-only, and refuses to run unless the frozen gate
returned ``EXECUTE``. No shell, filesystem, or network tools are registered by
default; only pure local handlers are provided for integration testing.
"""
from .audit import AuditEvent, JsonlAuditLog, redact_arguments, stable_hash
from .executor import (
    ControlledExecutor,
    ExecutionCallResult,
    ExecutionPolicy,
    ExecutionRequest,
    ExecutionResult,
    SafeToolRegistry,
    ToolExecutionError,
    ToolSpec,
    builtin_safe_tools,
    validate_arguments,
)

__all__ = [
    "AuditEvent",
    "ControlledExecutor",
    "ExecutionCallResult",
    "ExecutionPolicy",
    "ExecutionRequest",
    "ExecutionResult",
    "JsonlAuditLog",
    "SafeToolRegistry",
    "ToolExecutionError",
    "ToolSpec",
    "builtin_safe_tools",
    "validate_arguments",
    "redact_arguments",
    "stable_hash",
]
