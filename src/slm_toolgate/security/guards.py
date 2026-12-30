"""Local-first security guardrails for the V3 inference service."""
from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[3]
PROFILES_PATH = ROOT / "configs" / "runtime_profiles.yaml"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InputLimitError(ValueError):
    """Raised when an inference request exceeds configured limits."""


class ApiKeyError(PermissionError):
    """Raised when API-key authentication fails in a protected profile."""


class RateLimitError(RuntimeError):
    """Raised when a caller exceeds the configured request rate."""


@dataclass(frozen=True)
class RequestLimits:
    max_question_chars: int = 100_000
    max_tools: int = 200
    max_calls: int = 50
    max_json_bytes: int = 2_000_000
    max_json_depth: int = 30
    max_string_length: int = 50_000
    rate_limit_per_minute: int = 600


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    description: str
    require_api_key: bool
    allow_tool_execution: bool
    allow_model_download: bool
    allow_network: bool
    record_monitoring_events: bool
    log_features: bool
    limits: RequestLimits
    execution: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "require_api_key": self.require_api_key,
            "allow_tool_execution": self.allow_tool_execution,
            "allow_model_download": self.allow_model_download,
            "allow_network": self.allow_network,
            "record_monitoring_events": self.record_monitoring_events,
            "log_features": self.log_features,
            "limits": self.limits.__dict__,
            "execution": dict(self.execution),
        }


def load_runtime_profiles(path: Path = PROFILES_PATH) -> Dict[str, RuntimeProfile]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("profiles"), Mapping):
        raise ValueError(f"Malformed runtime profiles file: {path}")
    profiles: Dict[str, RuntimeProfile] = {}
    for name, raw in payload["profiles"].items():
        raw = dict(raw or {})
        limits_raw = dict(raw.pop("limits", {}) or {})
        execution = dict(raw.pop("execution", {}) or {})
        profiles[str(name)] = RuntimeProfile(
            name=str(name),
            description=str(raw.get("description", "")),
            require_api_key=bool(raw.get("require_api_key", True)),
            allow_tool_execution=bool(raw.get("allow_tool_execution", False)),
            allow_model_download=bool(raw.get("allow_model_download", False)),
            allow_network=bool(raw.get("allow_network", False)),
            record_monitoring_events=bool(raw.get("record_monitoring_events", True)),
            log_features=bool(raw.get("log_features", False)),
            limits=RequestLimits(**limits_raw),
            execution=execution,
        )
    return profiles


def get_runtime_profile(name: Optional[str] = None) -> RuntimeProfile:
    profiles = load_runtime_profiles()
    selected = name or os.environ.get("SLM_TOOLGATE_PROFILE") or payload_default()
    if selected not in profiles:
        raise ValueError(
            f"Unknown runtime profile {selected!r}; available: {sorted(profiles)}"
        )
    return profiles[selected]


def payload_default() -> str:
    with PROFILES_PATH.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return str(payload.get("profile_default", "local_demo"))


def _check_depth(value: Any, max_depth: int, depth: int = 0) -> None:
    if depth > max_depth:
        raise InputLimitError(f"JSON nesting depth exceeds {max_depth}")
    if isinstance(value, Mapping):
        for child in value.values():
            _check_depth(child, max_depth, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_depth(child, max_depth, depth + 1)


def _check_strings(value: Any, max_length: int, path: str = "$") -> None:
    if isinstance(value, str):
        if len(value) > max_length:
            raise InputLimitError(
                f"String at {path} exceeds max length {max_length} ({len(value)} chars)"
            )
    elif isinstance(value, Mapping):
        for key, child in value.items():
            _check_strings(child, max_length, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _check_strings(child, max_length, f"{path}[{index}]")


def sanitize_for_logging(value: Any, *, max_string: int = 200) -> Any:
    """Remove control characters and truncate long strings for logs/UI."""
    if isinstance(value, str):
        cleaned = _CONTROL_CHARS.sub("", value)
        return cleaned if len(cleaned) <= max_string else cleaned[:max_string] + "..."
    if isinstance(value, Mapping):
        return {
            str(sanitize_for_logging(key, max_string=max_string)): sanitize_for_logging(
                child, max_string=max_string
            )
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_for_logging(child, max_string=max_string) for child in value]
    return value


def validate_request_payload(
    *,
    question: Any,
    tools: Any,
    calls: Any,
    limits: RequestLimits,
) -> None:
    if not isinstance(tools, list):
        raise InputLimitError("tools must be a JSON array")
    if not isinstance(calls, list):
        raise InputLimitError("calls must be a JSON array")
    if len(tools) > limits.max_tools:
        raise InputLimitError(f"Too many tools: {len(tools)} > {limits.max_tools}")
    if len(calls) > limits.max_calls:
        raise InputLimitError(f"Too many calls: {len(calls)} > {limits.max_calls}")
    question_text = question if isinstance(question, str) else json.dumps(question, default=str)
    if len(question_text) > limits.max_question_chars:
        raise InputLimitError(
            f"Question exceeds max length {limits.max_question_chars}"
        )
    payload = {"question": question, "tools": tools, "calls": calls}
    encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    if len(encoded) > limits.max_json_bytes:
        raise InputLimitError(
            f"Request JSON exceeds max bytes {limits.max_json_bytes} ({len(encoded)})"
        )
    _check_depth(payload, limits.max_json_depth)
    _check_strings(payload, limits.max_string_length)


class SecurityGuard:
    """Authentication, rate limiting, and payload validation helper."""

    def __init__(
        self,
        profile: RuntimeProfile,
        *,
        api_key: Optional[str] = None,
    ) -> None:
        self.profile = profile
        self._api_key = api_key if api_key is not None else os.environ.get(
            "SLM_TOOLGATE_API_KEY"
        )
        if profile.require_api_key and not self._api_key:
            raise ApiKeyError(
                f"Runtime profile {profile.name!r} requires an API key "
                "(set SLM_TOOLGATE_API_KEY or pass api_key); no key is stored on disk"
            )
        self._lock = threading.Lock()
        self._timestamps: Deque[float] = deque()

    def authenticate(self, supplied_key: Optional[str]) -> None:
        if not self.profile.require_api_key:
            return
        if not supplied_key or not self._api_key:
            raise ApiKeyError("Missing API key")
        if not hmac.compare_digest(str(supplied_key), str(self._api_key)):
            raise ApiKeyError("Invalid API key")

    def check_rate_limit(self, now: Optional[float] = None) -> None:
        limit = self.profile.limits.rate_limit_per_minute
        if limit <= 0:
            return
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            while self._timestamps and current - self._timestamps[0] >= 60.0:
                self._timestamps.popleft()
            if len(self._timestamps) >= limit:
                raise RateLimitError(
                    f"Rate limit exceeded: {limit} requests per 60 seconds"
                )
            self._timestamps.append(current)

    def validate(self, *, question: Any, tools: Any, calls: Any) -> None:
        validate_request_payload(
            question=question, tools=tools, calls=calls, limits=self.profile.limits
        )
