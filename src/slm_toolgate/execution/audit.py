"""Append-only JSONL audit log with argument redaction."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

SENSITIVE_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def redact_arguments(arguments: Any, *, max_string: int = 120) -> Any:
    """Return a log-safe copy of arguments; secrets are never persisted raw."""
    if isinstance(arguments, Mapping):
        output: Dict[str, Any] = {}
        for key, value in arguments.items():
            key_text = str(key)
            lowered = key_text.lower()
            if any(marker in lowered for marker in SENSITIVE_KEY_MARKERS):
                output[key_text] = "[REDACTED]"
                continue
            if isinstance(value, (Mapping, list, tuple)):
                output[key_text] = redact_arguments(value, max_string=max_string)
            elif isinstance(value, str) and len(value) > max_string:
                output[key_text] = value[:max_string] + "...[truncated]"
            else:
                output[key_text] = value
        return output
    if isinstance(arguments, (list, tuple)):
        return [redact_arguments(item, max_string=max_string) for item in arguments]
    if isinstance(arguments, str) and len(arguments) > max_string:
        return arguments[:max_string] + "...[truncated]"
    return arguments


@dataclass(frozen=True)
class AuditEvent:
    event_type: str
    timestamp_unix: float
    request_id: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class JsonlAuditLog:
    """Thread-safe append-only JSONL event sink."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._events: list[AuditEvent] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event_type: str, request_id: str, payload: Dict[str, Any]) -> AuditEvent:
        event = AuditEvent(
            event_type=str(event_type),
            timestamp_unix=time.time(),
            request_id=str(request_id),
            payload=dict(payload),
        )
        with self._lock:
            self._events.append(event)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event.as_dict(), ensure_ascii=False) + "\n")
        return event

    def events(self) -> list[AuditEvent]:
        with self._lock:
            return list(self._events)

    def read_all(self) -> list[Dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return []
        rows = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows
