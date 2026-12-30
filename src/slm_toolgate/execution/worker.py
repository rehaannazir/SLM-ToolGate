"""Isolated worker process entry point for allowlisted pure tool handlers.

Protocol: one UTF-8 JSON object on stdin containing ``module``, ``qualname``
and ``arguments``. One UTF-8 JSON object is written to stdout with either
``{"ok": true, "result": ...}`` or
``{"ok": false, "error_type": ..., "error_message": ...}``.
"""
from __future__ import annotations

import importlib
import json
import sys
from typing import Any


def _reject_non_importable(module_name: str, qualname: str) -> None:
    if (
        not module_name
        or module_name == "__main__"
        or not qualname
        or "<lambda>" in qualname
        or "<locals>" in qualname
    ):
        raise ValueError(
            "handler_not_isolatable: process execution requires an importable "
            "top-level handler"
        )


def _resolve(module_name: str, qualname: str) -> Any:
    _reject_non_importable(module_name, qualname)
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in qualname.split("."):
        if not part or part.startswith("__"):
            raise ValueError("invalid handler qualname")
        obj = getattr(obj, part)
    return obj


def main() -> int:
    try:
        raw = sys.stdin.buffer.read()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("worker payload must be a JSON object")
        handler = _resolve(str(payload.get("module", "")), str(payload.get("qualname", "")))
        if not callable(handler):
            raise TypeError("resolved handler is not callable")
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a JSON object")
        result = handler(arguments)
        response = {"ok": True, "result": result}
    except Exception as exc:  # return structured error to parent process
        response = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
        }
    sys.stdout.buffer.write(
        json.dumps(response, ensure_ascii=False, default=str).encode("utf-8")
    )
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
