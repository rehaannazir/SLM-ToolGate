"""Diagnose the Live Playground Streamlit route without loading Qwen.

This script separates four different layers that are easy to confuse:

1. Local/static checks: Python, imports, project files, bundle manifest.
2. Colab-runtime checks: CUDA/GPU, pinned local Qwen weights, pinned MiniLM,
   frozen gate integrity, and launcher preflight (no Qwen weights loaded).
3. Loopback server checks: startup, HTTP health, root page, static assets,
   startup log errors, process status, and a real WebSocket handshake using a
   Colab-proxy-style mismatched ``Origin`` header.
4. Browser checks: whether the authenticated Colab port-proxy iframe, its
   WebSocket, and the rendered Playground actually work in the user's browser.

Layer 3 is real for the local Streamlit server, but it is NOT proof of layer 4.
A successful health check (or even a successful loopback WebSocket handshake)
does not prove that the browser Colab proxy rendered the app. The report keeps
``browser_colab_proxy_verification.status == "NOT_VERIFIED"`` unless the user
verifies in browser DevTools.

No Qwen or MiniLM weights are loaded by this script. No archived evidence under
``results/live_demo`` is written or modified.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for _path in (SRC, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

STREAMLIT_PIN = "1.52.2"
HEALTH_PATH = "/_stcore/health"
ROOT_PATH = "/"
HOST_CONFIG_PATH = "/_stcore/host-config"
STREAM_PATH = "/_stcore/stream"
PROXY_ORIGIN = "https://diagnostic-colab-proxy.invalid"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8501

REQUIRED_PROJECT_PATHS = [
    "app.py",
    "configs/project.yaml",
    "configs/model.yaml",
    "configs/features.yaml",
    "configs/crc.yaml",
    "configs/runtime_profiles.yaml",
    "scripts/launch_live_playground_colab.py",
    "scripts/diagnose_live_playground.py",
    "src/slm_toolgate/ui/pages/live_playground.py",
    "src/slm_toolgate/services/live_playground.py",
    "src/slm_toolgate/services/stage_events.py",
    "src/slm_toolgate/services/production_inference.py",
    "models/lightgbm/C_lightgbm.joblib",
    "models/phase3/selected_calibrator.joblib",
    "results/phase3/crc_threshold_results.csv",
    "data/processed/phase2_official_ast_v1.csv",
    "data/processed/phase2_official_ast_split_v1.csv",
]

PROXY_FLAGS = [
    "--server.enableCORS",
    "false",
    "--server.enableXsrfProtection",
    "false",
    "--server.enableWebsocketCompression",
    "false",
]

IMPORT_MODULES = [
    "streamlit",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "lightgbm",
    "joblib",
    "yaml",
    "plotly",
    "torch",
    "transformers",
]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, int(port))) == 0
    except OSError:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_get(url: str, timeout: float = 4.0) -> Dict[str, Any]:
    result: Dict[str, Any] = {"url": url}
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            raw = response.read()
            headers = {key.lower(): value for key, value in response.headers.items()}
            result.update(
                {
                    "ok": 200 <= int(response.status) < 300,
                    "status_code": int(response.status),
                    "content_type": headers.get("content-type"),
                    "content_length": len(raw),
                    "body_text": raw.decode("utf-8", errors="replace"),
                    "elapsed_ms": round(
                        (time.perf_counter() - started) * 1000.0, 2
                    ),
                }
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp else b""
        result.update(
            {
                "ok": False,
                "status_code": int(exc.code),
                "content_type": exc.headers.get("content-type") if exc.headers else None,
                "content_length": len(raw),
                "body_text": raw.decode("utf-8", errors="replace"),
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000.0, 2
                ),
                "error": f"HTTPError: {exc}",
            }
        )
    except Exception as exc:
        result.update(
            {
                "ok": False,
                "status_code": None,
                "error": _error_text(exc),
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000.0, 2
                ),
            }
        )
    return result


def _parse_static_assets(html_text: str, base_url: str) -> List[str]:
    assets: List[str] = []
    pattern = re.compile(
        r"<(?:script|link)\b[^>]*?(?:src|href)=[\"']([^\"']+)[\"']",
        re.IGNORECASE,
    )
    for match in pattern.finditer(html_text or ""):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("data:", "javascript:", "#")):
            continue
        resolved = urllib.parse.urljoin(base_url, raw)
        parsed = urllib.parse.urlparse(resolved)
        if parsed.scheme not in {"http", "https"}:
            continue
        # Only same-host assets served by the Streamlit process.
        base_parsed = urllib.parse.urlparse(base_url)
        if parsed.netloc != base_parsed.netloc:
            continue
        if resolved not in assets:
            assets.append(resolved)
    return assets


def _websocket_handshake(
    host: str,
    port: int,
    *,
    path: str = STREAM_PATH,
    origin: str = PROXY_ORIGIN,
    host_header: Optional[str] = None,
    timeout: float = 6.0,
) -> Dict[str, Any]:
    """Perform a real raw WebSocket upgrade handshake against Streamlit.

    The default headers deliberately send a cross-origin ``Origin`` while the
    ``Host`` header points at loopback. That is the situation created by
    Colab's TLS-terminating port proxy and is exactly what Streamlit rejects
    with HTTP 403 unless the launcher's proxy-compatible flags are active.
    """
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    effective_host_header = host_header or f"{host}:{int(port)}"
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {effective_host_header}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Protocol: streamlit, PLACEHOLDER_AUTH_TOKEN\r\n"
        f"Origin: {origin}\r\n"
        "\r\n"
    )
    result: Dict[str, Any] = {
        "scope": "loopback_server_handshake_only",
        "implicitly_verifies_browser_colab_proxy": False,
        "path": path,
        "origin": origin,
        "host_header": effective_host_header,
        "accepted_101": False,
        "status_code": None,
        "subprotocol": None,
        "headers": {},
    }
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(request.encode("ascii"))
            chunks: List[bytes] = []
            total = 0
            while b"\r\n\r\n" not in b"".join(chunks) and total < 32768:
                part = sock.recv(4096)
                if not part:
                    break
                chunks.append(part)
                total += len(part)
        raw = b"".join(chunks)
        text = raw.decode("iso-8859-1", errors="replace")
        head = text.split("\r\n\r\n", 1)[0]
        lines = head.split("\r\n")
        status_line = lines[0] if lines else ""
        parts = status_line.split()
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        subprotocol = headers.get("sec-websocket-protocol")
        result.update(
            {
                "status_line": status_line,
                "status_code": status_code,
                "accepted_101": bool(status_code == 101),
                "subprotocol": subprotocol,
                "requested_subprotocols": ["streamlit", "PLACEHOLDER_AUTH_TOKEN"],
                "headers": headers,
                "response_excerpt": text[:600],
            }
        )
    except Exception as exc:
        result["error"] = _error_text(exc)
    return result


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _proc_cmdline(pid: Optional[int]) -> Optional[List[str]]:
    if not pid:
        return None
    proc_path = Path("/proc") / str(int(pid)) / "cmdline"
    if not proc_path.is_file():
        return None
    try:
        raw = proc_path.read_bytes()
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        return parts or None
    except Exception:
        return None


def _check_proxy_flags(
    command: Optional[Sequence[str]],
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> Dict[str, Any]:
    expected: Dict[str, Optional[str]] = {
        "--server.enableCORS": "false",
        "--server.enableXsrfProtection": "false",
        "--server.enableWebsocketCompression": "false",
        "--server.address": host if host is not None else None,
        "--server.port": str(int(port)) if port is not None else None,
    }
    if not command:
        return {
            "ok": False,
            "command": None,
            "missing": list(expected.keys()),
            "detail": "Server command line could not be determined.",
        }
    args = [str(item) for item in command]
    missing: List[str] = []
    values: Dict[str, Optional[str]] = {}
    for flag, expected_value in expected.items():
        if flag not in args:
            missing.append(flag)
            continue
        index = args.index(flag)
        value = args[index + 1] if index + 1 < len(args) else None
        values[flag] = value
        if expected_value is not None and value != expected_value:
            missing.append(flag)
    if host is not None and host not in {"127.0.0.1", "localhost", "::1"}:
        missing.append("--server.address(loopback_only)")
    return {
        "ok": not missing,
        "command": args,
        "values": values,
        "expected": {
            flag: value for flag, value in expected.items() if value is not None
        },
        "loopback_only": host in {None, "127.0.0.1", "localhost", "::1"},
        "missing": missing,
        "detail": (
            "Launcher command includes the Colab-proxy-compatible Streamlit flags "
            "and a loopback-only bind."
            if not missing
            else "Missing/incorrect flags: " + ", ".join(missing)
        ),
    }


def _scan_log_errors(log_text: str) -> List[str]:
    patterns = (
        "Traceback (most recent call last)",
        "Rejected WebSocket",
        "Cross origin websockets not allowed",
        "CRITICAL",
        "ERROR",
        "Error:",
        "Exception",
    )
    hits: List[str] = []
    for line in (log_text or "").splitlines():
        stripped = line.strip()
        if any(pattern in stripped for pattern in patterns):
            hits.append(stripped[:500])
    return hits[-20:]


def _tail_text(path: Optional[Path], max_lines: int = 80) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(lines[-max_lines:])


def _check_environment() -> Dict[str, Any]:
    import_checks: Dict[str, Any] = {}
    for module_name in IMPORT_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", None)
            if version is None:
                try:
                    version = importlib.metadata.version(module_name)
                except Exception:
                    version = "unknown"
            import_checks[module_name] = {"ok": True, "version": str(version)}
        except Exception as exc:
            import_checks[module_name] = {"ok": False, "error": _error_text(exc)}
    try:
        streamlit_version = importlib.metadata.version("streamlit")
    except Exception as exc:
        streamlit_version = None
        streamlit_error = _error_text(exc)
    else:
        streamlit_error = None
    try:
        colab_available = importlib.util.find_spec("google.colab") is not None
    except Exception:
        colab_available = False
    in_colab = bool(
        colab_available
        or os.environ.get("COLAB_GPU")
        or os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_JUPYTER_IP")
    )
    return {
        "scope": "runtime",
        "python": sys.version.splitlines()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "project_root": str(ROOT),
        "colab_runtime_detected": in_colab,
        "colab_runtime_mode": "colab_runtime" if in_colab else "local_or_other_runtime",
        "streamlit": {
            "ok": streamlit_version == STREAMLIT_PIN,
            "version": streamlit_version,
            "expected": STREAMLIT_PIN,
            "error": streamlit_error,
        },
        "imports": import_checks,
        "imports_ok": all(item.get("ok") for item in import_checks.values()),
    }


def _check_project_files() -> Dict[str, Any]:
    missing = [
        relative
        for relative in REQUIRED_PROJECT_PATHS
        if not (ROOT / relative).is_file()
    ]
    artifact_manifest = _read_json(ROOT / "artifacts" / "manifest.json")
    bundle_manifest = _read_json(ROOT / "LIVE_DEMO_BUNDLE_MANIFEST.json")
    bundle_manifest_check: Dict[str, Any] = {
        "present": bundle_manifest is not None,
        "ok": None,
        "checked": 0,
        "missing": [],
        "mismatched": [],
    }
    if bundle_manifest is not None:
        entries = bundle_manifest.get("files") or []
        missing_files = []
        mismatched = []
        for entry in entries:
            relative = str(entry.get("path") or "")
            path = ROOT / relative
            if not path.is_file():
                missing_files.append(relative)
                continue
            if _sha256_file(path) != entry.get("sha256"):
                mismatched.append(relative)
        bundle_manifest_check.update(
            {
                "ok": not missing_files and not mismatched,
                "checked": len(entries),
                "missing": missing_files[:20],
                "mismatched": mismatched[:20],
                "built_at_utc": bundle_manifest.get("built_at_utc"),
            }
        )
    return {
        "scope": "local_project",
        "ok": not missing,
        "root": str(ROOT),
        "checked": len(REQUIRED_PROJECT_PATHS),
        "missing": missing,
        "artifact_manifest_present": artifact_manifest is not None,
        "bundle_manifest": bundle_manifest_check,
    }


def _resolve_model_path(model_path: Optional[str]) -> Optional[str]:
    if model_path:
        return str(Path(model_path).expanduser())
    env_path = os.environ.get("SLM_TOOLGATE_QWEN_MODEL_DIR") or os.environ.get(
        "SLM_QWEN_LOCAL_DIR"
    )
    if env_path:
        return str(Path(env_path).expanduser())
    default = Path("/content/qwen25_3b_pinned")
    return str(default) if default.is_dir() else None


def _check_runtime(
    model_path: Optional[str],
    *,
    run_launcher_preflight: bool,
) -> Dict[str, Any]:
    resolved_model = _resolve_model_path(model_path)
    probe: Dict[str, Any] = {}
    probe_error: Optional[str] = None
    try:
        from slm_toolgate.services.live_playground import (
            probe_playground_environment,
        )

        probe = probe_playground_environment(local_model_path=resolved_model)
    except Exception as exc:
        probe_error = _error_text(exc)

    preflight: Optional[Dict[str, Any]] = None
    preflight_error: Optional[str] = None
    if run_launcher_preflight:
        try:
            import launch_live_playground_colab as launcher

            preflight = launcher.run_preflight(local_model_path=resolved_model)
        except Exception as exc:
            preflight_error = _error_text(exc)

    checks = probe.get("checks") or {}
    qwen_check = checks.get("qwen") or {}
    minilm_check = checks.get("minilm") or {}
    frozen_gate = checks.get("frozen_gate") or {}
    gpu = checks.get("gpu") or {}
    torch_check = checks.get("torch") or {}
    model_info: Dict[str, Any] = {
        "resolved_local_path": resolved_model,
        "exists": bool(resolved_model and Path(resolved_model).is_dir()),
    }
    if resolved_model and Path(resolved_model).is_dir():
        weights = sorted(Path(resolved_model).glob("*.safetensors"))
        model_info["safetensors_count"] = len(weights)
        model_info["safetensors_total_gb"] = round(
            sum(item.stat().st_size for item in weights) / (1024**3), 3
        )
    return {
        "scope": "colab_runtime" if probe.get("checks") else "runtime",
        "probe_ok": probe_error is None,
        "probe_error": probe_error,
        "environment_ready": bool(probe.get("environment_ready")),
        "blockers": list(probe.get("blockers") or []),
        "fatal_errors": list(probe.get("fatal_errors") or []),
        "cuda_unavailable": bool(probe.get("cuda_unavailable")),
        "qwen_available": bool(probe.get("qwen_available")),
        "minilm_available": bool(probe.get("minilm_available")),
        "pinned_model_path": model_info,
        "gpu": gpu,
        "torch": torch_check,
        "qwen": qwen_check,
        "minilm": minilm_check,
        "frozen_artifact_integrity": frozen_gate,
        "launcher_preflight": {
            "executed": bool(run_launcher_preflight),
            "ok": bool(preflight and preflight.get("ready")),
            "error": preflight_error,
            "phase": (preflight or {}).get("phase"),
            "blockers": list((preflight or {}).get("blockers") or []),
            "frozen_gate": (preflight or {}).get("frozen_gate"),
            "pinned_models": (preflight or {}).get("pinned_models"),
        },
    }


def _inspect_server_http(
    host: str, port: int, *, base_path: str = ""
) -> Dict[str, Any]:
    base_url = f"http://{host}:{int(port)}{base_path}"
    health = _http_get(f"{base_url}{HEALTH_PATH}")
    health["ok"] = bool(
        health.get("status_code") == 200
        and str(health.get("body_text") or "").strip() == "ok"
    )
    root = _http_get(f"{base_url}{ROOT_PATH}")
    root_body = str(root.get("body_text") or "")
    root["streamlit_shell_markers"] = {
        "root_div": '<div id="root">' in root_body,
        "static_js_reference": "static/js/" in root_body or "./static/js/" in root_body,
        "streamlit_title": "<title>Streamlit</title>" in root_body,
    }
    root["ok"] = bool(
        root.get("status_code") == 200
        and root.get("streamlit_shell_markers", {}).get("root_div")
        and root.get("streamlit_shell_markers", {}).get("static_js_reference")
    )
    host_config = _http_get(f"{base_url}{HOST_CONFIG_PATH}")
    host_config_body = str(host_config.get("body_text") or "")
    host_config_json_ok = False
    if host_config.get("status_code") == 200:
        try:
            parsed = json.loads(host_config_body)
            host_config_json_ok = isinstance(parsed, dict)
            host_config["json_keys"] = sorted(parsed.keys()) if isinstance(parsed, dict) else []
        except Exception as exc:
            host_config["json_error"] = _error_text(exc)
    host_config["ok"] = bool(host_config.get("status_code") == 200 and host_config_json_ok)

    assets: List[Dict[str, Any]] = []
    asset_urls = _parse_static_assets(root_body, f"{base_url}/")
    for asset_url in asset_urls[:20]:
        item = _http_get(asset_url)
        item.pop("body_text", None)
        item["ok"] = bool(
            item.get("status_code") == 200 and int(item.get("content_length") or 0) > 0
        )
        assets.append(item)
    static_ok = bool(assets) and all(item.get("ok") for item in assets)
    return {
        "base_url": base_url,
        "health": {key: value for key, value in health.items() if key != "body_text"},
        "health_body": str(health.get("body_text") or ""),
        "root": {
            key: value
            for key, value in root.items()
            if key != "body_text"
        },
        "host_config": {
            key: value
            for key, value in host_config.items()
            if key != "body_text"
        },
        "static_assets": {
            "ok": static_ok,
            "count": len(assets),
            "assets": assets,
        },
    }


def _server_snapshot(
    *,
    host: str,
    port: int,
    output_dir: Path,
    command: Optional[Sequence[str]],
    log_path: Optional[Path],
    pid: Optional[int],
    pid_alive: Optional[bool] = None,
    spawned: bool = False,
) -> Dict[str, Any]:
    status_payload = _read_json(output_dir / "launcher_status.json") or {}
    effective_command = list(command) if command else None
    if effective_command is None:
        server_info = status_payload.get("server") or {}
        status_command = server_info.get("command")
        if isinstance(status_command, list):
            effective_command = [str(item) for item in status_command]
    if effective_command is None:
        log_first_line = (_tail_text(log_path, max_lines=200).splitlines() or [""])[0]
        marker = "Launching Live Playground: "
        if marker in log_first_line:
            effective_command = log_first_line.split(marker, 1)[1].split()

    alive = _pid_alive(pid) if pid_alive is None else bool(pid_alive)
    proc_command = _proc_cmdline(pid)
    if proc_command:
        effective_command = proc_command
    flags = _check_proxy_flags(effective_command, host=host, port=port)
    launcher_path = ROOT / "scripts" / "launch_live_playground_colab.py"
    launcher_sha256 = (
        _sha256_file(launcher_path) if launcher_path.is_file() else None
    )
    status_proxy = status_payload.get("proxy_compatibility")
    status_command = (status_payload.get("server") or {}).get("command")
    status_flags_match = None
    if isinstance(status_proxy, dict):
        status_flags_match = (
            status_proxy.get("enableCORS") is False
            and status_proxy.get("enableXsrfProtection") is False
            and status_proxy.get("enableWebsocketCompression") is False
            and status_proxy.get("bind") == "loopback_only"
        )
    status_command_matches_running = None
    if isinstance(status_command, list) and effective_command:
        status_command_matches_running = [str(x) for x in status_command] == [
            str(x) for x in effective_command
        ]
    http = _inspect_server_http(host, port)
    websocket = _websocket_handshake(host, port)
    log_text = _tail_text(log_path)
    error_lines = _scan_log_errors(log_text)
    return {
        "running": bool(_port_open(host, port) and http["health"].get("ok")),
        "port_open": _port_open(host, port),
        "host": host,
        "port": int(port),
        "spawned_for_diagnostics": bool(spawned),
        "pid": int(pid) if pid else None,
        "pid_alive": alive,
        "process_command": effective_command,
        "process_command_source": (
            "/proc/<pid>/cmdline"
            if proc_command
            else "launcher_status/server/command or streamlit_server.log"
        ),
        "proxy_flags": flags,
        "launcher": {
            "path": str(launcher_path),
            "sha256": launcher_sha256,
            "status_file_present": bool(status_payload),
            "status_phase": status_payload.get("phase"),
            "status_ready": status_payload.get("ready"),
            "status_checked_at_utc": status_payload.get("checked_at_utc"),
            "status_proxy_compatibility": status_proxy,
            "status_proxy_compatibility_ok": status_flags_match,
            "status_command_matches_running": status_command_matches_running,
        },
        "http": {
            "health": http["health"],
            "health_body": http["health_body"],
            "root": http["root"],
            "host_config": http["host_config"],
        },
        "static_assets": http["static_assets"],
        "websocket": websocket,
        "startup_log": {
            "path": str(log_path) if log_path else None,
            "tail": log_text,
            "error_lines": error_lines,
            "errors_detected": len(error_lines),
        },
        "output_dir": str(output_dir),
        "status_file": str(output_dir / "launcher_status.json"),
        "status_file_found": bool(status_payload),
    }


def _spawn_temp_server(
    *,
    host: str,
    port: int,
    timeout_seconds: float,
) -> Dict[str, Any]:
    import launch_live_playground_colab as launcher

    temp_dir = Path(tempfile.mkdtemp(prefix="slm_toolgate_diag_"))
    log_path = temp_dir / "streamlit_server.log"
    command = launcher._streamlit_command(port=port, host=host, root=ROOT)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["SLM_TOOLGATE_PLAYGROUND_DIR"] = str(temp_dir)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    phase = "starting"
    deadline = time.monotonic() + float(timeout_seconds)
    health: Dict[str, Any] = {"ok": False}
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                phase = "process_exited"
                break
            health = _http_get(f"http://{host}:{int(port)}{HEALTH_PATH}", timeout=2.0)
            if health.get("status_code") == 200 and str(
                health.get("body_text") or ""
            ).strip() == "ok":
                phase = "ready"
                break
            time.sleep(0.5)
        else:
            phase = "timeout"
        snapshot = _server_snapshot(
            host=host,
            port=port,
            output_dir=temp_dir,
            command=command,
            log_path=log_path,
            pid=process.pid,
            spawned=True,
        )
        snapshot["spawn_phase"] = phase
        snapshot["spawn_process_alive"] = process.poll() is None
        snapshot["spawn_return_code"] = process.poll()
        return {
            "executed": True,
            "ok": bool(phase == "ready" and snapshot.get("running")),
            "phase": phase,
            "process_alive_during_check": process.poll() is None,
            "snapshot": snapshot,
            "_temp_dir": temp_dir,
            "_process": process,
            "_log_handle": log_handle,
            "_log_path": log_path,
        }
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except Exception:
                process.kill()
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass
        try:
            log_handle.close()
        except Exception:
            pass


def run_diagnostics(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    model_path: Optional[str] = None,
    timeout_seconds: float = 45.0,
    server_mode: str = "auto",
    run_launcher_preflight: bool = True,
) -> Dict[str, Any]:
    """Run all diagnostic layers and return a JSON-serializable report."""
    env_check = _check_environment()
    project_check = _check_project_files()
    runtime_check = _check_runtime(
        model_path, run_launcher_preflight=run_launcher_preflight
    )
    output_dir = Path(
        os.environ.get("SLM_TOOLGATE_PLAYGROUND_DIR", str(ROOT / "results" / "playground"))
    ).expanduser()
    pid_path = output_dir / "streamlit_server.pid"
    log_path = output_dir / "streamlit_server.log"
    status_payload = _read_json(output_dir / "launcher_status.json") or {}
    pid: Optional[int] = None
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
        except Exception:
            pid = None
    if pid is None:
        server_info = status_payload.get("server") or {}
        if server_info.get("pid"):
            try:
                pid = int(server_info["pid"])
            except Exception:
                pid = None
    status_command = (status_payload.get("server") or {}).get("command")

    existing_port_open = _port_open(host, port)
    server_section: Dict[str, Any] = {"mode_requested": server_mode}
    spawned_result: Optional[Dict[str, Any]] = None
    if existing_port_open:
        snapshot = _server_snapshot(
            host=host,
            port=port,
            output_dir=output_dir,
            command=status_command if isinstance(status_command, list) else None,
            log_path=log_path,
            pid=pid,
            spawned=False,
        )
        server_section.update(
            {
                "mode_used": "inspect_running_server",
                "existing_server_detected": True,
                "checks": snapshot,
            }
        )
    elif server_mode == "spawn" or (server_mode == "auto" and not existing_port_open):
        spawned = _spawn_temp_server(
            host=host, port=port, timeout_seconds=timeout_seconds
        )
        snapshot = spawned.pop("snapshot")
        server_section.update(
            {
                "mode_used": "spawned_temporary_server_then_stopped",
                "existing_server_detected": False,
                "spawn": {
                    key: value
                    for key, value in spawned.items()
                    if not key.startswith("_")
                },
                "checks": snapshot,
            }
        )
        spawned_result = spawned
        try:
            import shutil

            shutil.rmtree(spawned.get("_temp_dir"), ignore_errors=True)
        except Exception:
            pass
    else:
        server_section.update(
            {
                "mode_used": "inspect_only_not_running",
                "existing_server_detected": False,
                "checks": None,
                "detail": "No Streamlit server is listening on the requested host/port.",
            }
        )

    checks = (server_section.get("checks") or {}) if server_section else {}
    health_ok = bool(
        (checks.get("http") or {}).get("health", {}).get("ok")
    )
    root_ok = bool((checks.get("http") or {}).get("root", {}).get("ok"))
    host_config_ok = bool(
        (checks.get("http") or {}).get("host_config", {}).get("ok")
    )
    static_ok = bool((checks.get("static_assets") or {}).get("ok"))
    flags_ok = bool((checks.get("proxy_flags") or {}).get("ok"))
    ws_ok = bool((checks.get("websocket") or {}).get("accepted_101"))
    ws_subprotocol = (checks.get("websocket") or {}).get("subprotocol")
    server_core_ok = bool(
        checks
        and health_ok
        and root_ok
        and host_config_ok
        and static_ok
        and flags_ok
        and ws_ok
        and ws_subprotocol == "streamlit"
    )
    server_startup_ok = bool(
        not checks or checks.get("running") or not (checks.get("port_open"))
    )
    if server_section.get("mode_used") == "spawned_temporary_server_then_stopped":
        spawn_ok = bool((server_section.get("spawn") or {}).get("ok"))
        server_startup_ok = spawn_ok
    preflight_ok = bool(runtime_check.get("launcher_preflight", {}).get("ok"))
    if not run_launcher_preflight:
        preflight_ok = True
    environment_ok = bool(
        env_check.get("streamlit", {}).get("ok")
        and env_check.get("imports_ok")
        and project_check.get("ok")
    )
    bundle_ok = project_check.get("bundle_manifest", {}).get("ok")
    bundle_ok = True if bundle_ok is None else bool(bundle_ok)
    browser_verification = {
        "status": "NOT_VERIFIED",
        "reason": (
            "This script runs inside the runtime and can see only loopback "
            "HTTP/WebSocket behavior. It cannot inspect the user's browser tab, "
            "the Colab port-proxy iframe, or browser DevTools. A 200 health/root "
            "response or a loopback 101 handshake does NOT prove the browser "
            "Colab proxy rendered the Playground."
        ),
        "manual_steps": [
            "In browser Colab, confirm the notebook cell output is the Colab port-proxy iframe, not a 127.0.0.1 tab.",
            "Open Chrome DevTools -> Network for the iframe document; confirm /_stcore/health, /_stcore/host-config, and static JS/CSS return 200/304.",
            "Find the WebSocket request to /_stcore/stream; it must return 101 Switching Protocols and stay Connected, with no 403/1006/1008.",
            "In Console, inspect any 'WebSocket connection ... failed' or 'Cross origin websockets not allowed' messages.",
            "Only after the Playground page visibly renders MODEL NOT LOADED should you click LOAD PINNED QWEN MODEL.",
        ],
        "expected_browser_url_host_suffix": ".prod.r.colab.dev (current Colab browser proxy)",
        "expected_health_endpoint": HEALTH_PATH,
        "expected_websocket_endpoint": STREAM_PATH,
    }
    staged = {
        "1_backend_health": "PASS" if health_ok else "FAIL",
        "2_runtime_serves_root_and_static_assets": (
            "PASS" if root_ok and static_ok and host_config_ok else "FAIL"
        ),
        "3_server_websocket_handshake_with_proxy_origin": (
            "PASS" if ws_ok else "FAIL"
        ),
        "4_browser_colab_proxy_websocket": "NOT_VERIFIED",
        "5_playground_rendered_in_browser": "NOT_VERIFIED",
        "6_qwen_model_loaded": "NOT_VERIFIED",
        "7_live_inference_executed": "NOT_VERIFIED",
    }
    blockers: List[str] = []
    if not env_check["streamlit"]["ok"]:
        blockers.append(
            "Streamlit version mismatch: "
            f"{env_check['streamlit'].get('version')} != {STREAMLIT_PIN}"
        )
    if not env_check.get("imports_ok"):
        blockers.append("One or more required Python imports failed.")
    if not project_check.get("ok"):
        blockers.append(
            "Missing required project files: "
            + ", ".join(project_check.get("missing") or [])
        )
    if not bundle_ok:
        blockers.append("Bundle manifest hashes do not match extracted files.")
    if not preflight_ok:
        blockers.append(
            "Launcher preflight is not ready: "
            + "; ".join(
                str(item)
                for item in (
                    runtime_check.get("launcher_preflight", {}).get("blockers")
                    or runtime_check.get("blockers")
                    or []
                )
            )
        )
    if not checks:
        blockers.append("No Streamlit server was inspected or started.")
    else:
        if not health_ok:
            blockers.append("Health endpoint did not return 200 'ok'.")
        if not root_ok:
            blockers.append("Root page did not look like the Streamlit HTML shell.")
        if not host_config_ok:
            blockers.append("Host-config endpoint check failed.")
        if not static_ok:
            blockers.append("One or more root-page static assets failed to load.")
        if not flags_ok:
            blockers.append(
                "Running server lacks the Colab-proxy-compatible Streamlit flags: "
                + ", ".join(
                    (checks.get("proxy_flags") or {}).get("missing") or []
                )
            )
        if not ws_ok or ws_subprotocol != "streamlit":
            blockers.append(
                "Loopback WebSocket handshake with proxy-style Origin was rejected "
                f"(status={ (checks.get('websocket') or {}).get('status_code') }, "
                f"subprotocol={ws_subprotocol})."
            )
        if (checks.get("startup_log") or {}).get("errors_detected"):
            blockers.append(
                "Streamlit startup log contains error/Traceback lines."
            )
    return {
        "schema": "slm_toolgate_live_playground_diagnostics_v1",
        "checked_at_utc": _utc_now(),
        "checks_scope_note": (
            "Import/project checks are local/static. Runtime probe/preflight checks "
            "depend on the current Python runtime (Colab GPU or local workstation). "
            "Server/WebSocket checks are loopback-only. Browser Colab proxy "
            "rendering is explicitly NOT_VERIFIED by this script."
        ),
        "environment": env_check,
        "project_files": project_check,
        "runtime": runtime_check,
        "server": server_section,
        "browser_colab_proxy_verification": browser_verification,
        "staged_verification": staged,
        "summary": {
            "environment_ok": environment_ok,
            "bundle_manifest_ok": bundle_ok,
            "preflight_ok": preflight_ok,
            "server_core_ok": server_core_ok,
            "server_startup_ok": server_startup_ok,
            "backend_health": health_ok,
            "root_and_static_assets": bool(root_ok and static_ok and host_config_ok),
            "server_websocket_handshake_101": ws_ok,
            "proxy_flags_present": flags_ok,
            "browser_colab_proxy_rendered": "NOT_VERIFIED",
            "qwen_loaded": "NOT_VERIFIED",
            "live_inference_executed": "NOT_VERIFIED",
            "ready_for_browser_verification": bool(
                not blockers and server_core_ok and preflight_ok
            ),
            "blockers": blockers,
        },
    }


def _print_human_report(report: Mapping[str, Any]) -> None:
    summary = report.get("summary") or {}
    env = report.get("environment") or {}
    project = report.get("project_files") or {}
    runtime = report.get("runtime") or {}
    server = report.get("server") or {}
    checks = server.get("checks") or {}
    print("SLM-ToolGate Live Playground diagnostics")
    print(f"Checked at (UTC): {report.get('checked_at_utc')}")
    print(f"Runtime mode: {env.get('colab_runtime_mode')}")
    print(f"Python: {env.get('python')} | Streamlit: {(env.get('streamlit') or {}).get('version')}")
    print(f"Project files: {'OK' if project.get('ok') else 'MISSING ' + str(project.get('missing'))}")
    print(f"Imports: {'OK' if env.get('imports_ok') else 'FAILED'}")
    print(f"Runtime probe environment_ready: {runtime.get('environment_ready')}")
    print(f"Launcher preflight ready: {(runtime.get('launcher_preflight') or {}).get('ok')}")
    if runtime.get("blockers"):
        print("Runtime blockers:")
        for item in runtime.get("blockers") or []:
            print(f"  - {item}")
    print(f"Server mode used: {server.get('mode_used')}")
    if checks:
        http = checks.get("http") or {}
        print(f"Health: {(http.get('health') or {}).get('status_code')} body={(http.get('health_body') or '').strip()}")
        print(f"Root page: {(http.get('root') or {}).get('status_code')} markers={(http.get('root') or {}).get('streamlit_shell_markers')}")
        print(f"Host config: {(http.get('host_config') or {}).get('status_code')}")
        assets = checks.get("static_assets") or {}
        print(f"Static assets: {'OK' if assets.get('ok') else 'FAIL'} count={assets.get('count')}")
        flags = checks.get("proxy_flags") or {}
        print(f"Proxy flags on server command: {'OK' if flags.get('ok') else 'MISSING ' + str(flags.get('missing'))}")
        ws = checks.get("websocket") or {}
        print(
            "Loopback WebSocket with proxy-style Origin: "
            f"status={ws.get('status_code')} accepted_101={ws.get('accepted_101')} "
            f"subprotocol={ws.get('subprotocol')} (server-side check only)"
        )
        log = checks.get("startup_log") or {}
        print(f"Startup log errors detected: {log.get('errors_detected')} ({log.get('path')})")
    else:
        print(f"No server inspected: {server.get('detail')}")
    staged = report.get("staged_verification") or {}
    print("Staged verification:")
    for key in sorted(staged):
        print(f"  {key}: {staged[key]}")
    print("Browser Colab proxy verification: NOT_VERIFIED (requires browser DevTools)")
    print("Summary blockers:")
    if summary.get("blockers"):
        for item in summary.get("blockers") or []:
            print(f"  - {item}")
    else:
        print("  - none")
    print(f"Ready for browser verification from runtime checks: {summary.get('ready_for_browser_verification')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--server-mode",
        choices=("auto", "inspect", "spawn"),
        default="auto",
        help=(
            "auto: inspect a running server, otherwise start a temporary one and "
            "stop it; inspect: never start; spawn: always use a temporary server "
            "if the port is free."
        ),
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help=(
            "Skip launcher preflight readiness in the exit decision/blockers. "
            "Useful for local UI/server wiring checks without a GPU; does NOT "
            "skip server/WebSocket checks and does NOT enable any fallback."
        ),
    )
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument(
        "--json-out",
        default=str(ROOT / "results" / "playground" / "playground_diagnostics.json"),
    )
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    args = parser.parse_args(argv)

    report = run_diagnostics(
        host=args.host,
        port=args.port,
        model_path=args.model_path,
        timeout_seconds=args.timeout,
        server_mode=args.server_mode,
        run_launcher_preflight=not args.skip_preflight,
    )
    json_path: Optional[Path] = None
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    else:
        _print_human_report(report)
        if json_path:
            print(f"Full JSON report written to: {json_path}")
    summary = report["summary"]
    ok = bool(
        summary.get("environment_ok")
        and summary.get("bundle_manifest_ok")
        and summary.get("server_core_ok")
        and summary.get("server_startup_ok")
        and (summary.get("preflight_ok") or args.skip_preflight)
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
