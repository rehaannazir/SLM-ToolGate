"""Launch the Live Playground Streamlit server in a GPU Colab runtime.

The launcher performs real readiness checks (project files, Streamlit, CUDA /
GPU compatibility, pinned local Qwen weights, pinned MiniLM cache, frozen gate
integrity, and free GPU memory) and then starts ``streamlit run app.py`` bound
to ``127.0.0.1`` only. It never loads Qwen in the launcher or notebook kernel:
the Streamlit server process owns the single pinned Qwen instance and loads it
only when the user explicitly clicks the load action in the Playground page.

If CUDA/GPU/weights/artifacts are unavailable the launcher fails closed and
writes an honest ``results/playground/launcher_status.json`` record. No CPU
fallback, model substitution, quantization, or external tunneling is used.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

DEFAULT_PORT = 8501
DEFAULT_MODEL_DIR = Path("/content/qwen25_3b_pinned")
MIN_FREE_VRAM_GB = 9.0
HEALTH_PATH = "/_stcore/health"
# Colab's port proxy terminates TLS and rewrites Host/Origin before forwarding
# to 127.0.0.1. Streamlit's default websocket origin check rejects that
# handshake with HTTP 403, leaving the browser on the loading skeleton forever.
# These flags are only safe because the server remains bound to loopback inside
# the single-user Colab VM and access is gated by the authenticated Colab proxy.
STREAMLIT_PROXY_FLAGS = [
    "--server.enableCORS",
    "false",
    "--server.enableXsrfProtection",
    "false",
    "--server.enableWebsocketCompression",
    "false",
]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _health_ok(host: str, port: int, timeout: float = 2.0) -> Dict[str, Any]:
    url = f"http://{host}:{port}{HEALTH_PATH}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace").strip()
            return {
                "ok": int(getattr(response, "status", 200)) == 200,
                "status_code": int(getattr(response, "status", 200)),
                "body": body,
                "url": url,
            }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "body": None,
            "url": url,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _free_vram_gb() -> Dict[str, Any]:
    """Return actual free/total GPU memory without loading any model."""
    try:
        import torch
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        if not torch.cuda.is_available():
            return {"ok": False, "error": "CUDA is unavailable"}
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return {
            "ok": True,
            "free_gb": round(float(free_bytes) / (1024**3), 2),
            "total_gb": round(float(total_bytes) / (1024**3), 2),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _streamlit_command(
    *, port: int = DEFAULT_PORT, host: str = "127.0.0.1", root: Path = ROOT
) -> List[str]:
    """Build the Streamlit command with Colab-proxy-compatible transport flags."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(root) / "app.py"),
        "--server.address",
        host,
        "--server.port",
        str(int(port)),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        *STREAMLIT_PROXY_FLAGS,
    ]


def _project_checks() -> Dict[str, Any]:
    required = [
        "app.py",
        "configs/runtime_profiles.yaml",
        "src/slm_toolgate/ui/pages/live_playground.py",
        "src/slm_toolgate/services/live_playground.py",
        "src/slm_toolgate/services/stage_events.py",
        "models/lightgbm/C_lightgbm.joblib",
        "models/phase3/selected_calibrator.joblib",
        "results/phase3/crc_threshold_results.csv",
        "data/processed/phase2_official_ast_v1.csv",
        "data/processed/phase2_official_ast_split_v1.csv",
    ]
    missing = [item for item in required if not (ROOT / item).is_file()]
    return {
        "ok": not missing,
        "root": str(ROOT),
        "missing": missing,
        "checked": len(required),
    }


def _streamlit_check() -> Dict[str, Any]:
    try:
        import streamlit
        import importlib.metadata as metadata

        version = metadata.version("streamlit")
        expected_pin = "1.52.2"
        return {
            "ok": version == expected_pin,
            "version": version,
            "expected": expected_pin,
            "detail": (
                f"streamlit {version} matches pinned {expected_pin}"
                if version == expected_pin
                else f"streamlit {version} != pinned {expected_pin}"
            ),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "expected": "1.52.2",
        }


def run_preflight(
    *,
    local_model_path: Optional[str] = None,
    min_free_vram_gb: float = MIN_FREE_VRAM_GB,
) -> Dict[str, Any]:
    """Run real checks; never loads Qwen weights or generates output."""
    from slm_toolgate.services.live_playground import probe_playground_environment

    blockers: List[str] = []
    checks: Dict[str, Any] = {}

    project = _project_checks()
    checks["project"] = project
    for item in project["missing"]:
        blockers.append(f"Missing required project file: {item}")

    streamlit_check = _streamlit_check()
    checks["streamlit"] = streamlit_check
    if not streamlit_check["ok"]:
        blockers.append(
            "Pinned Streamlit 1.52.2 is required: "
            + str(streamlit_check.get("detail") or streamlit_check.get("error"))
        )

    model_path = local_model_path or os.environ.get("SLM_TOOLGATE_QWEN_MODEL_DIR")
    if not model_path:
        candidate = DEFAULT_MODEL_DIR
        model_path = str(candidate) if candidate.is_dir() else None

    probe = probe_playground_environment(local_model_path=model_path)
    checks["runtime_probe"] = probe
    blockers.extend(str(item) for item in (probe.get("blockers") or []))
    if model_path:
        checks["local_model_path"] = str(model_path)
    else:
        blockers.append(
            "Pinned Qwen local snapshot directory not found; set "
            "SLM_TOOLGATE_QWEN_MODEL_DIR or /content/qwen25_3b_pinned"
        )

    memory = _free_vram_gb()
    checks["gpu_memory"] = memory
    if memory.get("ok"):
        if float(memory.get("free_gb", 0.0)) < float(min_free_vram_gb):
            blockers.append(
                f"Only {memory.get('free_gb')} GB free GPU VRAM (require >= "
                f"{min_free_vram_gb} GB). Another Qwen instance (for example in "
                "the notebook kernel) may be loaded. Restart the runtime so the "
                "Streamlit server process owns the only Qwen instance."
            )
    elif probe.get("cuda_unavailable"):
        # CUDA unavailability is already reported by the probe; keep the
        # memory diagnostic for inspection without duplicating blockers.
        pass
    else:
        blockers.append(
            "GPU memory inspection failed: "
            + str(memory.get("error") or "unknown error")
        )

    gate = (probe.get("checks") or {}).get("frozen_gate") or {}
    deduped = list(dict.fromkeys(str(item) for item in blockers if str(item)))
    return {
        "checked_at_utc": _utc_now(),
        "ready": bool(not deduped and project["ok"] and streamlit_check["ok"] and probe.get("environment_ready")),
        "blockers": deduped,
        "checks": checks,
        "pinned_models": {
            "qwen_model_id": "Qwen/Qwen2.5-3B-Instruct",
            "qwen_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "qwen_dtype": "float16",
            "qwen_device": "cuda",
            "minilm_model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "minilm_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        },
        "frozen_gate": {
            "policy": gate.get("policy"),
            "alpha": gate.get("alpha"),
            "lambda_value": gate.get("lambda_value"),
            "model_sha256": gate.get("model_sha256"),
            "calibrator_sha256": gate.get("calibrator_sha256"),
            "crc_results_sha256": gate.get("crc_results_sha256"),
        },
        "note": (
            "Preflight only: no Qwen weights were loaded and no generation was "
            "performed. The Streamlit process will own the single Qwen instance "
            "after the user clicks the explicit model-load action."
        ),
    }


def _write_status(status_path: Path, payload: Dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _log_tail(log_path: Path, max_lines: int = 40) -> str:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(lines[-max_lines:])


def _read_pid(pid_path: Path) -> Optional[int]:
    if not pid_path.exists():
        return None
    try:
        return int(pid_path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def _proc_cmdline(pid: int) -> Optional[List[str]]:
    proc_path = Path("/proc") / str(int(pid)) / "cmdline"
    if not proc_path.is_file():
        return None
    try:
        raw = proc_path.read_bytes()
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        return parts or None
    except Exception:
        return None


def _is_project_streamlit_process(pid: int, *, port: Optional[int] = None) -> bool:
    """Return True only when ``pid`` is a Streamlit process for this project."""
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    cmdline = _proc_cmdline(int(pid))
    if cmdline is None:
        # Non-Linux: cannot inspect cmdline safely; allow explicit --stop to
        # handle the PID recorded by this launcher, but do not auto-replace.
        return port is None
    joined = " ".join(cmdline)
    if "streamlit" not in joined or "app.py" not in joined:
        return False
    if port is not None:
        try:
            index = cmdline.index("--server.port")
            if index + 1 >= len(cmdline) or str(cmdline[index + 1]) != str(int(port)):
                return False
        except ValueError:
            return False
    return True


def _find_project_streamlit_pid_for_port(port: int) -> Optional[int]:
    """Linux/Colab fallback: find this project's Streamlit server on a port."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    own_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == own_pid:
            continue
        try:
            if _is_project_streamlit_process(pid, port=port):
                return pid
        except Exception:
            continue
    return None


def _stop_pid(pid: int, *, pid_path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        try:
            os.kill(pid, 0)
        except OSError:
            if pid_path is not None:
                pid_path.unlink(missing_ok=True)
            return {"stopped": False, "pid": pid, "detail": "Process is not running."}
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.25)
        if pid_path is not None:
            pid_path.unlink(missing_ok=True)
        return {"stopped": True, "pid": pid}
    except Exception as exc:
        return {"stopped": False, "pid": pid, "error": f"{type(exc).__name__}: {exc}"}


def _stop_server(
    pid_path: Path, *, expected_port: Optional[int] = None
) -> Dict[str, Any]:
    if not pid_path.exists():
        return {"stopped": False, "detail": "No PID file found."}
    try:
        pid = _read_pid(pid_path)
        if pid is None:
            pid_path.unlink(missing_ok=True)
            return {"stopped": False, "error": "PID file is unreadable; removed."}
        try:
            os.kill(pid, 0)
        except OSError:
            pid_path.unlink(missing_ok=True)
            return {"stopped": False, "pid": pid, "detail": "Process is not running."}
        if not _is_project_streamlit_process(pid, port=expected_port):
            return {
                "stopped": False,
                "pid": pid,
                "error": (
                    "Refusing to stop PID because it is not the expected "
                    "SLM-ToolGate Streamlit server process."
                ),
            }
        return _stop_pid(pid, pid_path=pid_path)
    except Exception as exc:
        return {"stopped": False, "error": f"{type(exc).__name__}: {exc}"}


def launch_server(
    *,
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    local_model_path: Optional[str] = None,
    timeout_seconds: float = 120.0,
    min_free_vram_gb: float = MIN_FREE_VRAM_GB,
) -> Dict[str, Any]:
    """Start Streamlit detached and wait for its real health endpoint."""
    output_dir = Path(
        os.environ.get("SLM_TOOLGATE_PLAYGROUND_DIR", str(ROOT / "results" / "playground"))
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "launcher_status.json"
    log_path = output_dir / "streamlit_server.log"
    pid_path = output_dir / "streamlit_server.pid"

    preflight = run_preflight(
        local_model_path=local_model_path,
        min_free_vram_gb=min_free_vram_gb,
    )
    base: Dict[str, Any] = {
        "launcher_version": 1,
        "started_at_utc": _utc_now(),
        "mode": "streamlit_live_playground",
        "address": host,
        "port": int(port),
        "url": f"http://{host}:{int(port)}",
        "health_url": f"http://{host}:{int(port)}{HEALTH_PATH}",
        "log_path": str(log_path),
        "status_path": str(status_path),
        "preflight": preflight,
        "streamlit_process_owns_qwen": True,
        "qwen_loaded_in_launcher": False,
        "qwen_loaded_in_notebook_kernel": False,
        "proxy_compatibility": {
            "enableCORS": False,
            "enableXsrfProtection": False,
            "enableWebsocketCompression": False,
            "bind": "loopback_only",
            "reason": (
                "Colab port proxy rewrites Host/Origin and terminates TLS; "
                "Streamlit's default websocket origin check rejects the "
                "handshake and leaves the iframe on the loading skeleton."
            ),
        },
        "note": (
            "The launcher never loads Qwen. After launch, click LOAD PINNED QWEN "
            "MODEL on the Live Playground page; the Streamlit server process "
            "owns the single pinned Qwen instance. Do not run the notebook's "
            "adapter.load() cell in the same runtime."
        ),
    }

    if not preflight["ready"]:
        payload = {
            **base,
            "ready": False,
            "server_started": False,
            "phase": "preflight_failed",
            "checked_at_utc": _utc_now(),
            "blockers": list(preflight["blockers"]),
            "server": {"pid": None, "running": False},
        }
        _write_status(status_path, payload)
        return payload

    replaced_stale_server: Optional[Dict[str, Any]] = None
    if _port_open(host, port):
        # A previous route-A server (possibly from an older extraction that
        # lacked the proxy flags) may still own the port in this runtime. The
        # launcher owns the PID file; stop only a verified project Streamlit
        # process bound to this exact port, then relaunch with the current
        # proxy-compatible command. Unknown processes are never killed.
        old_pid = _read_pid(pid_path)
        if old_pid is not None and not _is_project_streamlit_process(old_pid, port=port):
            old_pid = None
        if old_pid is None:
            old_pid = _find_project_streamlit_pid_for_port(port)
        if old_pid is not None:
            stop_result = _stop_pid(old_pid, pid_path=pid_path if pid_path.exists() else None)
            deadline = time.monotonic() + 10.0
            while _port_open(host, port) and time.monotonic() < deadline:
                time.sleep(0.25)
            if not _port_open(host, port):
                replaced_stale_server = stop_result
            else:
                replaced_stale_server = {
                    **stop_result,
                    "stopped": False,
                    "error": "Process stopped but the port is still in use.",
                }
        if _port_open(host, port):
            payload = {
                **base,
                "ready": False,
                "server_started": False,
                "phase": "port_in_use",
                "checked_at_utc": _utc_now(),
                "blockers": [
                    f"{host}:{port} is already in use by a process that is not "
                    "the verified project Streamlit server. Run the diagnostic "
                    "script (python scripts/diagnose_live_playground.py "
                    "--server-mode inspect) to inspect the process, stop it, "
                    "or choose another --port."
                ],
                "replaced_stale_server": replaced_stale_server,
                "server": {"pid": None, "running": False},
            }
            _write_status(status_path, payload)
            return payload

    env = os.environ.copy()
    if local_model_path:
        env["SLM_TOOLGATE_QWEN_MODEL_DIR"] = str(local_model_path)
    env.setdefault(
        "SLM_TOOLGATE_QWEN_MODEL_DIR",
        str(DEFAULT_MODEL_DIR) if DEFAULT_MODEL_DIR.is_dir() else "",
    )
    env["SLM_TOOLGATE_PLAYGROUND_DIR"] = str(output_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    command = _streamlit_command(port=port, host=host, root=ROOT)
    log_path.write_text(
        f"[{_utc_now()}] Launching Live Playground: {' '.join(command)}\n",
        encoding="utf-8",
    )
    popen_kwargs: Dict[str, Any] = {
        "cwd": str(ROOT),
        "env": env,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:  # pragma: no cover - Windows local launch
        popen_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    with log_path.open("a", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
    pid_path.write_text(str(process.pid), encoding="utf-8")

    deadline = time.monotonic() + float(timeout_seconds)
    health: Dict[str, Any] = {"ok": False, "url": base["health_url"]}
    phase = "starting"
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            phase = "process_exited"
            health = {
                "ok": False,
                "url": base["health_url"],
                "error": f"Streamlit exited with code {return_code}",
            }
            break
        health = _health_ok(host, port)
        if health.get("ok"):
            phase = "ready"
            break
        time.sleep(1.0)

    running = process.poll() is None
    payload = {
        **base,
        "ready": bool(phase == "ready" and health.get("ok")),
        "server_started": bool(process.poll() is None),
        "phase": phase,
        "checked_at_utc": _utc_now(),
        "blockers": [] if phase == "ready" else list(preflight["blockers"]),
        "health": health,
        "replaced_stale_server": replaced_stale_server,
        "server": {
            "pid": process.pid,
            "running": running,
            "return_code": process.poll(),
            "command": command,
            "proxy_flags": list(STREAMLIT_PROXY_FLAGS),
            "log_tail": _log_tail(log_path),
        },
        "access": {
            "browser_colab": (
                "In a browser Colab code cell run: "
                "from google.colab import output; "
                f"output.serve_kernel_port_as_iframe({int(port)}, height=1200)"
            ),
            "vs_code_colab": (
                "In VS Code Colab, open the project in a browser Colab tab and "
                "use the Colab port iframe proxy above; do not expose the port "
                "publicly and do not use ngrok or external tunnels."
            ),
            "loopback_warning": (
                f"The {base['url']} URL is internal to the Colab VM. Do not open "
                "it on your laptop or through a local port-forward: that can hit "
                "a different local CPU-only Streamlit server and show CUDA GPU "
                "unavailable. Use the Colab port-proxy iframe instead."
            ),
            "inference_policy": (
                "The page itself shows MODEL NOT LOADED until you click LOAD "
                "PINNED QWEN MODEL; it never claims SYSTEM READY just because "
                "the page loaded."
            ),
        },
    }
    if not payload["ready"]:
        payload["blockers"] = list(payload["blockers"]) + [
            f"Streamlit health check did not become ready (phase={phase})"
        ]
    _write_status(status_path, payload)
    return payload


def _print(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-only", action="store_true", help="Run preflight checks only.")
    parser.add_argument("--stop", action="store_true", help="Stop a previously launched server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--min-free-vram-gb", type=float, default=MIN_FREE_VRAM_GB)
    args = parser.parse_args(argv)

    output_dir = Path(
        os.environ.get("SLM_TOOLGATE_PLAYGROUND_DIR", str(ROOT / "results" / "playground"))
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "launcher_status.json"
    pid_path = output_dir / "streamlit_server.pid"

    if args.stop:
        result = _stop_server(pid_path)
        _print(result)
        return 0 if result.get("stopped") else 1

    if args.status_only:
        preflight = run_preflight(
            local_model_path=args.model_path,
            min_free_vram_gb=args.min_free_vram_gb,
        )
        preflight["phase"] = "status_only"
        _write_status(status_path, preflight)
        _print(preflight)
        return 0 if preflight["ready"] else 2

    payload = launch_server(
        port=args.port,
        host=args.host,
        local_model_path=args.model_path,
        timeout_seconds=args.timeout,
        min_free_vram_gb=args.min_free_vram_gb,
    )
    _print(payload)
    return 0 if payload.get("ready") else 2


if __name__ == "__main__":
    raise SystemExit(main())
