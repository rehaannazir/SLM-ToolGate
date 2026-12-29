"""Launch the real Streamlit server briefly and verify the HTTP health endpoint."""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()

    port = _free_port()
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.address=127.0.0.1",
        "--server.port",
        str(port),
    ]
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + args.timeout
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        healthy = False
        last_error = None
        while time.time() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                print(f"[FAIL] Streamlit exited early with code {process.returncode}")
                print(output[-3000:])
                return 1
            try:
                response = requests.get(health_url, timeout=1.5)
                if response.status_code == 200 and response.text.strip() == "ok":
                    healthy = True
                    break
            except Exception as exc:  # server not ready yet
                last_error = exc
            time.sleep(0.4)
        if not healthy:
            print(f"[FAIL] Streamlit health check did not become ready: {last_error}")
            return 1
        root_response = requests.get(f"http://127.0.0.1:{port}/", timeout=5)
        if root_response.status_code != 200:
            print(f"[FAIL] App root returned HTTP {root_response.status_code}")
            return 1
        print(
            f"[PASS] Streamlit server healthy on port {port}; health endpoint = ok; "
            "app root HTTP 200"
        )
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
