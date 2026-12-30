"""Small HTTP health-check helper for the local container image."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501/_stcore/health")
    parser.add_argument("--timeout", type=float, default=4.0)
    args = parser.parse_args()
    try:
        with urllib.request.urlopen(args.url, timeout=args.timeout) as response:
            body = response.read(200).decode("utf-8", errors="replace").strip()
            ok = 200 <= response.status < 300
            print(json.dumps({"ok": ok, "status": response.status, "body": body}))
            return 0 if ok else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
