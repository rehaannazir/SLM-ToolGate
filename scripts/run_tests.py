"""Run the full pytest suite from the repository root with UTF-8 output."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    command = [sys.executable, "-m", "pytest", "-q", *sys.argv[1:]]
    print("Running:", " ".join(command))
    completed = subprocess.run(command, cwd=str(ROOT), env=env)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
