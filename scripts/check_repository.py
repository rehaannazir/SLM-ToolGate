"""Validate repository structure, documentation links, configs, and artifacts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from repo_checks import run_all_checks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-artifact-checks",
        action="store_true",
        help=(
            "Skip hash checks that require local data/model/results artifacts. "
            "Use only for lightweight CI without restricted benchmark files."
        ),
    )
    args = parser.parse_args()
    checks = run_all_checks(skip_artifact_checks=args.skip_artifact_checks)
    failed = 0
    for check in checks:
        status = "PASS" if check["ok"] else "FAIL"
        print(f"[{status}] {check['name']}: {check['detail']}")
        if not check["ok"]:
            failed += 1
    if args.skip_artifact_checks:
        print("[SKIP] Artifact hash checks were skipped by explicit flag.")
    print(f"\nRepository checks: {len(checks) - failed} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
