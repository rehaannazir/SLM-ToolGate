"""Verify every SHA-256 and file size recorded in `artifacts/manifest.json`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.integrity import verify_artifact_manifest  # noqa: E402
from slm_toolgate.paths import MANIFEST_PATH  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args()
    report = verify_artifact_manifest(args.manifest)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[{status}] artifact manifest: {report['entries_verified']} / "
            f"{report['entries_total']} entries verified"
        )
        if report.get("missing"):
            print("Missing paths:")
            for item in report["missing"]:
                print(f"  - {item}")
        if report.get("mismatched"):
            print("Hash/size mismatches:")
            for item in report["mismatched"]:
                print(f"  - {item['path']}")
        if report.get("error"):
            print(f"Error: {report['error']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
