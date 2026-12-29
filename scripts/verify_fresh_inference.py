"""Verify fresh RiskGate inference against frozen Phase 4 predictions (all 608 rows)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.model import verify_all_locked_test_predictions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = verify_all_locked_test_predictions()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"[{status}] fresh inference vs frozen Phase 4: "
            f"{result['n_records']} records, "
            f"{result['n_decision_mismatches']} decision mismatches, "
            f"{result['n_probability_mismatches']} probability mismatches "
            f"(tolerance {result['tolerance']:g}); "
            f"max raw diff={result['max_raw_abs_diff']:.3e}, "
            f"max calibrated diff={result['max_calibrated_abs_diff']:.3e}"
        )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
