"""CLI for V3 Stage 5 Llama cross-model live inference feasibility run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.research.feasibility import (  # noqa: E402
    run_llama_cross_model_feasibility,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_llama_cross_model_feasibility()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"[{result['status']}] {result['stage']}: {result['decision']}; "
            f"predictions_generated={result['n_predictions_generated']}"
        )
        print("Outputs:", result["outputs"])
    return 0 if result["status"] in {"DEFERRED", "BLOCKED", "READY_NOT_EXECUTED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
