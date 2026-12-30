"""CLI for V3 Stage 4 live Qwen schema-drift re-inference feasibility run."""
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
    QWEN_MODEL_ID,
    QWEN_REVISION,
    inspect_local_model,
    run_qwen_schema_drift_feasibility,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()
    if args.model_path is not None:
        cache = inspect_local_model(
            QWEN_MODEL_ID, revision=QWEN_REVISION, local_path=args.model_path
        )
        if not cache["weights_available"]:
            print(
                "Provided --model-path does not contain usable model weight files:",
                json.dumps(cache, indent=2),
            )
            return 2
    result = run_qwen_schema_drift_feasibility()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"[{result['status']}] {result['stage']}: {result['decision']}; "
            f"predictions_generated={result['n_predictions_generated']}"
        )
        print("Blockers:", "; ".join(result["environment"]["blockers"]))
        print("Outputs:", result["outputs"])
    return 0 if result["status"] in {"BLOCKED", "READY_NOT_EXECUTED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
