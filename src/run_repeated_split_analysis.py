"""CLI for V3 Stage 3 repeated group-disjoint split analysis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.research.repeated_splits import (  # noqa: E402
    ALPHA,
    DEFAULT_N_SPLITS,
    DEFAULT_SEED,
    run_repeated_split_audit,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_repeated_split_audit(
        n_splits=args.n_splits, seed=args.seed, alpha=args.alpha
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        o = result["overall"]
        print(
            f"[{o['status']}] repeated splits: {o['n_splits']} splits; "
            f"mean lambda={o['lambda_selected']['mean']:.6f}; "
            f"mean coverage={o['evaluation_execution_coverage']['mean']:.4f}; "
            f"mean empirical joint risk={o['evaluation_empirical_joint_risk']['mean']:.4f}; "
            f"group-bound > alpha rate={o['evaluation_group_bounded_loss_above_alpha_rate']:.4f}"
        )
        print("Outputs:", result["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
