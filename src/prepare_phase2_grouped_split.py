"""Reproducible grouped-split preparation for the frozen Phase 2 cohort.

This script is a *preparation* utility only. In its default ``check`` mode it
validates the cohort/grouping contract and prints the planned grouped-split
protocol without generating or writing any split assignment.

Modes:
    check   (default) Validate inputs and protocol; no assignment computed.
    preview Compute a proposed assignment in memory and print summary; never
            writes a file.
    execute Persist a proposed split assignment. Not authorized in the current
            Phase 2 freezing task; kept for future reproducible runs.

The splitter assigns whole ``group_id_near_0.9`` groups to exactly one of
train / validation / test using a deterministic group-level shuffle seeded with
``random_state=42`` and proposed 50/25/25 row-ratio targets. Groups never cross
splits and no model training is performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from phase2_common import (
    FEATURE_CONFIG_C,
    OFFICIAL_COHORT_CSV,
    assert_no_forbidden_predictors,
    read_csv_exact,
    sha256_file,
    validate_feature_configurations,
)

GROUP_COLUMN = "group_id_near_0.9"
SPLIT_NAMES: Tuple[str, str, str] = ("train", "validation", "test")
PROPOSED_RATIOS: Tuple[float, float, float] = (0.50, 0.25, 0.25)
RANDOM_STATE = 42


def _validate_parameters(
    ratios: Sequence[float],
    split_names: Sequence[str],
    random_state: int,
) -> Tuple[Tuple[float, ...], Tuple[str, ...]]:
    if len(ratios) != len(split_names) or len(set(split_names)) != len(split_names):
        raise ValueError("ratios and split_names must have the same length and unique names")
    if any(not isinstance(name, str) or not name for name in split_names):
        raise ValueError("split names must be non-empty strings")
    ratio_tuple = tuple(float(r) for r in ratios)
    if any(r <= 0 for r in ratio_tuple):
        raise ValueError("all split ratios must be positive")
    if abs(sum(ratio_tuple) - 1.0) > 1e-9:
        raise ValueError(f"split ratios must sum to 1.0, got {sum(ratio_tuple)}")
    if not isinstance(random_state, (int, np.integer)) or int(random_state) < 0:
        raise ValueError("random_state must be a non-negative integer")
    return ratio_tuple, tuple(split_names)


def assign_grouped_splits(
    frame: pd.DataFrame,
    group_col: str = GROUP_COLUMN,
    ratios: Sequence[float] = PROPOSED_RATIOS,
    split_names: Sequence[str] = SPLIT_NAMES,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """Assign whole groups to splits; never splits a group across splits.

    The deterministic procedure sorts unique group IDs, shuffles them with
    ``numpy.random.RandomState(random_state)``, then greedily assigns each whole
    group to the split with the largest relative row deficit against the target
    ratios. Row counts are approximate (groups are indivisible).
    """
    ratio_tuple, name_tuple = _validate_parameters(ratios, split_names, random_state)
    if group_col not in frame.columns:
        raise KeyError(f"Grouping column missing: {group_col}")
    groups_series = frame[group_col].astype(str)
    if groups_series.str.strip().eq("").any():
        raise ValueError(f"Empty group values found in {group_col}")
    group_sizes = groups_series.value_counts().sort_index()
    unique_groups = sorted(group_sizes.index.tolist())
    if len(unique_groups) < len(name_tuple):
        raise ValueError(
            f"At least {len(name_tuple)} groups are required for {len(name_tuple)} splits"
        )

    rng = np.random.RandomState(int(random_state))
    order = rng.permutation(len(unique_groups))
    shuffled_groups = [unique_groups[i] for i in order]

    total_rows = int(len(frame))
    targets = {name: total_rows * r for name, r in zip(name_tuple, ratio_tuple)}
    assigned_rows = {name: 0 for name in name_tuple}
    group_to_split: Dict[str, str] = {}
    for group in shuffled_groups:
        size = int(group_sizes[group])
        # Choose split with the largest relative remaining deficit.
        best_name = max(
            name_tuple,
            key=lambda name: (
                (targets[name] - assigned_rows[name]) / targets[name]
                if targets[name] > 0
                else float("-inf")
            ),
        )
        group_to_split[group] = best_name
        assigned_rows[best_name] += size

    assignment = groups_series.map(group_to_split)
    if assignment.isna().any():
        raise AssertionError("Some rows were not assigned to a split")
    if assignment.index.tolist() != frame.index.tolist():
        raise AssertionError("Assignment index does not align with input frame")
    validate_split_assignment(frame, assignment, group_col=group_col, split_names=name_tuple)
    return assignment


def validate_split_assignment(
    frame: pd.DataFrame,
    assignment: pd.Series,
    *,
    group_col: str = GROUP_COLUMN,
    split_names: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, Any]:
    """Assert a group-level split has no crossing groups and full coverage."""
    if len(assignment) != len(frame):
        raise ValueError("Assignment length does not match frame length")
    if assignment.isna().any():
        raise ValueError("Assignment contains missing split labels")
    unexpected = set(assignment.astype(str).unique()) - set(split_names)
    if unexpected:
        raise ValueError(f"Unexpected split labels: {sorted(unexpected)}")
    groups = frame[group_col].astype(str)
    group_split_counts = (
        pd.DataFrame({"group": groups.values, "split": assignment.astype(str).values})
        .groupby("group")["split"]
        .nunique()
    )
    crossed = group_split_counts[group_split_counts > 1]
    if len(crossed):
        raise AssertionError(
            f"Group crossing detected for {len(crossed)} groups: {crossed.index[:5].tolist()}"
        )
    summary: Dict[str, Any] = {}
    for name in split_names:
        mask = assignment.astype(str).eq(name)
        summary[name] = {
            "rows": int(mask.sum()),
            "fraction": float(mask.sum() / len(frame)) if len(frame) else 0.0,
            "groups": int(groups[mask.values].nunique()),
        }
    return {
        "group_column": group_col,
        "n_rows": int(len(frame)),
        "n_groups": int(groups.nunique()),
        "groups_crossing_splits": int(len(crossed)),
        "splits": summary,
    }


def check_input_contract(cohort_csv: Path = OFFICIAL_COHORT_CSV) -> Dict[str, Any]:
    """Validate the frozen cohort grouping/feature contract without splitting."""
    if not cohort_csv.exists():
        raise FileNotFoundError(f"Frozen cohort missing: {cohort_csv}")
    validate_feature_configurations()
    assert_no_forbidden_predictors(FEATURE_CONFIG_C, context="split input features")
    frame = read_csv_exact(cohort_csv)
    if GROUP_COLUMN not in frame.columns:
        raise KeyError(f"Cohort missing grouping column: {GROUP_COLUMN}")
    if frame[GROUP_COLUMN].str.strip().eq("").any():
        raise ValueError("Cohort contains empty grouping IDs")
    if frame["id"].duplicated().any():
        raise ValueError("Cohort contains duplicate IDs")
    group_sizes = frame[GROUP_COLUMN].value_counts()
    return {
        "cohort_path": str(cohort_csv),
        "cohort_sha256": sha256_file(cohort_csv),
        "rows": int(len(frame)),
        "groups": int(frame[GROUP_COLUMN].nunique()),
        "max_group_size": int(group_sizes.max()),
        "group_size_distribution": {
            str(int(k)): int(v)
            for k, v in group_sizes.value_counts().sort_index().items()
        },
        "grouping_column": GROUP_COLUMN,
        "proposed_ratios": {
            name: float(ratio) for name, ratio in zip(SPLIT_NAMES, PROPOSED_RATIOS)
        },
        "random_state": RANDOM_STATE,
        "no_group_crossing_guarantee": (
            "Whole groups are assigned to one split only; validated by "
            "validate_split_assignment()."
        ),
        "split_executed": False,
        "split_artifacts_written": [],
    }


def preview_split(
    cohort_csv: Path = OFFICIAL_COHORT_CSV,
    *,
    ratios: Sequence[float] = PROPOSED_RATIOS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Compute an in-memory grouped-split preview; never persists a file."""
    contract = check_input_contract(cohort_csv)
    frame = read_csv_exact(cohort_csv)
    assignment = assign_grouped_splits(
        frame,
        group_col=GROUP_COLUMN,
        ratios=ratios,
        split_names=SPLIT_NAMES,
        random_state=random_state,
    )
    summary = validate_split_assignment(
        frame, assignment, group_col=GROUP_COLUMN, split_names=SPLIT_NAMES
    )
    return {
        "contract": contract,
        "preview_only_not_persisted": True,
        "split_summary": summary,
    }


def execute_split(
    cohort_csv: Path,
    output_csv: Path,
    *,
    ratios: Sequence[float] = PROPOSED_RATIOS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Persist a proposed split assignment. Not used in the freeze task."""
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing split artifact: {output_csv}")
    frame = read_csv_exact(cohort_csv)
    assignment = assign_grouped_splits(
        frame,
        group_col=GROUP_COLUMN,
        ratios=ratios,
        split_names=SPLIT_NAMES,
        random_state=random_state,
    )
    summary = validate_split_assignment(
        frame, assignment, group_col=GROUP_COLUMN, split_names=SPLIT_NAMES
    )
    out = pd.DataFrame(
        {
            "id": frame["id"].values,
            "candidate_row_index": frame["candidate_row_index"].values,
            GROUP_COLUMN: frame[GROUP_COLUMN].values,
            "split": assignment.values,
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8", lineterminator="\n")
    return {
        "output_csv": str(output_csv),
        "sha256": sha256_file(output_csv),
        "split_summary": summary,
        "split_executed": True,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2 grouped-split preparation (default: check only)."
    )
    parser.add_argument("--mode", choices=["check", "preview", "execute"], default="check")
    parser.add_argument("--cohort", type=Path, default=OFFICIAL_COHORT_CSV)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=list(PROPOSED_RATIOS),
        metavar=("TRAIN", "VALIDATION", "TEST"),
    )
    args = parser.parse_args(argv)

    if args.mode == "check":
        payload = check_input_contract(args.cohort)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        print("No split assignment generated or persisted (preparation check only).")
        return 0
    if args.mode == "preview":
        payload = preview_split(
            args.cohort, ratios=args.ratios, random_state=args.random_state
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        print("Preview computed in memory only; no split artifact written.")
        return 0
    if args.output is None:
        parser.error("--output is required for --mode execute")
    payload = execute_split(
        args.cohort,
        args.output,
        ratios=args.ratios,
        random_state=args.random_state,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
