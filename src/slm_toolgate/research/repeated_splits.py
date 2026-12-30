"""Repeated group-disjoint split audit (V3 Stage 3).

Uses only frozen out-of-sample predictions:

* the 608 frozen calibration-partition predictions, and
* the 608 frozen locked-test predictions,

both produced by the frozen LightGBM C model and frozen Platt calibrator. For
each deterministic repeated split, near-duplicate groups from this 1,216-row
pool are randomly partitioned into a calibration arm and a held-out
evaluation arm. The CRC threshold is selected on the calibration arm labels
only using the frozen ``select_group_level_crc_threshold`` implementation and
then evaluated on the held-out arm. No model, calibrator, or frozen threshold
is changed, and no artifact under the frozen Phase 1-4 manifest is modified.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

try:  # Source checkout: use the frozen Phase 3 CRC implementation.
    from phase3_conformal_risk_control import (
        corrected_risk_bound,
        select_group_level_crc_threshold,
    )
except ModuleNotFoundError:  # installed wheel: keep module importable, fail on use
    _CRC_IMPORT_ERROR = "phase3_conformal_risk_control is unavailable outside the source checkout"

    def corrected_risk_bound(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError(_CRC_IMPORT_ERROR)

    def select_group_level_crc_threshold(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError(_CRC_IMPORT_ERROR)

ROOT = Path(__file__).resolve().parents[3]
PHASE3_DIR = ROOT / "results" / "phase3"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "v3" / "stage3_repeated_splits"
DEFAULT_REPORT = ROOT / "reports" / "REPEATED_SPLIT_ANALYSIS_REPORT.md"

GROUP_COLUMN = "group_id_near_0.9"
ALPHA = 0.05
DEFAULT_N_SPLITS = 1000
DEFAULT_SEED = 20261230
PRIMARY_LAMBDA = 0.17501723653727247

FROZEN_CALIBRATION_PREDICTIONS = PHASE3_DIR / "calibrated_calibration_predictions.csv"
FROZEN_TEST_PREDICTIONS = PHASE3_DIR / "calibrated_locked_test_predictions.csv"
FROZEN_COHORT = ROOT / "data" / "processed" / "phase2_official_ast_v1.csv"


class RepeatedSplitError(RuntimeError):
    """Raised when the repeated-split audit cannot satisfy its preconditions."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value)!r}")


def load_out_of_sample_pool() -> pd.DataFrame:
    """Merge frozen calibration/test predictions with metadata only."""
    for path in (
        FROZEN_CALIBRATION_PREDICTIONS,
        FROZEN_TEST_PREDICTIONS,
        FROZEN_COHORT,
    ):
        if not path.exists():
            raise RepeatedSplitError(f"Required frozen input missing: {path}")

    calibration = pd.read_csv(
        FROZEN_CALIBRATION_PREDICTIONS, float_precision="round_trip"
    )
    test = pd.read_csv(FROZEN_TEST_PREDICTIONS, float_precision="round_trip")
    calibration = calibration.assign(source_partition="calibration")
    test = test.assign(source_partition="locked_test")
    predictions = pd.concat([calibration, test], ignore_index=True)
    if predictions["id"].astype(str).duplicated().any():
        raise RepeatedSplitError("Duplicate record identifiers in frozen prediction pool")

    cohort = pd.read_csv(FROZEN_COHORT, float_precision="round_trip")
    metadata = cohort[["id", GROUP_COLUMN, "y_loss", "category_short"]].copy()
    if metadata["id"].astype(str).duplicated().any():
        raise RepeatedSplitError("Duplicate record identifiers in frozen cohort")
    merged = predictions.merge(
        metadata, on="id", how="left", validate="one_to_one", suffixes=("", "_meta")
    )
    required = {"id", "calibrated_probability", GROUP_COLUMN, "y_loss"}
    missing = required - set(merged.columns)
    if missing:
        raise RepeatedSplitError(f"Pool missing required columns: {sorted(missing)}")
    if merged[list(required)].isna().any().any():
        raise RepeatedSplitError("Pool contains missing required values")
    if len(merged) != 1216:
        raise RepeatedSplitError(
            f"Expected 1,216 calibration+locked-test rows, found {len(merged)}"
        )
    probs = merged["calibrated_probability"].astype(float).to_numpy()
    if ((probs < 0.0) | (probs > 1.0) | ~np.isfinite(probs)).any():
        raise RepeatedSplitError("Calibrated probabilities must lie in [0, 1]")
    merged["y_loss"] = merged["y_loss"].astype(int)
    if not set(merged["y_loss"].unique()).issubset({0, 1}):
        raise RepeatedSplitError("y_loss must be binary")
    return merged


def _split_groups(
    group_ids: Iterable[str], *, seed: int, target_calibration_rows: int,
    row_groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean calibration/evaluation masks over rows for one split.

    Groups are permuted with the seeded generator and assigned to calibration
    until the target row count is reached or exceeded. Both arms remain
    group-disjoint by construction.
    """
    groups = np.asarray(sorted(set(str(g) for g in group_ids)), dtype=object)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    counts = pd.Series(row_groups).value_counts().to_dict()
    selected: set[str] = set()
    total = 0
    for index in order:
        group = str(groups[index])
        if total >= target_calibration_rows and len(selected) > 0:
            break
        # Reserve at least one group for evaluation.
        if len(selected) >= len(groups) - 1:
            break
        selected.add(group)
        total += int(counts.get(group, 0))
    calibration_mask = np.array([str(g) in selected for g in row_groups], dtype=bool)
    if not calibration_mask.any() or calibration_mask.all():
        raise RepeatedSplitError("Repeated split produced an empty arm")
    return calibration_mask, ~calibration_mask


@dataclass(frozen=True)
class SplitMetrics:
    split_index: int
    seed: int
    n_calibration_rows: int
    n_calibration_groups: int
    n_evaluation_rows: int
    n_evaluation_groups: int
    lambda_selected: float
    zero_coverage_fallback: bool
    calibration_corrected_bound: float
    evaluation_execution_coverage: float
    evaluation_empirical_joint_risk: float
    evaluation_conditional_failure_rate: Optional[float]
    evaluation_group_mean_bounded_loss: float
    evaluation_group_bounded_loss_bound: float
    calibration_group_bound_violated: bool
    frozen_lambda_coverage: float
    frozen_lambda_joint_risk: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "split_index": self.split_index,
            "seed": self.seed,
            "n_calibration_rows": self.n_calibration_rows,
            "n_calibration_groups": self.n_calibration_groups,
            "n_evaluation_rows": self.n_evaluation_rows,
            "n_evaluation_groups": self.n_evaluation_groups,
            "lambda_selected": self.lambda_selected,
            "zero_coverage_fallback": self.zero_coverage_fallback,
            "calibration_corrected_bound": self.calibration_corrected_bound,
            "evaluation_execution_coverage": self.evaluation_execution_coverage,
            "evaluation_empirical_joint_risk": self.evaluation_empirical_joint_risk,
            "evaluation_conditional_failure_rate": (
                None
                if self.evaluation_conditional_failure_rate is None
                or not np.isfinite(self.evaluation_conditional_failure_rate)
                else self.evaluation_conditional_failure_rate
            ),
            "evaluation_group_mean_bounded_loss": self.evaluation_group_mean_bounded_loss,
            "evaluation_group_bounded_loss_bound": self.evaluation_group_bounded_loss_bound,
            "calibration_group_bound_violated": self.calibration_group_bound_violated,
            "frozen_lambda_coverage": self.frozen_lambda_coverage,
            "frozen_lambda_joint_risk": self.frozen_lambda_joint_risk,
        }


def _group_mean_loss(
    selected: np.ndarray, y_loss: np.ndarray, groups: np.ndarray
) -> float:
    losses = selected.astype(float) * y_loss.astype(float)
    frame = pd.DataFrame({"group": groups, "loss": losses})
    return float(frame.groupby("group")["loss"].mean().mean())


def evaluate_repeated_split(
    pool: pd.DataFrame,
    *,
    split_index: int,
    seed: int,
    target_calibration_rows: int = 608,
    alpha: float = ALPHA,
) -> SplitMetrics:
    """Run one group-disjoint split: select lambda on calibration, score eval."""
    scores = pool["calibrated_probability"].astype(float).to_numpy()
    y_loss = pool["y_loss"].astype(int).to_numpy()
    groups = pool[GROUP_COLUMN].astype(str).to_numpy()
    calibration_mask, evaluation_mask = _split_groups(
        pool[GROUP_COLUMN].astype(str),
        seed=seed,
        target_calibration_rows=target_calibration_rows,
        row_groups=groups,
    )

    selection = select_group_level_crc_threshold(
        scores[calibration_mask],
        y_loss[calibration_mask],
        groups[calibration_mask],
        alpha=alpha,
    )
    if selection.get("lambda_selected") is None:
        # Frozen implementation signals infeasible selection with a None
        # threshold and zero_coverage fallback. Preserve that failure mode
        # explicitly instead of silently substituting a threshold.
        lam = 0.0
        zero_fallback = True
        calibration_bound = float(
            selection.get("crc_corrected_risk_bound", 1.0)
        )
    else:
        lam = float(selection["lambda_selected"])
        zero_fallback = bool(selection.get("zero_coverage_fallback", False))
        calibration_bound = float(
            selection.get("crc_corrected_risk_bound", np.nan)
        )

    eval_scores = scores[evaluation_mask]
    eval_y = y_loss[evaluation_mask]
    eval_groups = groups[evaluation_mask]
    selected = eval_scores <= lam
    n_eval = int(evaluation_mask.sum())
    n_eval_groups = int(len(set(eval_groups)))
    executed = int(selected.sum())
    failures = float((selected.astype(float) * eval_y).sum())
    coverage = executed / n_eval if n_eval else float("nan")
    joint_risk = failures / n_eval if n_eval else float("nan")
    conditional = failures / executed if executed else float("nan")
    group_mean = _group_mean_loss(selected, eval_y, eval_groups)
    group_bound = corrected_risk_bound(group_mean * n_eval_groups, n_eval_groups)

    frozen_selected = eval_scores <= PRIMARY_LAMBDA
    frozen_coverage = float(frozen_selected.mean())
    frozen_joint_risk = float(
        (frozen_selected.astype(float) * eval_y).sum() / n_eval
    )

    return SplitMetrics(
        split_index=split_index,
        seed=seed,
        n_calibration_rows=int(calibration_mask.sum()),
        n_calibration_groups=int(selection.get("n_calibration_units", 0)),
        n_evaluation_rows=n_eval,
        n_evaluation_groups=n_eval_groups,
        lambda_selected=lam,
        zero_coverage_fallback=zero_fallback,
        calibration_corrected_bound=calibration_bound,
        evaluation_execution_coverage=coverage,
        evaluation_empirical_joint_risk=joint_risk,
        evaluation_conditional_failure_rate=conditional,
        evaluation_group_mean_bounded_loss=group_mean,
        evaluation_group_bounded_loss_bound=group_bound,
        calibration_group_bound_violated=bool(calibration_bound > alpha + 1e-12),
        frozen_lambda_coverage=frozen_coverage,
        frozen_lambda_joint_risk=frozen_joint_risk,
    )


def run_repeated_split_audit(
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    seed: int = DEFAULT_SEED,
    target_calibration_rows: int = 608,
    alpha: float = ALPHA,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT,
) -> Dict[str, Any]:
    """Run the deterministic repeated group-disjoint split analysis.

    Writes only to V3-isolated output paths under
    ``results/v3/stage3_repeated_splits/`` and a new V3 report.
    """
    if n_splits < 500:
        raise RepeatedSplitError("Stage 3 requires at least 500 repeated splits")
    pool = load_out_of_sample_pool()
    rows: List[Dict[str, Any]] = []
    for index in range(n_splits):
        split_seed = int(seed) + index * 7919
        metrics = evaluate_repeated_split(
            pool,
            split_index=index,
            seed=split_seed,
            target_calibration_rows=target_calibration_rows,
            alpha=alpha,
        )
        rows.append(metrics.as_dict())
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RepeatedSplitError("No repeated-split metrics were produced")

    def _summary(column: str) -> Dict[str, float]:
        values = frame[column].astype(float)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "p05": float(values.quantile(0.05)),
            "median": float(values.median()),
            "p95": float(values.quantile(0.95)),
            "max": float(values.max()),
        }

    valid_conditional = frame["evaluation_conditional_failure_rate"].dropna()
    overall = {
        "status": "COMPLETE",
        "n_splits": int(n_splits),
        "seed": int(seed),
        "alpha": float(alpha),
        "loss_unit": "near_duplicate_groups",
        "pool_rows": int(len(pool)),
        "pool_groups": int(pool[GROUP_COLUMN].nunique()),
        "pool_definition": (
            "608 frozen calibration-partition rows + 608 frozen locked-test rows; "
            "all calibrated probabilities are out-of-sample with respect to the "
            "frozen model and calibrator; groups are never split across arms"
        ),
        "zero_coverage_fallbacks": int(frame["zero_coverage_fallback"].sum()),
        "calibration_bound_violation_rate": float(
            frame["calibration_group_bound_violated"].mean()
        ),
        "evaluation_empirical_joint_risk_above_alpha_rate": float(
            (frame["evaluation_empirical_joint_risk"] > alpha).mean()
        ),
        "evaluation_group_bounded_loss_above_alpha_rate": float(
            (frame["evaluation_group_bounded_loss_bound"] > alpha).mean()
        ),
        "lambda_selected": _summary("lambda_selected"),
        "evaluation_execution_coverage": _summary("evaluation_execution_coverage"),
        "evaluation_empirical_joint_risk": _summary("evaluation_empirical_joint_risk"),
        "evaluation_conditional_failure_rate": (
            {
                "n_defined": int(len(valid_conditional)),
                "mean": float(valid_conditional.mean()),
                "std": float(valid_conditional.std(ddof=1)),
                "min": float(valid_conditional.min()),
                "p05": float(valid_conditional.quantile(0.05)),
                "median": float(valid_conditional.median()),
                "p95": float(valid_conditional.quantile(0.95)),
                "max": float(valid_conditional.max()),
            }
            if len(valid_conditional)
            else {"n_defined": 0}
        ),
        "evaluation_group_mean_bounded_loss": _summary(
            "evaluation_group_mean_bounded_loss"
        ),
        "frozen_lambda_coverage": _summary("frozen_lambda_coverage"),
        "frozen_lambda_joint_risk": _summary("frozen_lambda_joint_risk"),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "repeated_split_metrics.csv"
    summary_path = output_dir / "repeated_split_summary.json"
    manifest_path = output_dir / "manifest.json"
    hashes_path = output_dir / "hashes.json"

    frame.to_csv(metrics_path, index=False)
    summary_payload = {
        "audit": "v3_stage3_repeated_group_disjoint_splits",
        "inputs": {
            "calibration_predictions": str(
                FROZEN_CALIBRATION_PREDICTIONS.relative_to(ROOT)
            ).replace("\\", "/"),
            "locked_test_predictions": str(
                FROZEN_TEST_PREDICTIONS.relative_to(ROOT)
            ).replace("\\", "/"),
            "cohort": str(FROZEN_COHORT.relative_to(ROOT)).replace("\\", "/"),
            "calibration_predictions_sha256": _sha256(
                FROZEN_CALIBRATION_PREDICTIONS
            ),
            "locked_test_predictions_sha256": _sha256(FROZEN_TEST_PREDICTIONS),
            "cohort_sha256": _sha256(FROZEN_COHORT),
        },
        "overall": overall,
        "percentile_table": {
            column: {
                q: float(frame[column].astype(float).quantile(float(q)))
                for q in ("0.01", "0.05", "0.25", "0.50", "0.75", "0.95", "0.99")
            }
            for column in (
                "lambda_selected",
                "evaluation_execution_coverage",
                "evaluation_empirical_joint_risk",
                "evaluation_group_mean_bounded_loss",
                "evaluation_conditional_failure_rate",
            )
        },
        "notes": [
            "No retraining, no calibrator refit, no change to frozen alpha or lambda.",
            "CRC threshold is selected afresh per repeated split on calibration-arm labels only.",
            "Evaluation-arm labels are used only for descriptive scoring.",
            "CRC targets expected group-uniform mean bounded loss, not conditional failure rate.",
        ],
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )

    artifacts = [metrics_path, summary_path]
    manifest = {
        "audit": "v3_stage3_repeated_group_disjoint_splits",
        "n_artifacts": len(artifacts),
        "artifacts": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in artifacts
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    hashes = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    hashes_path.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    report = _render_report(summary_payload, len(frame))
    report_path.write_text(report, encoding="utf-8")
    summary_payload["outputs"] = {
        "metrics_csv": str(metrics_path.relative_to(ROOT)).replace("\\", "/"),
        "summary_json": str(summary_path.relative_to(ROOT)).replace("\\", "/"),
        "manifest_json": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "hashes_json": str(hashes_path.relative_to(ROOT)).replace("\\", "/"),
        "report_md": str(report_path.relative_to(ROOT)).replace("\\", "/"),
    }
    return summary_payload


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _render_report(payload: Dict[str, Any], n_rows: int) -> str:
    o = payload["overall"]
    lam = o["lambda_selected"]
    cov = o["evaluation_execution_coverage"]
    risk = o["evaluation_empirical_joint_risk"]
    cond = o["evaluation_conditional_failure_rate"]
    grp = o["evaluation_group_mean_bounded_loss"]
    return f"""# V3 Stage 3: Repeated Group-Disjoint Split Analysis

**Status:** `{o['status']}`  
**Generated by:** `src/run_repeated_split_analysis.py`  
**Outputs:** `results/v3/stage3_repeated_splits/` (isolated V3 path)

## 1. Question and design

The frozen locked-test evaluation is a single group-disjoint split. This audit
measures sensitivity to split randomness using **{o['n_splits']} repeated
group-disjoint splits** of the 1,216 out-of-sample rows formed by the frozen
608-row calibration partition and frozen 608-row locked-test partition.

- **Frozen artifacts only:** frozen LightGBM C probabilities and frozen Platt
  calibrator outputs. No model was retrained; no calibrator was refit.
- **No frozen threshold reuse inside the audit:** for every split, a fresh CRC
  threshold is selected on the calibration arm only via the frozen Phase 3
  `select_group_level_crc_threshold` (`alpha={o['alpha']}`, unit=
  `near_duplicate_groups`).
- **Group disjointness:** near-duplicate groups are assigned wholly to one arm.
- **Evaluation labels:** used only for descriptive scoring on the held-out arm.
- **Scope:** this is not a new distribution-free guarantee. CRC targets
  expected group-uniform mean bounded loss under exchangeability; conditional
  failure rate is reported descriptively.

Inputs (SHA-256 pinning and paths are recorded in `repeated_split_summary.json`):
`results/phase3/calibrated_calibration_predictions.csv`,
`results/phase3/calibrated_locked_test_predictions.csv`, and
`data/processed/phase2_official_ast_v1.csv`.

## 2. Pool

| Quantity | Value |
|---|---:|
| Out-of-sample rows | {o['pool_rows']} |
| Near-duplicate groups | {o['pool_groups']} |
| Safe threshold-selection fallbacks (`lambda_selected is None`) | {o['zero_coverage_fallbacks']} |
| Per-split metric rows written | {n_rows} |

## 3. Selected CRC threshold across splits

| Statistic | Lambda |
|---|---:|
| Mean | {_fmt(lam['mean'], 6)} |
| Std | {_fmt(lam['std'], 6)} |
| Min | {_fmt(lam['min'], 6)} |
| 5th percentile | {_fmt(lam['p05'], 6)} |
| Median | {_fmt(lam['median'], 6)} |
| 95th percentile | {_fmt(lam['p95'], 6)} |
| Max | {_fmt(lam['max'], 6)} |
| Frozen primary lambda (reference) | {PRIMARY_LAMBDA:.17g} |

## 4. Held-out evaluation metrics

| Metric | Mean | Std | P05 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Execution coverage | {_fmt(cov['mean'])} | {_fmt(cov['std'])} | {_fmt(cov['p05'])} | {_fmt(cov['median'])} | {_fmt(cov['p95'])} |
| Empirical joint risk | {_fmt(risk['mean'])} | {_fmt(risk['std'])} | {_fmt(risk['p05'])} | {_fmt(risk['median'])} | {_fmt(risk['p95'])} |
| Group mean bounded loss | {_fmt(grp['mean'])} | {_fmt(grp['std'])} | {_fmt(grp['p05'])} | {_fmt(grp['median'])} | {_fmt(grp['p95'])} |
| Conditional failure rate (defined splits n={cond['n_defined']}) | {_fmt(cond.get('mean', float('nan')))} | {_fmt(cond.get('std', float('nan')))} | {_fmt(cond.get('p05', float('nan')))} | {_fmt(cond.get('median', float('nan')))} | {_fmt(cond.get('p95', float('nan')))} |

Tail rates:

- Held-out empirical joint risk > alpha (`{o['alpha']}`): **{o['evaluation_empirical_joint_risk_above_alpha_rate']:.4f}** of splits.
- Held-out group bounded-loss bound > alpha: **{o['evaluation_group_bounded_loss_above_alpha_rate']:.4f}** of splits.
- Calibration-arm corrected bound > alpha (implementation check): **{o['calibration_bound_violation_rate']:.4f}**.

The frozen threshold as a fixed reference achieved mean evaluation coverage
{_fmt(o['frozen_lambda_coverage']['mean'])} and mean empirical joint risk
{_fmt(o['frozen_lambda_joint_risk']['mean'])}.

## 5. Interpretation

- Repeated split selection varies in lambda and coverage because group-level
  CRC is finite-sample and depends on which groups land in calibration.
- The realized group-level bound can exceed alpha on individual splits even
  when the calibration bound satisfies CRC; the method controls an expectation
  under exchangeability, not a per-split deterministic guarantee.
- Conditional failure rate among executed calls is not controlled and remains
  a separate descriptive quantity.
- No frozen model, calibrator, threshold, split, label, or historical report
  was changed. Outputs are new and isolated under
  `results/v3/stage3_repeated_splits/`.

## 6. Reproduce

```powershell
python src/run_repeated_split_analysis.py
```
"""
