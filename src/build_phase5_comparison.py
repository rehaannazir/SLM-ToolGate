"""Build consolidated Phase 5 comparison table, summary JSON, and figures.

All inputs are generated Phase 5 exploratory outputs read-only; frozen Phase
1-4 artifacts are hash-verified before and after generation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import compare_snapshots, snapshot_frozen_artifacts, verify_all_frozen_artifacts  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase5_common import (  # noqa: E402
    CROSS_MODEL_DIR,
    PHASE5_COMPARISON_CSV,
    PHASE5_COMPARISON_SUMMARY_JSON,
    PHASE5_FIGURES_DIR,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    SCHEMA_DRIFT_DIR,
    WINDOW_DIR,
    ensure_phase5_directories,
    read_json_file,
    relpath,
    write_csv_file,
    write_json,
)

SCHEMA_DRIFT_METRICS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_metrics.csv"
SCHEMA_DRIFT_PREDICTIONS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_predictions.csv"
SCHEMA_DRIFT_SUMMARY_JSON = SCHEMA_DRIFT_DIR / "schema_drift_summary.json"
WINDOW_SUMMARY_CSV = WINDOW_DIR / "window_recalibration_summary.csv"
WINDOW_SUMMARY_JSON = WINDOW_DIR / "window_recalibration_summary.json"
CROSS_MODEL_FEASIBILITY_JSON = CROSS_MODEL_DIR / "cross_model_feasibility.json"

SCHEMA_DRIFT_FIGURE = PHASE5_FIGURES_DIR / "schema_drift_comparison.png"
WINDOW_FIGURE = PHASE5_FIGURES_DIR / "window_recalibration_comparison.png"
COVERAGE_RISK_FIGURE = PHASE5_FIGURES_DIR / "coverage_risk_comparison.png"
CALIBRATION_DRIFT_FIGURE = PHASE5_FIGURES_DIR / "calibration_drift_comparison.png"


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _bool_to_rate(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if bool(value) else 0.0
    try:
        if pd.isna(value):
            return float("nan")
    except Exception:
        pass
    return float(bool(value))


def build_comparison_frame() -> pd.DataFrame:
    drift_metrics = pd.read_csv(SCHEMA_DRIFT_METRICS_CSV, float_precision="round_trip")
    drift_summary = read_json_file(SCHEMA_DRIFT_SUMMARY_JSON)
    window_summary = pd.read_csv(WINDOW_SUMMARY_CSV, float_precision="round_trip")
    window_meta = read_json_file(WINDOW_SUMMARY_JSON)
    cross_status = read_json_file(CROSS_MODEL_FEASIBILITY_JSON)

    rows: List[Dict[str, Any]] = []
    drift_display = {
        "frozen_gate_baseline": "Frozen RiskGate baseline (original schema/labels)",
        "frozen_gate_schema_drift": "Frozen RiskGate under schema drift (drift labels)",
        "all_execute_baseline_original_labels": "All-execute baseline (original labels)",
        "all_execute_baseline_drift_labels": "All-execute baseline (drift labels)",
    }
    for _, row in drift_metrics.iterrows():
        scenario_key = str(row["scenario"])
        if scenario_key not in drift_display:
            continue
        rows.append(
            {
                "experiment": "A_schema_drift",
                "status": "completed",
                "scenario": drift_display[scenario_key],
                "scenario_key": scenario_key,
                "policy": row["policy"],
                "k": float("nan"),
                "feature_source": row["feature_source"],
                "label_source": row["label_source"],
                "n_eval_rows": int(row["n_eval_rows"]),
                "n_eval_groups": int(row["n_eval_groups"]),
                "n_windows": 1,
                "executed_calls": int(row["executed_calls"]),
                "execution_coverage": float(row["execution_coverage"]),
                "executed_failures": int(row["executed_failures"]),
                "empirical_joint_risk": float(row["empirical_joint_risk"]),
                "conditional_failure_rate": float(row["conditional_failure_rate"]),
                "group_mean_bounded_loss": float(row["group_mean_bounded_loss"]),
                "evaluation_corrected_bound": float(row["evaluation_corrected_bound"]),
                "realized_group_risk_violation_rate": _bool_to_rate(
                    row["group_realized_risk_violation"]
                ),
                "row_joint_risk_violation_rate": _bool_to_rate(
                    row["row_joint_risk_violation"]
                ),
                "evaluation_bound_violation_rate": _bool_to_rate(
                    row["evaluation_bound_violation"]
                ),
                "conditional_rate_exceeds_alpha_rate": _bool_to_rate(
                    row["conditional_rate_exceeds_alpha"]
                ),
                "lambda_mean": float(row["lambda"]),
                "lambda_std": 0.0,
                "zero_fallback_rate": 0.0,
                "notes": "Paired exploratory reuse of frozen 608 locked-test rows; synthetic feature-level drift, not actual Qwen re-inference.",
            }
        )

    for _, row in window_summary.iterrows():
        policy = str(row["policy"])
        rows.append(
            {
                "experiment": "B_window_recalibration",
                "status": "completed",
                "scenario": (
                    f"k={int(row['k'])} | window-recalibrated CRC"
                    if policy == "window_policy"
                    else f"k={int(row['k'])} | frozen CRC comparator"
                ),
                "scenario_key": f"k{int(row['k'])}_{policy}",
                "policy": policy,
                "k": int(row["k"]),
                "feature_source": "frozen Phase 4 calibrated probabilities",
                "label_source": "frozen labels (evaluation only)",
                "n_eval_rows": float(row["evaluation_rows_mean"]),
                "n_eval_groups": int(row["evaluation_groups_per_window"]),
                "n_windows": int(row["n_windows"]),
                "executed_calls": float(row["executed_calls_mean"]),
                "execution_coverage": float(row["execution_coverage_mean"]),
                "executed_failures": float(row["executed_failures_mean"]),
                "empirical_joint_risk": float(row["empirical_joint_risk_mean"]),
                "conditional_failure_rate": float(row["conditional_failure_rate_median"]),
                "group_mean_bounded_loss": float(row["group_mean_bounded_loss_mean"]),
                "evaluation_corrected_bound": float(row["evaluation_corrected_bound_mean"]),
                "realized_group_risk_violation_rate": float(
                    row["realized_group_risk_violation_rate"]
                ),
                "row_joint_risk_violation_rate": float(row["row_joint_risk_violation_rate"]),
                "evaluation_bound_violation_rate": float(
                    row["evaluation_bound_violation_rate"]
                ),
                "conditional_rate_exceeds_alpha_rate": float(
                    row["conditional_rate_exceeds_alpha_rate"]
                ),
                "lambda_mean": float(row["lambda_mean"]),
                "lambda_std": float(row["lambda_std"]),
                "zero_fallback_rate": float(row["zero_fallback_rate"]),
                "notes": (
                    f"Mean over {int(window_meta['config']['n_windows_per_k'])} deterministic "
                    f"disjoint k-group windows; conditional failure rate reported as median; "
                    "no conditional-rate control claimed."
                ),
            }
        )

    rows.append(
        {
            "experiment": "C_cross_model_llama",
            "status": str(cross_status["status"]),
            "scenario": "Optional Llama cross-model diagnostic",
            "scenario_key": "cross_model_llama",
            "policy": "not_run",
            "k": float("nan"),
            "feature_source": "not_generated",
            "label_source": "not_applicable",
            "n_eval_rows": float("nan"),
            "n_eval_groups": float("nan"),
            "n_windows": 0,
            "executed_calls": float("nan"),
            "execution_coverage": float("nan"),
            "executed_failures": float("nan"),
            "empirical_joint_risk": float("nan"),
            "conditional_failure_rate": float("nan"),
            "group_mean_bounded_loss": float("nan"),
            "evaluation_corrected_bound": float("nan"),
            "realized_group_risk_violation_rate": float("nan"),
            "row_joint_risk_violation_rate": float("nan"),
            "evaluation_bound_violation_rate": float("nan"),
            "conditional_rate_exceeds_alpha_rate": float("nan"),
            "lambda_mean": float("nan"),
            "lambda_std": float("nan"),
            "zero_fallback_rate": float("nan"),
            "notes": "; ".join(cross_status["blockers"]),
        }
    )
    return pd.DataFrame(rows)


def plot_schema_drift_comparison(path: Path) -> None:
    metrics = pd.read_csv(SCHEMA_DRIFT_METRICS_CSV, float_precision="round_trip").set_index(
        "scenario"
    )
    baseline = metrics.loc["frozen_gate_baseline"]
    drift = metrics.loc["frozen_gate_schema_drift"]
    all_exec = metrics.loc["all_execute_baseline_original_labels"]
    # Note: all-execute drift labels is used separately in text; figure focuses on gate comparison.
    labels = [
        "Execution\ncoverage",
        "Empirical\njoint risk",
        "Conditional\nfailure rate",
        "Group mean\nbounded loss",
        "Evaluation\ncorrected bound",
    ]
    base_vals = [
        baseline["execution_coverage"],
        baseline["empirical_joint_risk"],
        baseline["conditional_failure_rate"],
        baseline["group_mean_bounded_loss"],
        baseline["evaluation_corrected_bound"],
    ]
    drift_vals = [
        drift["execution_coverage"],
        drift["empirical_joint_risk"],
        drift["conditional_failure_rate"],
        drift["group_mean_bounded_loss"],
        drift["evaluation_corrected_bound"],
    ]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    b1 = ax.bar(
        x - width / 2,
        base_vals,
        width,
        label="Frozen gate baseline",
        color="#4c78a8",
        edgecolor="black",
        linewidth=0.5,
    )
    b2 = ax.bar(
        x + width / 2,
        drift_vals,
        width,
        label="Frozen gate under schema drift",
        color="#e45756",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axhline(
        PRIMARY_ALPHA,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"alpha = {PRIMARY_ALPHA}",
    )
    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.008,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Value")
    ax.set_ylim(0, max(max(base_vals), max(drift_vals)) * 1.18 + 0.02)
    ax.set_title(
        "Phase 5A schema-drift stress test: frozen RiskGate, paired synthetic feature-level diagnostic"
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, loc="upper right")
    # Annotate all-execute baseline reference for joint risk.
    ax.text(
        1.0,
        all_exec["empirical_joint_risk"] + 0.01,
        f"All-execute joint risk = {all_exec['empirical_joint_risk']:.3f}",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout()
    _save_figure(fig, path)


def plot_window_recalibration_comparison(path: Path) -> None:
    summary = pd.read_csv(WINDOW_SUMMARY_CSV, float_precision="round_trip")
    k_values = sorted(summary["k"].astype(int).unique())
    frozen = summary[summary["policy"].eq("frozen_policy")].sort_values("k")
    window = summary[summary["policy"].eq("window_policy")].sort_values("k")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    panels = [
        ("execution_coverage_mean", "Mean coverage", None),
        ("group_mean_bounded_loss_mean", "Mean group bounded loss", PRIMARY_ALPHA),
        (
            "evaluation_bound_violation_rate",
            "Evaluation corrected-bound violation rate",
            None,
        ),
    ]
    colors = {"frozen": "#4c78a8", "window": "#f58518"}
    for ax, (column, title, reference) in zip(axes, panels):
        ax.plot(
            k_values,
            frozen[column].astype(float).to_numpy(),
            marker="o",
            linewidth=2,
            color=colors["frozen"],
            label="Frozen CRC comparator",
        )
        ax.plot(
            k_values,
            window[column].astype(float).to_numpy(),
            marker="s",
            linewidth=2,
            color=colors["window"],
            label="Window-recalibrated CRC",
        )
        if reference is not None:
            ax.axhline(reference, color="black", linestyle="--", linewidth=1.2, label=f"alpha = {reference}")
        ax.set_xscale("log")
        ax.set_xticks(k_values)
        ax.set_xticklabels([str(k) for k in k_values])
        ax.set_xlabel("Groups per calibration/evaluation window (k)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=7.5)
    fig.suptitle(
        "Phase 5B window recalibration: deterministic group-disjoint windows (250 per k)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save_figure(fig, path)


def plot_coverage_risk_comparison(path: Path) -> None:
    drift = pd.read_csv(SCHEMA_DRIFT_METRICS_CSV, float_precision="round_trip").set_index(
        "scenario"
    )
    window = pd.read_csv(WINDOW_SUMMARY_CSV, float_precision="round_trip")
    frozen_w = window[window["policy"].eq("frozen_policy")].sort_values("k")
    window_w = window[window["policy"].eq("window_policy")].sort_values("k")

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    b = drift.loc["frozen_gate_baseline"]
    d = drift.loc["frozen_gate_schema_drift"]
    ae = drift.loc["all_execute_baseline_original_labels"]
    ax.scatter(
        b["execution_coverage"],
        b["empirical_joint_risk"],
        s=110,
        marker="o",
        color="#4c78a8",
        edgecolor="black",
        label="Frozen gate baseline (schema drift study)",
        zorder=4,
    )
    ax.scatter(
        d["execution_coverage"],
        d["empirical_joint_risk"],
        s=110,
        marker="X",
        color="#e45756",
        edgecolor="black",
        label="Frozen gate under schema drift (drift labels)",
        zorder=4,
    )
    ax.scatter(
        ae["execution_coverage"],
        ae["empirical_joint_risk"],
        s=110,
        marker="s",
        color="#54a24b",
        edgecolor="black",
        label="All-execute baseline (original labels)",
        zorder=4,
    )
    ax.plot(
        frozen_w["execution_coverage_mean"].astype(float),
        frozen_w["empirical_joint_risk_mean"].astype(float),
        marker="o",
        linestyle="--",
        color="#4c78a8",
        label="Frozen CRC comparator windows (mean)",
    )
    ax.plot(
        window_w["execution_coverage_mean"].astype(float),
        window_w["empirical_joint_risk_mean"].astype(float),
        marker="s",
        color="#f58518",
        label="Window-recalibrated CRC windows (mean)",
    )
    for row in frozen_w.itertuples():
        ax.annotate(
            f"k={int(row.k)}",
            (row.execution_coverage_mean, row.empirical_joint_risk_mean),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7.5,
            color="#333333",
        )
    ax.axhline(
        PRIMARY_ALPHA,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"alpha = {PRIMARY_ALPHA}",
    )
    ax.set_xlabel("Execution coverage")
    ax.set_ylabel("Empirical joint risk (executed failures / rows)")
    ax.set_title(
        "Phase 5 coverage-risk comparison: scope-separated exploratory operating points"
    )
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    _save_figure(fig, path)


def _reliability_points(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[List[float], List[float]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs: List[float] = []
    ys: List[float] = []
    for idx in range(n_bins):
        if idx == 0:
            mask = (probs >= edges[idx]) & (probs <= edges[idx + 1])
        else:
            mask = (probs > edges[idx]) & (probs <= edges[idx + 1])
        if mask.any():
            xs.append(float(probs[mask].mean()))
            ys.append(float(y_true[mask].mean()))
    return xs, ys


def plot_calibration_drift_comparison(path: Path) -> None:
    preds = pd.read_csv(
        SCHEMA_DRIFT_PREDICTIONS_CSV, float_precision="round_trip", low_memory=False
    )
    metrics = pd.read_csv(SCHEMA_DRIFT_METRICS_CSV, float_precision="round_trip").set_index(
        "scenario"
    )
    base_metrics = metrics.loc["frozen_gate_baseline"]
    drift_metrics = metrics.loc["frozen_gate_schema_drift"]
    y_orig = preds["y_loss_original"].astype(int).to_numpy()
    y_drift = preds["y_loss_drift_mapped"].astype(int).to_numpy()
    p_base = preds["baseline_calibrated_probability"].astype(float).to_numpy()
    p_drift = preds["drift_calibrated_probability"].astype(float).to_numpy()

    bx, by = _reliability_points(y_orig, p_base)
    dx, dy = _reliability_points(y_drift, p_drift)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(bx, by, marker="o", linewidth=2, color="#4c78a8", label="Baseline: frozen probs vs original labels")
    ax.plot(dx, dy, marker="s", linewidth=2, color="#e45756", label="Schema drift: drifted probs vs drift labels")
    ax.axvline(
        PRIMARY_LAMBDA,
        color="black",
        linestyle=":",
        linewidth=1.3,
        label=f"Frozen lambda = {PRIMARY_LAMBDA:.3f}",
    )
    ax.text(
        0.02,
        0.96,
        (
            f"Baseline Brier={base_metrics['brier_score']:.3f}, ECE={base_metrics['ece_10bin']:.3f}\n"
            f"Drift Brier={drift_metrics['brier_score']:.3f}, ECE={drift_metrics['ece_10bin']:.3f}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean calibrated failure probability in bin")
    ax.set_ylabel("Observed failure frequency in bin")
    ax.set_title("Phase 5A calibration drift diagnostic (10 equal-width bins)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    _save_figure(fig, path)


def run_phase5_comparison() -> Dict[str, Any]:
    ensure_phase5_directories()
    before = snapshot_frozen_artifacts()
    verification = verify_all_frozen_artifacts()
    frame = build_comparison_frame()
    write_csv_file(PHASE5_COMPARISON_CSV, frame, float_format="%.10g")
    plot_schema_drift_comparison(SCHEMA_DRIFT_FIGURE)
    plot_window_recalibration_comparison(WINDOW_FIGURE)
    plot_coverage_risk_comparison(COVERAGE_RISK_FIGURE)
    plot_calibration_drift_comparison(CALIBRATION_DRIFT_FIGURE)
    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError("Frozen artifacts changed during Phase 5 comparison build")
    verify_all_frozen_artifacts()

    drift_summary = read_json_file(SCHEMA_DRIFT_SUMMARY_JSON)
    window_summary = read_json_file(WINDOW_SUMMARY_JSON)
    cross_summary = read_json_file(CROSS_MODEL_FEASIBILITY_JSON)
    summary: Dict[str, Any] = {
        "schema_version": "phase5_comparison_summary_v1",
        "run": "phase5_comparison_build_v1",
        "status": "passed",
        "comparison_rows": int(len(frame)),
        "experiments": {
            "A_schema_drift": drift_summary["metrics"]["frozen_gate_schema_drift"],
            "A_schema_drift_baseline": drift_summary["metrics"]["frozen_gate_baseline"],
            "A_all_execute_drift_labels": drift_summary["metrics"][
                "all_execute_baseline_drift_labels"
            ],
            "B_window_recalibration": window_summary["summary_rows"],
            "C_cross_model": {
                "status": cross_summary["status"],
                "experiment_executed": cross_summary["experiment_executed"],
                "blockers": cross_summary["blockers"],
            },
        },
        "preservation": preservation,
        "frozen_verification": verification,
        "outputs": {
            relpath(path): {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in (
                PHASE5_COMPARISON_CSV,
                SCHEMA_DRIFT_FIGURE,
                WINDOW_FIGURE,
                COVERAGE_RISK_FIGURE,
                CALIBRATION_DRIFT_FIGURE,
            )
        },
        "non_claims": [
            "Phase 5 experiments are exploratory diagnostics, not retraining or threshold tuning.",
            "No Phase 5 result proves conditional failure-rate control or a deployment distribution-free guarantee.",
            "Experiment C was not executed because Llama resources were unavailable.",
        ],
    }
    write_json(PHASE5_COMPARISON_SUMMARY_JSON, summary)
    return summary


def main() -> None:
    summary = run_phase5_comparison()
    print(
        f"Phase 5 comparison build passed: rows={summary['comparison_rows']}, "
        f"figures={len([p for p in summary['outputs'] if str(p).endswith('.png')])}, "
        f"frozen unchanged={summary['preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
