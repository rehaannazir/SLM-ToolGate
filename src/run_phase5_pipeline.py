"""Master Phase 5 pipeline runner.

Verifies frozen Phase 1-4 artifacts before/after and runs Experiments A/B/C,
Phase 5 comparison/figure generation, and final report generation.  It never
retrains models, refits calibrators, changes thresholds, or regenerates frozen
datasets/splits.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import compare_snapshots, snapshot_frozen_artifacts, verify_all_frozen_artifacts  # noqa: E402
from build_final_project_report import write_final_project_report  # noqa: E402
from build_phase5_comparison import run_phase5_comparison  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase5_common import (  # noqa: E402
    PHASE5_RESULTS_DIR,
    ensure_phase5_directories,
    relpath,
    write_json,
)
from run_cross_model_experiment import run_cross_model_feasibility  # noqa: E402
from run_schema_drift_experiment import run_schema_drift_experiment  # noqa: E402
from run_window_recalibration import run_window_recalibration  # noqa: E402

PIPELINE_SUMMARY_JSON = PHASE5_RESULTS_DIR / "phase5_pipeline_summary.json"


def run_phase5_pipeline() -> Dict[str, Any]:
    ensure_phase5_directories()
    frozen_before = snapshot_frozen_artifacts()
    verification_before = verify_all_frozen_artifacts()

    drift_summary = run_schema_drift_experiment()
    window_summary = run_window_recalibration()
    cross_summary = run_cross_model_feasibility()
    comparison_summary = run_phase5_comparison()
    final_report_info = write_final_project_report()

    frozen_after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(frozen_before, frozen_after)
    if not preservation["unchanged"]:
        raise RuntimeError(f"Frozen artifacts changed during Phase 5 pipeline: {preservation}")
    verify_all_frozen_artifacts()
    if final_report_info["section_count"] != 18:
        raise RuntimeError(
            f"Final report must have 18 numbered sections, got {final_report_info['section_count']}"
        )

    summary: Dict[str, Any] = {
        "schema_version": "phase5_pipeline_summary_v1",
        "run": "phase5_master_pipeline_v1",
        "status": "passed",
        "scope": (
            "Phase 5 Weeks 9-10 exploratory diagnostics with frozen artifact preservation; "
            "no retraining, calibrator refit, threshold change, or frozen dataset/split regeneration."
        ),
        "experiments": {
            "A_schema_drift": {
                "status": drift_summary["status"],
                "scope": drift_summary["scope"],
                "selected_identifiers": drift_summary["parameter_rename_mapping"][
                    "n_selected_parameter_identifiers"
                ],
                "eligible_identifiers": drift_summary["parameter_rename_mapping"][
                    "n_eligible_parameter_identifiers"
                ],
                "actual_qwen_reinference_feasible": drift_summary[
                    "actual_qwen_reinference"
                ]["actual_reinference_feasible"],
                "baseline_decision_mismatches": drift_summary[
                    "gate_baseline_verification"
                ]["baseline_decision_mismatches"],
                "summary_json": relpath(
                    ROOT / "results" / "phase5" / "schema_drift" / "schema_drift_summary.json"
                ),
            },
            "B_window_recalibration": {
                "status": window_summary["status"],
                "scope": window_summary["scope"],
                "total_windows": window_summary["config"]["total_windows"],
                "k_values": window_summary["config"]["k_values"],
                "windows_per_k": window_summary["config"]["n_windows_per_k"],
                "summary_json": relpath(
                    ROOT
                    / "results"
                    / "phase5"
                    / "window_recalibration"
                    / "window_recalibration_summary.json"
                ),
            },
            "C_cross_model": {
                "status": cross_summary["status"],
                "experiment_executed": cross_summary["experiment_executed"],
                "blockers": cross_summary["blockers"],
                "summary_json": relpath(
                    ROOT
                    / "results"
                    / "phase5"
                    / "cross_model"
                    / "cross_model_feasibility.json"
                ),
            },
        },
        "comparison": {
            "status": comparison_summary["status"],
            "comparison_rows": comparison_summary["comparison_rows"],
            "outputs": comparison_summary["outputs"],
        },
        "final_report": final_report_info,
        "frozen_preservation": {
            **preservation,
            "snapshot_before_count": len(frozen_before),
            "snapshot_after_count": len(frozen_after),
        },
        "frozen_verification_before": verification_before,
        "phase5_non_claims": {
            "no_conditional_rate_control_claim": True,
            "no_deployment_guarantee_from_one_split_or_windows": True,
            "no_fabricated_qwen_or_llama_features": True,
            "phase3_repeated_split_requirement_recorded_as_deferred": True,
        },
    }
    write_json(PIPELINE_SUMMARY_JSON, summary)
    summary["pipeline_summary_sha256"] = sha256_file(PIPELINE_SUMMARY_JSON)
    # Write hash-augmented summary without self-referential hash inside file.
    write_json(PIPELINE_SUMMARY_JSON, {k: v for k, v in summary.items() if k != "pipeline_summary_sha256"})
    return summary


def main() -> None:
    summary = run_phase5_pipeline()
    print(
        "Phase 5 pipeline passed: "
        f"A_reinference={summary['experiments']['A_schema_drift']['actual_qwen_reinference_feasible']}, "
        f"B_windows={summary['experiments']['B_window_recalibration']['total_windows']}, "
        f"C_status={summary['experiments']['C_cross_model']['status']}, "
        f"comparison_rows={summary['comparison']['comparison_rows']}, "
        f"final_sections={summary['final_report']['section_count']}, "
        f"frozen_unchanged={summary['frozen_preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
