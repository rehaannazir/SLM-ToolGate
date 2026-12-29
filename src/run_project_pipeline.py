"""Master reproducibility runner for Weeks 7-8 and the project report draft.

Run from the repository root:

    python src/run_project_pipeline.py

The runner:
1. verifies frozen Phase 2/3/4 inputs and model/calibrator/threshold artifacts;
2. snapshots all frozen Phase 2/3/4 artifacts;
3. runs the offline RiskGate replay of all 608 locked-test records;
4. builds the consolidated comparison tables and required figures;
5. generates ``reports/PROJECT_REPORT_DRAFT.md`` from the frozen artifacts and
   generated comparison/replay outputs;
6. verifies frozen hashes/snapshots are unchanged and writes a run summary.

It does not retrain models, refit calibrators, regenerate datasets, change CRC
thresholds, modify experimental decisions/artifacts, or start Phase 5 drift
experiments.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from build_comparative_analysis import (  # noqa: E402
    CALIBRATION_COMPARISON_CSV,
    CATEGORY_COMPARISON_CSV,
    CATEGORY_EXECUTION_COVERAGE_PNG,
    CATEGORY_FAILURE_RATES_PNG,
    CALIBRATION_COMPARISON_PNG,
    COMPARISON_SUMMARY_JSON,
    CRC_COMPARISON_CSV,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_PNG,
    RISK_COVERAGE_PNG,
    run_comparative_analysis,
)
from build_project_report import REPORT_PATH, write_project_report  # noqa: E402
from gate.gate_config import (  # noqa: E402
    GATE_DIR,
    compare_snapshots,
    snapshot_frozen_artifacts,
    verify_all_frozen_artifacts,
    write_json,
)
from phase2_common import sha256_file  # noqa: E402
from run_offline_replay import (  # noqa: E402
    REPLAY_RESULTS_CSV,
    REPLAY_SUMMARY_JSON,
    REPLAY_SUMMARY_MD,
    run_offline_replay,
)

PIPELINE_SUMMARY_JSON = GATE_DIR / "project_pipeline_summary.json"

REQUIRED_OUTPUTS: List[Path] = [
    REPLAY_RESULTS_CSV,
    REPLAY_SUMMARY_JSON,
    REPLAY_SUMMARY_MD,
    MODEL_COMPARISON_CSV,
    CALIBRATION_COMPARISON_CSV,
    CRC_COMPARISON_CSV,
    CATEGORY_COMPARISON_CSV,
    COMPARISON_SUMMARY_JSON,
    MODEL_COMPARISON_PNG,
    CALIBRATION_COMPARISON_PNG,
    RISK_COVERAGE_PNG,
    CATEGORY_FAILURE_RATES_PNG,
    CATEGORY_EXECUTION_COVERAGE_PNG,
    REPORT_PATH,
]


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _output_manifest() -> Dict[str, Dict[str, Any]]:
    missing = [path for path in REQUIRED_OUTPUTS if not path.exists()]
    empty = [path for path in REQUIRED_OUTPUTS if path.exists() and path.stat().st_size == 0]
    if missing or empty:
        raise RuntimeError(
            f"Required pipeline outputs missing/empty: missing={missing}; empty={empty}"
        )
    return {
        _rel(path): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in REQUIRED_OUTPUTS
    }


def run_project_pipeline() -> Dict[str, Any]:
    """Execute the full read-only-frozen pipeline and write the run summary."""
    before = snapshot_frozen_artifacts()
    frozen_before = verify_all_frozen_artifacts()

    replay_summary = run_offline_replay()
    comparison_summary = run_comparative_analysis()
    report_info = write_project_report()

    if not replay_summary["matches_phase4_decisions_exactly"]:
        raise RuntimeError("Offline replay did not match Phase 4 decisions exactly")
    if replay_summary["decision_mismatch_count"] != 0:
        raise RuntimeError("Offline replay reported decision mismatches")
    if not replay_summary["preservation"]["unchanged"]:
        raise RuntimeError("Frozen artifacts changed during offline replay")
    if not comparison_summary["preservation"]["unchanged"]:
        raise RuntimeError("Frozen artifacts changed during comparative analysis")

    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError(
            f"Frozen Phase 2/3/4 artifacts changed during pipeline run: {preservation}"
        )
    frozen_after = verify_all_frozen_artifacts()
    outputs = _output_manifest()

    summary: Dict[str, Any] = {
        "schema_version": "project_pipeline_summary_v1",
        "run": "run_project_pipeline_v1",
        "status": "passed",
        "command": "python src/run_project_pipeline.py",
        "scope": (
            "Offline RiskGate, locked-test replay verification, consolidated "
            "comparative tables/figures, and project report draft. Frozen "
            "Phase 2/3/4 artifacts are read-only; no retraining, refitting, "
            "threshold tuning, dataset regeneration, or Phase 5 drift work."
        ),
        "frozen_verification_before": frozen_before,
        "frozen_verification_after": frozen_after,
        "preservation": {
            **preservation,
            "snapshot_before_count": len(before),
            "snapshot_after_count": len(after),
        },
        "offline_replay": {
            "records_replayed": replay_summary["records_replayed"],
            "matches_phase4_decisions_exactly": replay_summary[
                "matches_phase4_decisions_exactly"
            ],
            "decision_mismatch_count": replay_summary["decision_mismatch_count"],
            "decision_counts": replay_summary["decision_counts"],
            "max_abs_diff_raw_probability": replay_summary[
                "probability_verification"
            ]["max_abs_diff_raw_probability"],
            "max_abs_diff_calibrated_probability": replay_summary[
                "probability_verification"
            ]["max_abs_diff_calibrated_probability"],
            "summary_json": _rel(REPLAY_SUMMARY_JSON),
        },
        "comparative_analysis": {
            "row_counts": comparison_summary["row_counts"],
            "primary_policy": comparison_summary["primary_policy"],
            "summary_json": _rel(COMPARISON_SUMMARY_JSON),
        },
        "report": report_info,
        "outputs": outputs,
        "prohibitions": {
            "no_model_retraining": True,
            "no_calibrator_refitting": True,
            "no_dataset_regeneration": True,
            "no_threshold_change_or_tuning": True,
            "no_phase2_phase3_phase4_modification": True,
            "no_phase5_drift_experiments": True,
        },
    }
    write_json(PIPELINE_SUMMARY_JSON, summary)
    summary["summary_json"] = _rel(PIPELINE_SUMMARY_JSON)
    return summary


def main() -> None:
    summary = run_project_pipeline()
    print(
        "Project pipeline passed: "
        f"replay={summary['offline_replay']['records_replayed']} records, "
        f"mismatches={summary['offline_replay']['decision_mismatch_count']}, "
        f"comparison rows={summary['comparative_analysis']['row_counts']}, "
        f"report={summary['report']['path']}, "
        f"frozen unchanged={summary['preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
