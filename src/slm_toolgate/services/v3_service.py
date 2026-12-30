"""Read-only summaries of V3 research and operational deliverables for ToolGuard."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from ..adjudication import AdjudicationService, agreement_summary, validate_label_rows
from ..features.extractor import FEATURE_EXTRACTION_STATUS
from ..monitoring import MonitoringStore, default_monitoring_path, summarize_events
from ..registry import verify_registry
from ..security import get_runtime_profile

ROOT = Path(__file__).resolve().parents[3]


def _read_json(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def research_status_snapshot() -> Dict[str, Any]:
    repeated = _read_json(
        ROOT
        / "results"
        / "v3"
        / "stage3_repeated_splits"
        / "repeated_split_summary.json"
    )
    stage4 = _read_json(ROOT / "results" / "v3" / "stage4_qwen_schema_drift" / "status.json")
    stage5 = _read_json(ROOT / "results" / "v3" / "stage5_llama_cross_model" / "status.json")

    repeated_overall = (repeated or {}).get("overall", {})
    return {
        "stage3_repeated_splits": {
            "status": repeated_overall.get("status", "BLOCKED")
            if repeated
            else "BLOCKED",
            "n_splits": repeated_overall.get("n_splits", 0),
            "mean_lambda": (repeated_overall.get("lambda_selected") or {}).get("mean"),
            "mean_coverage": (
                repeated_overall.get("evaluation_execution_coverage") or {}
            ).get("mean"),
            "mean_joint_risk": (
                repeated_overall.get("evaluation_empirical_joint_risk") or {}
            ).get("mean"),
            "group_bound_exceedance_rate": repeated_overall.get(
                "evaluation_group_bounded_loss_above_alpha_rate"
            ),
        },
        "stage4_qwen_schema_drift": {
            "status": (stage4 or {}).get("status", "BLOCKED"),
            "decision": (stage4 or {}).get(
                "decision", "No Stage 4 status artifact found"
            ),
            "n_predictions_generated": (stage4 or {}).get(
                "n_predictions_generated", 0
            ),
            "blockers": ((stage4 or {}).get("environment") or {}).get("blockers", []),
        },
        "stage5_llama_cross_model": {
            "status": (stage5 or {}).get("status", "BLOCKED"),
            "decision": (stage5 or {}).get(
                "decision", "No Stage 5 status artifact found"
            ),
            "n_predictions_generated": (stage5 or {}).get(
                "n_predictions_generated", 0
            ),
        },
        "feature_extraction_status": dict(FEATURE_EXTRACTION_STATUS),
        "adjudication": adjudication_overview(),
    }


def adjudication_overview() -> Dict[str, Any]:
    service = AdjudicationService(ROOT)
    all_rows: List[Dict[str, Any]] = []
    files = service.all_label_files()
    for path in files:
        try:
            import csv

            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                all_rows.extend(list(csv.DictReader(handle)))
        except Exception:
            continue
    labels = validate_label_rows(all_rows)
    return {
        "status": "INFRASTRUCTURE_READY_NO_LABELS" if not labels else "LABELS_PRESENT",
        "n_label_files": len(files),
        "n_label_rows": len(labels),
        "agreement": agreement_summary(all_rows) if labels else None,
    }


def operational_status_snapshot() -> Dict[str, Any]:
    profile = get_runtime_profile("local_demo")
    registry = verify_registry()
    monitoring_path = default_monitoring_path()
    store = MonitoringStore(monitoring_path)
    events = store.load()
    return {
        "runtime_profile": profile.as_dict(),
        "model_registry": registry,
        "monitoring": {
            "path": str(monitoring_path.relative_to(ROOT)).replace("\\", "/"),
            "exists": monitoring_path.exists(),
            "summary": summarize_events(events),
        },
        "production_inference_service": "IMPLEMENTED_LOCAL_ONLY",
        "controlled_execution": "IMPLEMENTED_DISABLED_BY_DEFAULT",
    }


def monitoring_summary() -> Dict[str, Any]:
    return summarize_events(MonitoringStore().load())


def adjudication_template_rows() -> List[Dict[str, str]]:
    """Load the blank reviewer template for local UI review (never labels)."""
    path = AdjudicationService(ROOT).template_path("pilot_review_template.csv")
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {str(key): "" if value is None else str(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def save_adjudication_review(
    reviewer_id: str, rows: List[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Persist only rows explicitly labeled by a named local reviewer.

    Validation uses the same schema as CSV-based review. Blank rows are
    ignored, no labels are synthesized, and files are isolated under
    ``adjudication/labels/``. Existing frozen research is never touched.
    """
    reviewer = str(reviewer_id or "").strip()
    if not reviewer:
        raise ValueError("reviewer_id is required before saving labels")
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        if not str(row.get("overall_label", "") or "").strip():
            continue
        candidates.append({**dict(row), "reviewer_id": reviewer})
    labels = validate_label_rows(candidates)
    if not labels:
        raise ValueError(
            "No rows have an overall_label; nothing was saved (no labels fabricated)."
        )
    service = AdjudicationService(ROOT)
    path = service.save_reviewer_labels(reviewer, labels)
    return {
        "saved_rows": len(labels),
        "reviewer_id": reviewer,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "agreement": agreement_summary([label.as_dict() for label in labels]),
    }
