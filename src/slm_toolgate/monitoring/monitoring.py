"""Append-only local monitoring store and summary statistics.

Raw prompts, tool schemas, model responses, and reviewer notes are never
recorded by default. Events store only model/policy metadata, features (when
explicitly opted in), decision, probability, timing, and extraction status.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def default_monitoring_path() -> Path:
    return ROOT / "artifacts" / "monitoring" / "prediction_events.jsonl"


@dataclass(frozen=True)
class PredictionEvent:
    request_id: str
    timestamp_unix: float
    release_id: str
    model_name: str
    decision: str
    raw_probability: float
    calibrated_probability: float
    lambda_value: float
    alpha: float
    policy_id: str
    latency_ms: float
    missing_imputed_features: List[str] = field(default_factory=list)
    extraction_status: Dict[str, str] = field(default_factory=dict)
    extraction_warnings: List[str] = field(default_factory=list)
    features: Optional[Dict[str, Optional[float]]] = None
    request_features_hash: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Alert:
    severity: str
    code: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MonitoringStore:
    """Thread-safe JSONL monitoring event store."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else default_monitoring_path()
        self._lock = threading.Lock()

    def record(self, event: PredictionEvent) -> Path:
        payload = event.as_dict()
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return self.path

    def load(self, *, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if limit is not None:
            return rows[-int(limit) :]
        return rows


def summarize_events(
    events: Iterable[Mapping[str, Any]],
    *,
    max_abstain_rate: float = 0.95,
    max_missing_imputation_rate: float = 0.25,
    max_mean_latency_ms: float = 250.0,
) -> Dict[str, Any]:
    rows = list(events)
    n = len(rows)
    if n == 0:
        return {
            "status": "COMPLETE",
            "n_events": 0,
            "alerts": [],
        }
    decisions = [str(row.get("decision", "")) for row in rows]
    execute_count = sum(1 for decision in decisions if decision == "EXECUTE")
    abstain_count = sum(1 for decision in decisions if decision == "ABSTAIN")
    calibrated = np.asarray(
        [float(row.get("calibrated_probability", np.nan)) for row in rows], dtype=float
    )
    raw = np.asarray(
        [float(row.get("raw_probability", np.nan)) for row in rows], dtype=float
    )
    latency = np.asarray(
        [float(row.get("latency_ms", np.nan)) for row in rows], dtype=float
    )
    missing_counts: Dict[str, int] = {}
    rows_with_imputation = 0
    for row in rows:
        missing = list(row.get("missing_imputed_features") or [])
        if missing:
            rows_with_imputation += 1
        for feature in missing:
            missing_counts[feature] = missing_counts.get(feature, 0) + 1
    alerts: List[Alert] = []
    abstain_rate = abstain_count / n
    if abstain_rate > max_abstain_rate:
        alerts.append(
            Alert(
                "medium",
                "high_abstain_rate",
                "Abstention rate exceeds configured monitoring threshold",
                value=abstain_rate,
                threshold=max_abstain_rate,
            )
        )
    imputation_rate = rows_with_imputation / n
    if imputation_rate > max_missing_imputation_rate:
        alerts.append(
            Alert(
                "high",
                "missing_feature_imputation_rate",
                "Rate of events with approved-missing imputed features is elevated",
                value=imputation_rate,
                threshold=max_missing_imputation_rate,
            )
        )
    valid_latency = latency[np.isfinite(latency)]
    if len(valid_latency) and float(valid_latency.mean()) > max_mean_latency_ms:
        alerts.append(
            Alert(
                "low",
                "high_mean_latency_ms",
                "Mean inference latency exceeds configured threshold",
                value=float(valid_latency.mean()),
                threshold=max_mean_latency_ms,
            )
        )
    valid_cal = calibrated[np.isfinite(calibrated)]
    valid_raw = raw[np.isfinite(raw)]

    def _stats(values: np.ndarray) -> Dict[str, Optional[float]]:
        if not len(values):
            return {"mean": None, "std": None, "min": None, "max": None, "p95": None}
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
            "p95": float(np.quantile(values, 0.95)),
        }

    return {
        "status": "COMPLETE",
        "n_events": n,
        "decision_counts": {"EXECUTE": execute_count, "ABSTAIN": abstain_count},
        "execute_rate": execute_count / n,
        "abstain_rate": abstain_rate,
        "raw_probability": _stats(valid_raw),
        "calibrated_probability": _stats(valid_cal),
        "latency_ms": _stats(valid_latency),
        "rows_with_imputation": rows_with_imputation,
        "imputation_rate": imputation_rate,
        "missing_feature_counts": missing_counts,
        "alerts": [alert.as_dict() for alert in alerts],
        "privacy": "No raw prompts, schemas, model responses, or reviewer notes are stored.",
    }
