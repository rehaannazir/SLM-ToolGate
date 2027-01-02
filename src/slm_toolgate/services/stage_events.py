"""Minimal stage-event plumbing for live inference pipelines.

The production inference service accepts an optional callback and emits plain
dictionaries describing the stage it is about to run or has just finished.
This module keeps the event schema, terminal-status vocabulary, monotonic
timing, and ordered stage tracker in one place so both the service and the
Streamlit Live Playground can share it without duplicating inference logic.

No policy or ML logic lives here: statuses only reflect operations that
actually happened (or were explicitly skipped because an upstream stage
failed/blocked).
"""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

STAGE_PENDING = "PENDING"
STAGE_RUNNING = "RUNNING"
STAGE_COMPLETED = "COMPLETED"
STAGE_PASSED = "PASSED"
STAGE_REJECTED = "REJECTED"
STAGE_ABSTAINED = "ABSTAINED"
STAGE_SKIPPED = "SKIPPED"
STAGE_FAILED = "FAILED"
STAGE_BLOCKED = "BLOCKED"

ALLOWED_STAGE_STATUSES = (
    STAGE_PENDING,
    STAGE_RUNNING,
    STAGE_COMPLETED,
    STAGE_PASSED,
    STAGE_REJECTED,
    STAGE_ABSTAINED,
    STAGE_SKIPPED,
    STAGE_FAILED,
    STAGE_BLOCKED,
)
TERMINAL_STAGE_STATUSES = frozenset(
    {
        STAGE_COMPLETED,
        STAGE_PASSED,
        STAGE_REJECTED,
        STAGE_ABSTAINED,
        STAGE_SKIPPED,
        STAGE_FAILED,
        STAGE_BLOCKED,
    }
)

# Stages emitted by ProductionInferenceService itself. The Playground tracker
# knows the surrounding input/generation/parsing/execution/monitoring stages.
STAGE_INPUT_VALIDATION = "input_validation"
STAGE_QWEN_GENERATION = "qwen_generation"
STAGE_RESPONSE_PARSING = "response_parsing"
STAGE_FEATURE_EXTRACTION = "feature_extraction"
STAGE_LIGHTGBM_PREDICTION = "lightgbm_prediction"
STAGE_PLATT_CALIBRATION = "platt_calibration"
STAGE_CRC_DECISION = "crc_decision"
STAGE_TOOLGUARD_POLICY = "toolguard_policy"
STAGE_WORKER_EXECUTION = "worker_execution"
STAGE_MONITORING_AUDIT = "monitoring_audit"

STAGE_ORDER: Tuple[Tuple[str, str], ...] = (
    (STAGE_INPUT_VALIDATION, "Input & request validation"),
    (STAGE_QWEN_GENERATION, "Pinned Qwen generation"),
    (STAGE_RESPONSE_PARSING, "Response parsing & schema validation"),
    (STAGE_FEATURE_EXTRACTION, "18-feature extraction"),
    (STAGE_LIGHTGBM_PREDICTION, "Frozen LightGBM C prediction"),
    (STAGE_PLATT_CALIBRATION, "Frozen Platt calibration"),
    (STAGE_CRC_DECISION, "Frozen CRC RiskGate decision"),
    (STAGE_TOOLGUARD_POLICY, "ToolGuard policy & allowlist checks"),
    (STAGE_WORKER_EXECUTION, "Isolated worker execution"),
    (STAGE_MONITORING_AUDIT, "Monitoring & audit JSONL"),
)
STAGE_LABELS: Dict[str, str] = dict(STAGE_ORDER)

StageCallback = Callable[[Dict[str, Any]], None]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def emit_stage_event(
    callback: Optional[StageCallback],
    stage: str,
    status: str,
    *,
    detail: Optional[Mapping[str, Any]] = None,
    duration_ms: Optional[float] = None,
    started_monotonic: Optional[float] = None,
    started_at_utc: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build and deliver one stage event if a callback was supplied."""
    if callback is None:
        return None
    now_monotonic = time.perf_counter()
    if duration_ms is None and started_monotonic is not None:
        duration_ms = round((now_monotonic - started_monotonic) * 1000.0, 4)
    event: Dict[str, Any] = {
        "stage": stage,
        "label": STAGE_LABELS.get(stage, stage),
        "status": status,
        "timestamp_utc": utc_now_iso(),
        "monotonic_seconds": now_monotonic,
        "duration_ms": duration_ms,
        "detail": dict(detail or {}),
    }
    if started_at_utc is not None:
        event["started_at_utc"] = started_at_utc
    callback(event)
    return event


@dataclass
class StageTracker:
    """Ordered, monotonic stage timeline shared by runner and service events."""

    callback: Optional[StageCallback] = None
    stage_order: Sequence[Tuple[str, str]] = STAGE_ORDER
    origin_monotonic: float = field(default_factory=time.perf_counter)
    _records: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _events: List[Dict[str, Any]] = field(default_factory=list)
    _sequence: int = 0

    def __post_init__(self) -> None:
        self._records = {}
        for stage, label in self.stage_order:
            self._records[stage] = {
                "stage": stage,
                "label": label,
                "status": STAGE_PENDING,
                "started_at_utc": None,
                "ended_at_utc": None,
                "started_monotonic_seconds": None,
                "ended_monotonic_seconds": None,
                "duration_ms": None,
                "detail": {},
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _relative(self, monotonic: float) -> float:
        return round(float(monotonic) - float(self.origin_monotonic), 6)

    def _record_for(self, event: Mapping[str, Any]) -> Dict[str, Any]:
        stage = str(event.get("stage"))
        if stage not in self._records:
            self._records[stage] = {
                "stage": stage,
                "label": str(event.get("label") or stage),
                "status": STAGE_PENDING,
                "started_at_utc": None,
                "ended_at_utc": None,
                "started_monotonic_seconds": None,
                "ended_monotonic_seconds": None,
                "duration_ms": None,
                "detail": {},
            }
        return self._records[stage]

    def _normalise_event(self, event: Mapping[str, Any]) -> Dict[str, Any]:
        self._sequence += 1
        monotonic = event.get("monotonic_seconds")
        if not isinstance(monotonic, (int, float)):
            monotonic = time.perf_counter()
        timestamp = event.get("timestamp_utc") or utc_now_iso()
        status = str(event.get("status") or STAGE_PENDING)
        if status not in ALLOWED_STAGE_STATUSES:
            status = STAGE_PENDING
        detail = event.get("detail")
        payload: Dict[str, Any] = {
            "sequence": self._sequence,
            "stage": str(event.get("stage")),
            "label": str(event.get("label") or STAGE_LABELS.get(str(event.get("stage")), event.get("stage"))),
            "status": status,
            "timestamp_utc": str(timestamp),
            "monotonic_seconds": self._relative(float(monotonic)),
            "duration_ms": event.get("duration_ms"),
            "detail": dict(detail) if isinstance(detail, Mapping) else {},
        }
        if event.get("started_at_utc"):
            payload["started_at_utc"] = str(event["started_at_utc"])
        return payload

    def _apply(self, payload: Mapping[str, Any], *, notify: bool) -> Dict[str, Any]:
        record = self._record_for(payload)
        stage = record["stage"]
        status = str(payload["status"])
        monotonic = float(self.origin_monotonic) + float(payload["monotonic_seconds"])
        if status == STAGE_RUNNING:
            record["status"] = STAGE_RUNNING
            if record["started_at_utc"] is None:
                record["started_at_utc"] = payload["timestamp_utc"]
                record["started_monotonic_seconds"] = payload["monotonic_seconds"]
            record["detail"] = dict(payload["detail"])
        elif status in TERMINAL_STAGE_STATUSES:
            if record["started_at_utc"] is None:
                record["started_at_utc"] = payload["timestamp_utc"]
                record["started_monotonic_seconds"] = payload["monotonic_seconds"]
            record["status"] = status
            record["ended_at_utc"] = payload["timestamp_utc"]
            record["ended_monotonic_seconds"] = payload["monotonic_seconds"]
            duration = payload.get("duration_ms")
            if duration is None:
                duration = round(
                    (
                        float(payload["monotonic_seconds"])
                        - float(record["started_monotonic_seconds"])
                    )
                    * 1000.0,
                    4,
                )
            record["duration_ms"] = round(float(duration), 4)
            merged = dict(record.get("detail") or {})
            merged.update(dict(payload["detail"]))
            record["detail"] = merged
        else:
            record["detail"] = dict(payload["detail"])
        self._events.append(payload)
        if notify and self.callback is not None:
            try:
                self.callback(payload)
            except Exception:
                # Presentation callbacks must never break inference or timing.
                pass
        return payload

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self, stage: str, detail: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        event = {
            "stage": stage,
            "status": STAGE_RUNNING,
            "timestamp_utc": utc_now_iso(),
            "monotonic_seconds": time.perf_counter(),
            "duration_ms": None,
            "detail": dict(detail or {}),
        }
        return self._apply(self._normalise_event(event), notify=True)

    def finish(
        self,
        stage: str,
        status: str,
        detail: Optional[Mapping[str, Any]] = None,
        *,
        duration_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        if status not in TERMINAL_STAGE_STATUSES:
            raise ValueError(f"terminal stage status required, got {status!r}")
        event = {
            "stage": stage,
            "status": status,
            "timestamp_utc": utc_now_iso(),
            "monotonic_seconds": time.perf_counter(),
            "duration_ms": duration_ms,
            "detail": dict(detail or {}),
        }
        return self._apply(self._normalise_event(event), notify=True)

    def accept_external(self, event: Mapping[str, Any]) -> Dict[str, Any]:
        """Accept a service-emitted event and fold it into the ordered timeline."""
        payload = self._normalise_event(event)
        return self._apply(payload, notify=True)

    def stage_status(self, stage: str) -> str:
        record = self._records.get(stage)
        return str(record["status"]) if record else STAGE_PENDING

    def stage_record(self, stage: str) -> Optional[Dict[str, Any]]:
        record = self._records.get(stage)
        if record is None:
            return None
        return self.as_dict_record(record)

    def as_dict_record(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "stage": record.get("stage"),
            "label": record.get("label"),
            "status": record.get("status"),
            "started_at_utc": record.get("started_at_utc"),
            "ended_at_utc": record.get("ended_at_utc"),
            "started_monotonic_seconds": record.get("started_monotonic_seconds"),
            "ended_monotonic_seconds": record.get("ended_monotonic_seconds"),
            "duration_ms": record.get("duration_ms"),
            "detail": dict(record.get("detail") or {}),
        }

    def records(self) -> List[Dict[str, Any]]:
        return [
            self.as_dict_record(self._records[stage])
            for stage, _label in self.stage_order
        ] + [
            self.as_dict_record(record)
            for stage, record in self._records.items()
            if stage not in {name for name, _ in self.stage_order}
        ]

    def events(self) -> List[Dict[str, Any]]:
        return [dict(event) for event in self._events]

    def skip_remaining(
        self,
        reason: str,
        *,
        after_stage: Optional[str] = None,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Mark not-yet-started downstream stages SKIPPED (never successful)."""
        order = [stage for stage, _label in self.stage_order]
        start_index = -1
        if after_stage is not None and after_stage in order:
            start_index = order.index(after_stage)
        for index, stage in enumerate(order):
            if index <= start_index:
                continue
            if self.stage_status(stage) == STAGE_PENDING:
                payload = {"reason": reason}
                if detail:
                    payload.update(dict(detail))
                self.finish(stage, STAGE_SKIPPED, payload, duration_ms=0.0)

    def finalize_pending(self, reason: str = "not_reached") -> None:
        """Finalize any stage still PENDING/RUNNING after an exception."""
        for stage, _label in self.stage_order:
            status = self.stage_status(stage)
            if status == STAGE_PENDING:
                self.finish(stage, STAGE_SKIPPED, {"reason": reason}, duration_ms=0.0)
            elif status == STAGE_RUNNING:
                self.finish(stage, STAGE_FAILED, {"reason": reason})
