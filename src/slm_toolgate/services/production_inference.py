"""Production inference pipeline combining extraction, frozen RiskGate, and monitoring.

The service delegates all prediction/calibration/policy logic to the frozen
``gate.RiskGate`` loaded through the existing ``inference_service``. It never
changes the model, calibrator, alpha, or CRC threshold, and it never invents
missing token-level statistics: a live request without a real generation trace
is returned as ``BLOCKED`` rather than scored with fabricated features.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..adapters.base import GenerationResult
from ..adapters.parsing import parse_calls_from_text, parse_tool_calls
from ..domain.schemas import InferenceOutcome
from ..execution import (
    ControlledExecutor,
    ExecutionPolicy,
    ExecutionRequest,
    ExecutionResult,
    JsonlAuditLog,
    builtin_safe_tools,
)
from ..features import FeatureExtractor, GenerationTrace, TokenStep
from ..features.embeddings import EmbeddingBackend
from ..monitoring import MonitoringStore, PredictionEvent
from ..security import (
    RuntimeProfile,
    SecurityGuard,
    get_runtime_profile,
)
from .inference_service import get_risk_gate
from .stage_events import (
    STAGE_ABSTAINED,
    STAGE_BLOCKED,
    STAGE_COMPLETED,
    STAGE_CRC_DECISION,
    STAGE_FEATURE_EXTRACTION,
    STAGE_LIGHTGBM_PREDICTION,
    STAGE_PASSED,
    STAGE_PLATT_CALIBRATION,
    STAGE_REJECTED,
    STAGE_RUNNING,
    STAGE_SKIPPED,
    STAGE_TOOLGUARD_POLICY,
    STAGE_WORKER_EXECUTION,
    STAGE_FAILED,
    StageCallback,
    emit_stage_event,
)


@dataclass(frozen=True)
class InferenceRequest:
    question: Any
    tools: List[Dict[str, Any]]
    calls: List[Dict[str, Any]]
    trace: Optional[GenerationTrace] = None
    request_id: Optional[str] = None
    client_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProductionInferenceOutcome:
    status: str
    request_id: str
    feature_source: str
    decision: Optional[str] = None
    raw_probability: Optional[float] = None
    calibrated_probability: Optional[float] = None
    alpha: Optional[float] = None
    lambda_value: Optional[float] = None
    policy: Optional[str] = None
    loss_unit: Optional[str] = None
    rule: Optional[str] = None
    reason: Optional[str] = None
    missing_imputed_features: List[str] = field(default_factory=list)
    features: Dict[str, Optional[float]] = field(default_factory=dict)
    extraction_status: Dict[str, str] = field(default_factory=dict)
    extraction_warnings: List[str] = field(default_factory=list)
    rejected_features: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    integrity_ok: bool = False
    profile: str = "local_demo"
    monitoring_recorded: bool = False
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProductionInferenceService:
    """Local inference service with extraction, security, and monitoring."""

    def __init__(
        self,
        *,
        profile_name: Optional[str] = None,
        profile: Optional[RuntimeProfile] = None,
        guard: Optional[SecurityGuard] = None,
        embedder: Optional[EmbeddingBackend] = None,
        monitoring_store: Optional[MonitoringStore] = None,
        verify_integrity: bool = True,
    ) -> None:
        self.profile = profile or get_runtime_profile(profile_name)
        self.guard = guard or SecurityGuard(self.profile)
        self.extractor = FeatureExtractor(embedder=embedder)
        self.monitoring_store = monitoring_store or MonitoringStore()
        self._gate = get_risk_gate()
        from gate.gate_config import verify_gate_frozen_inputs

        self._integrity_ok = True
        if verify_integrity:
            try:
                verify_gate_frozen_inputs()
            except Exception as exc:
                self._integrity_ok = False
                self._integrity_error = f"{type(exc).__name__}: {exc}"
            else:
                self._integrity_error = None
        else:
            self._integrity_error = None
            self._integrity_ok = False

    @property
    def integrity_ok(self) -> bool:
        return self._integrity_ok

    def _record_event(
        self,
        *,
        request_id: str,
        outcome: ProductionInferenceOutcome,
        latency_ms: float,
        request_metadata: Optional[Mapping[str, Any]] = None,
        features_hash: Optional[str] = None,
    ) -> bool:
        if not self.profile.record_monitoring_events:
            return False
        if outcome.status != "COMPLETE" or outcome.decision is None:
            return False
        metadata = dict(request_metadata or {})
        event = PredictionEvent(
            request_id=request_id,
            timestamp_unix=time.time(),
            release_id="slm-toolgate-v2-frozen-primary",
            model_name=str(self._gate.config.policy),
            decision=str(outcome.decision),
            raw_probability=float(outcome.raw_probability),
            calibrated_probability=float(outcome.calibrated_probability),
            lambda_value=float(outcome.lambda_value),
            alpha=float(outcome.alpha),
            policy_id=str(outcome.policy),
            latency_ms=float(latency_ms),
            missing_imputed_features=list(outcome.missing_imputed_features),
            extraction_status=dict(outcome.extraction_status),
            extraction_warnings=list(outcome.extraction_warnings),
            features=dict(outcome.features) if self.profile.log_features else None,
            request_features_hash=features_hash,
            metadata=metadata,
        )
        self.monitoring_store.record(event)
        return True

    def _gate_feature_vector(self, features: Mapping[str, Any]) -> Dict[str, Optional[float]]:
        return {name: features.get(name) for name in self._gate.config.feature_names}

    def _evaluate_features(
        self,
        *,
        features: Dict[str, Optional[float]],
        source: str,
        request_id: str,
        extraction_status: Dict[str, str],
        warnings: List[str],
        metadata: Optional[Mapping[str, Any]] = None,
        stage_callback: Optional[StageCallback] = None,
    ) -> ProductionInferenceOutcome:
        started = time.perf_counter()
        rejected: List[str] = []
        gate_result = None
        error: Optional[str] = None
        gate_started: Optional[float] = None
        gate_invoked = False
        approved_missing = set(self._gate.config.approved_missing_features)
        # Fail closed: approximate or unverified extraction features must never
        # be passed silently into the frozen RiskGate. Every feature in the
        # frozen 18-feature schema must carry an explicit COMPLETE verification
        # status before the frozen model/calibrator/CRC policy is consulted.
        non_complete = sorted(
            name
            for name in self._gate.config.feature_names
            if extraction_status.get(name, "MISSING_STATUS") != "COMPLETE"
        )
        missing_required = [
            name
            for name in self._gate.config.feature_names
            if name not in approved_missing
            and (
                features.get(name) is None
                or (
                    isinstance(features.get(name), float)
                    and math.isnan(float(features[name]))
                )
            )
        ]
        if not self._integrity_ok:
            error = f"frozen_integrity_failed: {self._integrity_error}"
        elif non_complete:
            rejected = list(non_complete)
            details = ", ".join(
                f"{name}={extraction_status.get(name, 'MISSING_STATUS')}"
                for name in non_complete
            )
            error = (
                "partial_or_unverified_features_blocked: "
                + details
                + "; frozen RiskGate requires all 18 features to carry explicit "
                "COMPLETE verification status (unverified values are never fed "
                "silently)"
            )
        elif missing_required:
            rejected = list(missing_required)
            error = (
                "missing_required_features: "
                + ", ".join(missing_required)
                + "; live requests must not fabricate token statistics"
            )
        else:
            gate_started = time.perf_counter()
            gate_invoked = True
            emit_stage_event(
                stage_callback,
                STAGE_LIGHTGBM_PREDICTION,
                STAGE_RUNNING,
                detail={
                    "operation": "frozen RiskGate.evaluate (LightGBM C raw -> Platt -> group CRC)",
                    "model_sha256": self._gate.config.model_sha256,
                },
            )
            try:
                gate_result = self._gate.evaluate(features)
            except Exception as exc:
                error = f"feature_validation_failed: {type(exc).__name__}: {exc}"
                for name, value in features.items():
                    if value is None and name not in approved_missing:
                        rejected.append(name)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        if gate_result is None:
            gate_elapsed_ms = (
                round((time.perf_counter() - gate_started) * 1000.0, 4)
                if gate_started is not None
                else 0.0
            )
            emit_stage_event(
                stage_callback,
                STAGE_LIGHTGBM_PREDICTION,
                STAGE_BLOCKED,
                detail={
                    "error": error,
                    "gate_invoked": bool(gate_invoked),
                    "operation": "frozen RiskGate.evaluate (not completed)",
                },
                duration_ms=gate_elapsed_ms,
            )
        else:
            gate_elapsed_ms = round(
                (time.perf_counter() - gate_started) * 1000.0, 4
            )
            config = self._gate.config
            emit_stage_event(
                stage_callback,
                STAGE_LIGHTGBM_PREDICTION,
                STAGE_COMPLETED,
                detail={
                    "raw_probability": float(gate_result.raw_probability),
                    "model_sha256": config.model_sha256,
                    "artifact_name": "LightGBM Configuration C",
                    "duration_scope": (
                        "measured frozen RiskGate.evaluate call (LightGBM C raw + "
                        "Platt calibration + group-CRC decision executed atomically)"
                    ),
                },
                duration_ms=gate_elapsed_ms,
            )
            # The frozen RiskGate executes LightGBM, Platt, and CRC inside one
            # atomic call. Report the derived Platt/CRC stages with the actual
            # shared measurement instead of duplicating inference or inventing
            # independent timings.
            emit_stage_event(
                stage_callback,
                STAGE_PLATT_CALIBRATION,
                STAGE_COMPLETED,
                detail={
                    "raw_probability": float(gate_result.raw_probability),
                    "calibrated_probability": float(gate_result.calibrated_probability),
                    "calibrator_sha256": config.calibrator_sha256,
                    "artifact_name": "StablePlattCalibrator (frozen selected_calibrator)",
                    "timing_scope": (
                        "derived from the same atomic frozen RiskGate.evaluate call; "
                        "duration reported on lightgbm_prediction"
                    ),
                    "shared_gate_duration_ms": gate_elapsed_ms,
                },
                duration_ms=0.0,
            )
            emit_stage_event(
                stage_callback,
                STAGE_CRC_DECISION,
                (
                    STAGE_ABSTAINED
                    if str(gate_result.decision).upper() == "ABSTAIN"
                    else STAGE_COMPLETED
                ),
                detail={
                    "decision": gate_result.decision,
                    "raw_probability": float(gate_result.raw_probability),
                    "calibrated_probability": float(gate_result.calibrated_probability),
                    "alpha": float(gate_result.alpha),
                    "lambda_value": float(gate_result.lambda_value),
                    "policy": gate_result.policy,
                    "loss_unit": gate_result.loss_unit,
                    "rule": gate_result.rule,
                    "reason": gate_result.reason,
                    "timing_scope": (
                        "derived from the same atomic frozen RiskGate.evaluate call; "
                        "duration reported on lightgbm_prediction"
                    ),
                    "shared_gate_duration_ms": gate_elapsed_ms,
                },
                duration_ms=0.0,
            )
        features_hash = hashlib.sha256(
            json.dumps(features, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if gate_result is None:
            outcome = ProductionInferenceOutcome(
                status="BLOCKED",
                request_id=request_id,
                feature_source=source,
                features=dict(features),
                extraction_status=dict(extraction_status),
                extraction_warnings=list(warnings),
                rejected_features=sorted(set(rejected)),
                latency_ms=latency_ms,
                integrity_ok=self._integrity_ok,
                profile=self.profile.name,
                error=error,
            )
            return outcome
        outcome = ProductionInferenceOutcome(
            status="COMPLETE",
            request_id=request_id,
            feature_source=source,
            decision=gate_result.decision,
            raw_probability=float(gate_result.raw_probability),
            calibrated_probability=float(gate_result.calibrated_probability),
            alpha=float(gate_result.alpha),
            lambda_value=float(gate_result.lambda_value),
            policy=gate_result.policy,
            loss_unit=gate_result.loss_unit,
            rule=gate_result.rule,
            reason=gate_result.reason,
            missing_imputed_features=list(gate_result.missing_imputed_features),
            features=dict(features),
            extraction_status=dict(extraction_status),
            extraction_warnings=list(warnings),
            latency_ms=latency_ms,
            integrity_ok=self._integrity_ok,
            profile=self.profile.name,
        )
        outcome.monitoring_recorded = self._record_event(
            request_id=request_id,
            outcome=outcome,
            latency_ms=latency_ms,
            request_metadata=metadata,
            features_hash=features_hash,
        )
        return outcome

    def evaluate_feature_vector(
        self,
        feature_vector: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        api_key: Optional[str] = None,
        stage_callback: Optional[StageCallback] = None,
    ) -> ProductionInferenceOutcome:
        """Evaluate an already-extracted 18-feature vector (e.g. verified replay)."""
        self.guard.authenticate(api_key)
        self.guard.check_rate_limit()
        # Validate structural payload limits for the feature vector directly.
        self.guard.validate(question="", tools=[], calls=[])
        request_id = request_id or uuid.uuid4().hex
        features = self._gate_feature_vector(feature_vector)
        from ..features.extractor import FEATURE_EXTRACTION_STATUS

        emit_stage_event(
            stage_callback,
            STAGE_FEATURE_EXTRACTION,
            STAGE_COMPLETED,
            detail={
                "feature_source": "precomputed_feature_vector",
                "feature_count": len(features),
                "extraction_ran": False,
                "note": "caller-supplied precomputed feature vector; extractor not re-run",
            },
            duration_ms=0.0,
        )
        return self._evaluate_features(
            features=features,
            source="precomputed_feature_vector",
            request_id=request_id,
            # The caller supplies the full vector directly (frozen replay or an
            # external verified pipeline); none of the approximate extractor
            # implementations are used on this path. Record that provenance
            # explicitly instead of claiming extractor approximations.
            extraction_status={
                name: "COMPLETE" for name in self._gate.config.feature_names
            },
            warnings=[
                "Feature vector was supplied precomputed; extraction was not "
                "re-run so caller-supplied values are evaluated directly. "
                f"Extractor feature statuses: "
                f"({ {k: v for k, v in FEATURE_EXTRACTION_STATUS.items() if v != 'COMPLETE'} or 'all COMPLETE'} )."
            ],
            metadata=metadata,
            stage_callback=stage_callback,
        )

    def analyze(
        self,
        request: InferenceRequest,
        *,
        api_key: Optional[str] = None,
        stage_callback: Optional[StageCallback] = None,
    ) -> ProductionInferenceOutcome:
        """Run live extraction plus frozen RiskGate evaluation for one request."""
        self.guard.authenticate(api_key)
        self.guard.check_rate_limit()
        self.guard.validate(
            question=request.question, tools=request.tools, calls=request.calls
        )
        request_id = request.request_id or uuid.uuid4().hex
        started = time.perf_counter()
        if request.trace is None:
            extraction_started = time.perf_counter()
            emit_stage_event(
                stage_callback,
                STAGE_FEATURE_EXTRACTION,
                STAGE_RUNNING,
                detail={"feature_source": "live_extraction", "has_generation_trace": False},
            )
            from ..features.extractor import FEATURE_EXTRACTION_STATUS, extract_feature_vector

            record = {
                "question": request.question,
                "tools": request.tools,
                "parsed_calls": request.calls,
            }
            extracted = extract_feature_vector(
                record,
                include_semantic=False,
                prefer_recorded_values=False,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            emit_stage_event(
                stage_callback,
                STAGE_FEATURE_EXTRACTION,
                STAGE_BLOCKED,
                detail={
                    "error": "missing_generation_trace",
                    "feature_source": "live_extraction",
                    "note": "token-level statistics unavailable without a real trace",
                },
                duration_ms=round(
                    (time.perf_counter() - extraction_started) * 1000.0, 4
                ),
            )
            return ProductionInferenceOutcome(
                status="BLOCKED",
                request_id=request_id,
                feature_source="live_extraction",
                features=dict(extracted.features),
                extraction_status=dict(FEATURE_EXTRACTION_STATUS),
                extraction_warnings=list(extracted.warnings)
                + [
                    "No generation trace was supplied; token-level statistics are "
                    "unavailable and the gate cannot be evaluated without fabricating them."
                ],
                rejected_features=[
                    name
                    for name in (
                        "mean_log_prob",
                        "min_token_prob",
                        "mean_entropy",
                        "max_entropy",
                        "mean_margin",
                        "name_mean_log_prob",
                        "args_mean_log_prob",
                    )
                ],
                latency_ms=latency_ms,
                integrity_ok=self._integrity_ok,
                profile=self.profile.name,
                error="missing_generation_trace",
            )
        extraction_started = time.perf_counter()
        emit_stage_event(
            stage_callback,
            STAGE_FEATURE_EXTRACTION,
            STAGE_RUNNING,
            detail={
                "feature_source": "live_extraction",
                "has_generation_trace": True,
                "token_step_count": len(request.trace.token_steps),
            },
        )
        extracted = self.extractor.extract(
            {
                "question": request.question,
                "tools": request.tools,
                "parsed_calls": request.calls,
            },
            trace=request.trace,
            include_semantic=True,
        )
        extraction_elapsed_ms = round(
            (time.perf_counter() - extraction_started) * 1000.0, 4
        )
        non_complete = sorted(
            name
            for name, status in extracted.extraction_status.items()
            if status != "COMPLETE"
        )
        emit_stage_event(
            stage_callback,
            STAGE_FEATURE_EXTRACTION,
            STAGE_COMPLETED if not non_complete else STAGE_BLOCKED,
            detail={
                "feature_source": "live_extraction",
                "feature_count": len(extracted.features),
                "non_complete_features": non_complete,
                "warning_count": len(extracted.warnings),
                "warnings": list(extracted.warnings)[:8],
                "approximations": list(extracted.approximations),
            },
            duration_ms=extraction_elapsed_ms,
        )
        return self._evaluate_features(
            features=dict(extracted.features),
            source="live_extraction",
            request_id=request_id,
            extraction_status=dict(extracted.extraction_status),
            warnings=list(extracted.warnings),
            metadata={
                "client_id": request.client_id,
                **dict(request.metadata),
            },
            stage_callback=stage_callback,
        )

    def analyze_generation_result(
        self,
        *,
        question: Any,
        tools: List[Dict[str, Any]],
        generation: GenerationResult,
        calls: Optional[List[Dict[str, Any]]] = None,
        request_id: Optional[str] = None,
        client_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        api_key: Optional[str] = None,
        stage_callback: Optional[StageCallback] = None,
    ) -> ProductionInferenceOutcome:
        """Convenience wrapper converting a live adapter result into a request."""
        if calls is not None:
            parsed_calls = list(calls)
        elif generation.parsed_calls:
            parsed_calls = [dict(call) for call in generation.parsed_calls]
        else:
            parsed_calls = parse_calls_from_text(generation.text)
        trace = GenerationTrace(
            prompt_token_len=generation.prompt_token_len,
            token_steps=tuple(
                TokenStep(
                    token=step.token,
                    log_prob=step.log_prob,
                    entropy=step.entropy,
                    margin=step.margin,
                    kind=step.kind,
                )
                for step in generation.token_steps
            ),
            gen_token_len=generation.gen_token_len,
            raw_response=generation.text,
        )
        request = InferenceRequest(
            question=question,
            tools=tools,
            calls=parsed_calls,
            trace=trace,
            request_id=request_id,
            client_id=client_id,
            metadata={
                "model_id": generation.model_id,
                "model_revision": generation.model_revision,
                "runtime": generation.runtime,
                "retry_count": generation.retry_count,
                "ended_with_eos": generation.ended_with_eos,
                "hit_max_tokens": generation.hit_max_tokens,
                "tool_call_diagnostics": dict(generation.tool_call_diagnostics),
                **dict(metadata or {}),
            },
        )
        return self.analyze(
            request, api_key=api_key, stage_callback=stage_callback
        )

    def build_executor(
        self,
        *,
        audit_path: Optional[Path] = None,
        registry=None,
    ) -> ControlledExecutor:
        execution = dict(self.profile.execution or {})
        policy = ExecutionPolicy(
            enabled=bool(self.profile.allow_tool_execution and execution.get("enabled", False)),
            allowlist=tuple(execution.get("allowlist", []) or []),
            require_execute_decision=bool(
                execution.get("require_execute_decision", True)
            ),
            max_calls=int(execution.get("max_calls", 8)),
            timeout_seconds=float(execution.get("timeout_seconds", 2.0)),
            max_argument_bytes=int(execution.get("max_argument_bytes", 16_384)),
            max_string_length=int(execution.get("max_string_length", 4_096)),
            max_output_bytes=int(execution.get("max_output_bytes", 65_536)),
            allow_requires_approval=bool(
                execution.get("allow_requires_approval", False)
            ),
        )
        registry = registry or builtin_safe_tools()
        return ControlledExecutor(
            registry,
            policy,
            audit_log=JsonlAuditLog(audit_path),
        )

    def execute(
        self,
        outcome: ProductionInferenceOutcome,
        calls: List[Dict[str, Any]],
        *,
        approved: bool = False,
        executor: Optional[ControlledExecutor] = None,
        stage_callback: Optional[StageCallback] = None,
    ) -> ExecutionResult:
        """Route an inference outcome to the controlled executor."""
        if outcome.status != "COMPLETE":
            decision = "BLOCKED"
        else:
            decision = str(outcome.decision)
        executor = executor or self.build_executor()
        policy = executor.policy
        try:
            registry_schemas = executor.registry.describe()
        except Exception:
            registry_schemas = []
        policy_detail: Dict[str, Any] = {
            "enabled": bool(policy.enabled),
            "allowlist": list(policy.allowlist),
            "registered_tools": executor.registry.names(),
            "registry_schemas": registry_schemas,
            "require_execute_decision": bool(policy.require_execute_decision),
            "max_calls": int(policy.max_calls),
            "timeout_seconds": float(policy.timeout_seconds),
            "max_argument_bytes": int(policy.max_argument_bytes),
            "max_string_length": int(policy.max_string_length),
            "max_output_bytes": int(policy.max_output_bytes),
            "allow_requires_approval": bool(policy.allow_requires_approval),
            "isolation": "process",
            "decision_input": decision,
            "upstream_outcome_status": outcome.status,
        }
        emit_stage_event(
            stage_callback,
            STAGE_TOOLGUARD_POLICY,
            STAGE_RUNNING,
            detail=policy_detail,
        )
        toolguard_started = time.perf_counter()
        try:
            result = executor.execute(
                ExecutionRequest(
                    request_id=outcome.request_id,
                    decision=decision,
                    calls=list(calls),
                    approved=approved,
                )
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - toolguard_started) * 1000.0, 4)
            emit_stage_event(
                stage_callback,
                STAGE_TOOLGUARD_POLICY,
                STAGE_FAILED,
                detail={
                    **policy_detail,
                    "error": f"{type(exc).__name__}: {exc}",
                    "duration_scope": "ControlledExecutor.execute",
                },
                duration_ms=elapsed_ms,
            )
            emit_stage_event(
                stage_callback,
                STAGE_WORKER_EXECUTION,
                STAGE_SKIPPED,
                detail={"reason": "ToolGuard policy stage raised an exception"},
                duration_ms=0.0,
            )
            raise
        elapsed_ms = round((time.perf_counter() - toolguard_started) * 1000.0, 4)
        call_results = [item.as_dict() for item in result.call_results]
        worker_statuses = {"EXECUTED", "TIMEOUT", "ERROR"}
        reached_worker = [
            item for item in call_results if item.get("status") in worker_statuses
        ]
        rejected_calls = [
            item for item in call_results if item.get("status") == "REJECTED"
        ]
        worker_failed = any(
            item.get("status") in {"TIMEOUT", "ERROR"} for item in reached_worker
        )
        if outcome.status != "COMPLETE":
            toolguard_status = STAGE_BLOCKED
        elif result.status == "REJECTED" or rejected_calls or not reached_worker:
            toolguard_status = STAGE_REJECTED
        else:
            toolguard_status = STAGE_PASSED
        call_summary = [
            {
                "index": item.get("index"),
                "tool_name": item.get("tool_name"),
                "status": item.get("status"),
                "error": item.get("error"),
                "output": item.get("output"),
                "duration_ms": item.get("duration_ms"),
            }
            for item in call_results
        ]
        emit_stage_event(
            stage_callback,
            STAGE_TOOLGUARD_POLICY,
            toolguard_status,
            detail={
                **policy_detail,
                "result_status": result.status,
                "result_reason": result.reason,
                "call_results": call_summary,
                "worker_launched": bool(reached_worker),
                "duration_scope": (
                    "ControlledExecutor.execute (policy checks + allowlisted "
                    "isolated worker subprocess when reached)"
                ),
            },
            duration_ms=elapsed_ms,
        )
        if not reached_worker:
            if outcome.status != "COMPLETE":
                reason = (
                    "Upstream pipeline blocked; no tool call reached ToolGuard "
                    "allowlist/worker execution (executor rejected request)."
                )
            elif decision != "EXECUTE":
                reason = (
                    "Gate decision was not EXECUTE; worker process was not launched."
                )
            elif not call_results:
                reason = "No parsed tool calls; worker process was not launched."
            else:
                reason = (
                    "All calls rejected by ToolGuard policy/allowlist/argument "
                    "validation; worker process was not launched."
                )
            emit_stage_event(
                stage_callback,
                STAGE_WORKER_EXECUTION,
                STAGE_SKIPPED,
                detail={
                    "reason": reason,
                    "isolation": "process",
                    "call_results": call_summary,
                },
                duration_ms=0.0,
            )
        else:
            worker_status = STAGE_FAILED if worker_failed else STAGE_PASSED
            worker_duration_ms = round(
                sum(float(item.get("duration_ms") or 0.0) for item in reached_worker),
                4,
            )
            emit_stage_event(
                stage_callback,
                STAGE_WORKER_EXECUTION,
                worker_status,
                detail={
                    "isolation": "process",
                    "isolation_note": (
                        "Each allowed call runs in a fresh killable worker subprocess "
                        "with bounded timeout and output; process isolation, not a full "
                        "OS sandbox."
                    ),
                    "worker_duration_scope": "sum of measured per-call worker durations",
                    "timeout_seconds": float(policy.timeout_seconds),
                    "max_output_bytes": int(policy.max_output_bytes),
                    "call_results": call_summary,
                    "return_codes_note": (
                        "Executor reports failed worker return codes as ERROR with "
                        "worker_exit_<code> detail in the call error field."
                    ),
                },
                duration_ms=worker_duration_ms,
            )
        return result


__all__ = [
    "InferenceRequest",
    "ProductionInferenceOutcome",
    "ProductionInferenceService",
    "parse_calls_from_text",
    "parse_tool_calls",
]
