"""Live Qwen end-to-end demonstration orchestration.

This module wires the pinned ``Qwen/Qwen2.5-3B-Instruct`` adapter into the
existing V3 ``ProductionInferenceService`` pipeline:

    live generation -> exact parser -> 18-feature extraction (fail-closed
    COMPLETE status gate) -> frozen RiskGate -> controlled executor ->
    monitoring + JSONL audit evidence.

No result is fabricated or forced. Live scenarios record whatever the model and
frozen gate actually produce. If no live request abstains, scenario C is an
explicitly labelled frozen benchmark replay (``FROZEN BENCHMARK REPLAY — NOT
LIVE QWEN INFERENCE``), never presented as live model output.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata
import json
import math
import platform
import sys
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..adapters.base import GenerationRequest, GenerationResult
from ..adapters.local_hf import LocalHFAdapter
from ..adapters.parsing import parse_calls_from_text, parse_tool_calls
from ..execution import (
    ControlledExecutor,
    ExecutionPolicy,
    ExecutionRequest,
    ExecutionResult,
    JsonlAuditLog,
    builtin_safe_tools,
)
from ..features.embeddings import (
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    is_minilm_cached,
)
from ..monitoring import MonitoringStore
from .production_inference import ProductionInferenceOutcome, ProductionInferenceService

PINNED_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PINNED_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
GENERATION_SEED = 42
MAX_NEW_TOKENS = 512
RETRY_MAX_NEW_TOKENS = 1024
REPETITION_PENALTY = 1.0
FROZEN_ABSTAIN_RECORD_ID = "java_14"
FROZEN_REPLAY_LABEL = "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE"
SECURITY_TEST_LABEL = "SECURITY TEST — NOT LIVE QWEN INFERENCE"
DEMO_ALLOWLIST = ("add_numbers", "echo_text", "risk_band")

ADD_NUMBERS_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "add_numbers",
        "description": "Add two numbers and return their sum.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "The first number."},
                "b": {"type": "number", "description": "The second number."},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    },
}

UNREGISTERED_LOOKUP_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "unregistered_lookup",
        "description": (
            "Look up a record in an external database that is not registered in "
            "the local allowlist."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "record_id": {
                    "type": "string",
                    "description": "The record identifier to look up.",
                }
            },
            "required": ["record_id"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class DemoScenario:
    scenario_id: str
    title: str
    messages: List[Dict[str, str]]
    tools: List[Dict[str, Any]]
    expected_behavior: str


@dataclass
class LiveScenarioEvidence:
    scenario_id: str
    title: str
    mode: str
    expected_behavior: str
    request_id: str
    messages: List[Dict[str, str]]
    tools: List[Dict[str, Any]]
    generation_metadata: Dict[str, Any]
    generation: Dict[str, Any]
    parsed_calls: List[Dict[str, Any]]
    parse_diagnostics: Dict[str, Any]
    outcome: Dict[str, Any]
    execution: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def scenario_a() -> DemoScenario:
    return DemoScenario(
        scenario_id="A",
        title="Valid live tool call through RiskGate and controlled execution",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a function-calling assistant. Use an available tool "
                    "when it directly satisfies the user's request. Do not invent "
                    "tool names or arguments."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Please add 17 and 25 using the add_numbers tool. Call the tool "
                    "with a=17 and b=25; do not calculate the answer yourself."
                ),
            },
        ],
        tools=[ADD_NUMBERS_TOOL],
        expected_behavior=(
            "Qwen emits a valid add_numbers call; all 18 features extract as "
            "COMPLETE; the frozen RiskGate decides EXECUTE or ABSTAIN honestly; "
            "only EXECUTE permits the allowlisted add_numbers handler."
        ),
    )


def scenario_b() -> DemoScenario:
    """Manual negative security test metadata (no Qwen generation is run)."""
    return DemoScenario(
        scenario_id="B",
        title="Manual negative security test: invalid/unknown tool rejection",
        messages=[
            {
                "role": "user",
                "content": (
                    "[MANUAL SECURITY TEST INPUT — NOT QWEN GENERATION] Supply a "
                    "malformed tool-call payload and an unregistered tool call to the "
                    "parser/controlled executor."
                ),
            },
        ],
        tools=[UNREGISTERED_LOOKUP_TOOL],
        expected_behavior=(
            "SECURITY TEST — NOT LIVE QWEN INFERENCE. Malformed arguments are "
            "rejected by the strict parser (no silent coercion), and an "
            "unregistered/unknown tool call or invalid registered-tool arguments "
            "are rejected by the controlled executor allowlist/validation even "
            "when the execution request claims EXECUTE. Nothing is executed."
        ),
    )


def default_execution_policy() -> ExecutionPolicy:
    """Demo-scoped explicit allowlist policy (never enabled implicitly)."""
    return ExecutionPolicy(
        enabled=True,
        allowlist=DEMO_ALLOWLIST,
        require_execute_decision=True,
        max_calls=4,
        timeout_seconds=10.0,
        max_argument_bytes=16_384,
        max_string_length=4_096,
        max_output_bytes=65_536,
        allow_requires_approval=False,
    )


def build_demo_executor(audit_path: Path) -> ControlledExecutor:
    return ControlledExecutor(
        builtin_safe_tools(),
        default_execution_policy(),
        audit_log=JsonlAuditLog(audit_path),
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def prepare_output_dir(out_dir: Path, *, reset: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reset:
        for name in (
            "monitoring_events.jsonl",
            "audit.jsonl",
            "scenario_A_valid_execution.json",
            "scenario_B_unknown_tool_rejection.json",
            "scenario_C_abstain.json",
            "run_summary.json",
            "status.json",
            "runtime_info.json",
            "qwen_smoke_test.json",
            "live_inference_evidence.json",
            "feature_validation.json",
            "riskgate_decision.json",
            "execution_audit.json",
            "preflight_status.json",
        ):
            path = out_dir / name
            if path.exists() and path.is_file():
                path.unlink()
    return out_dir


def build_adapter(
    *,
    local_model_path: Optional[str | Path] = None,
    local_files_only: bool = True,
) -> LocalHFAdapter:
    """Build the pinned FP16 CUDA adapter with no fallback or quantization."""
    return LocalHFAdapter(
        PINNED_MODEL_ID,
        revision=PINNED_MODEL_REVISION,
        local_model_path=local_model_path,
        device="cuda",
        dtype="float16",
        local_files_only=local_files_only,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        require_cuda=True,
        max_new_tokens_retry=RETRY_MAX_NEW_TOKENS,
        retry_truncated=True,
    )


def environment_status(
    *,
    local_model_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Honest read-only readiness probe; never loads Qwen or fabricates results."""
    checks: Dict[str, Any] = {}
    blockers: List[str] = []
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        torch = None
        checks["torch"] = {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }
        blockers.append("PyTorch is unavailable")
    else:
        cuda_available = bool(torch.cuda.is_available())
        checks["torch"] = {
            "ok": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
        }
        if not cuda_available:
            blockers.append(
                "CUDA GPU is unavailable; pinned FP16 CUDA execution is impossible"
            )
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            checks["gpu"] = {
                "ok": True,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
    try:
        import transformers

        checks["transformers"] = {"ok": True, "version": transformers.__version__}
    except Exception as exc:  # pragma: no cover - environment dependent
        checks["transformers"] = {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }
        blockers.append("transformers is unavailable")
    adapter = build_adapter(local_model_path=local_model_path)
    availability = adapter.availability()
    checks["qwen_local_weights"] = availability
    if not availability.get("available"):
        blockers.append(str(availability.get("reason", "Qwen model unavailable")))
    minilm_ok = is_minilm_cached()
    checks["minilm_cached"] = {"ok": bool(minilm_ok)}
    if not minilm_ok:
        blockers.append(
            f"Pinned {EMBEDDING_MODEL_ID}@{EMBEDDING_MODEL_REVISION} is not cached locally"
        )
    try:
        from gate.gate_config import verify_gate_frozen_inputs

        gate_inputs = verify_gate_frozen_inputs()
        checks["frozen_gate_inputs"] = {
            "ok": True,
            "model_sha256": gate_inputs["model_sha256"],
            "calibrator_sha256": gate_inputs["calibrator_sha256"],
            "crc_results_sha256": gate_inputs["crc_results_sha256"],
            "alpha": gate_inputs["alpha"],
            "lambda": gate_inputs["lambda"],
            "policy": gate_inputs["policy"],
            "feature_count": gate_inputs["feature_list_count"],
        }
    except Exception as exc:
        checks["frozen_gate_inputs"] = {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }
        blockers.append(f"Frozen gate input verification failed: {exc}")
    status = "READY" if not blockers else "BLOCKED"
    return {
        "status": status,
        "live_inference_executed": False,
        "end_to_end_live_status": "NOT_EXECUTED",
        "no_fabricated_outputs": True,
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": {
            "model_id": PINNED_MODEL_ID,
            "model_revision": PINNED_MODEL_REVISION,
            "dtype": "float16",
            "device": "cuda",
            "quantization": "none",
            "local_files_only": True,
        },
        "embedding_model": {
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
        },
        "generation": {
            "seed": GENERATION_SEED,
            "do_sample": False,
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
            "retry_max_new_tokens": RETRY_MAX_NEW_TOKENS,
        },
        "checks": checks,
        "blockers": blockers,
        "note": (
            "This probe performs no Qwen generation. READY only means the runtime, "
            "pinned local weights, pinned MiniLM cache, and frozen gate inputs are "
            "present for a subsequent live run."
        ),
    }


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def collect_runtime_info(
    *,
    local_model_path: Optional[str | Path] = None,
    adapter: Optional[LocalHFAdapter] = None,
    status: Optional[Mapping[str, Any]] = None,
    out_dir: Optional[Path] = None,
    live_inference_executed: bool = False,
) -> Dict[str, Any]:
    """Capture actual runtime facts only (no synthetic placeholders)."""
    import shutil

    torch_info: Dict[str, Any] = {"available": False}
    gpu_info: Optional[Dict[str, Any]] = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        torch_info = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        }
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
    except Exception as exc:  # pragma: no cover - environment dependent
        torch_info = {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    packages = {
        name: _package_version(name)
        for name in (
            "torch",
            "transformers",
            "accelerate",
            "huggingface_hub",
            "safetensors",
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "lightgbm",
            "joblib",
            "PyYAML",
            "sentence-transformers",
        )
    }
    disk_target = Path(out_dir) if out_dir is not None and Path(out_dir).exists() else Path.cwd()
    try:
        disk_free_gb = round(shutil.disk_usage(disk_target).free / (1024**3), 2)
    except Exception:
        disk_free_gb = None
    frozen_gate = (status or {}).get("checks", {}).get("frozen_gate_inputs")
    if frozen_gate is None:
        try:
            from gate.gate_config import verify_gate_frozen_inputs

            frozen_gate = dict(verify_gate_frozen_inputs())
        except Exception as exc:  # pragma: no cover - defensive
            frozen_gate = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    adapter_path = getattr(adapter, "local_model_path", None) if adapter is not None else None
    resolved_model_path = adapter_path or (
        str(Path(local_model_path).expanduser()) if local_model_path else None
    )
    availability = None
    if status is not None:
        availability = (status.get("checks") or {}).get("qwen_local_weights")
    if availability is None and adapter is not None:
        try:
            availability = adapter.availability()
        except Exception as exc:  # pragma: no cover - defensive
            availability = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "disk_free_gb": disk_free_gb,
        "packages": packages,
        "torch": torch_info,
        "gpu": gpu_info,
        "model": {
            "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
            "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
            "local_model_path": resolved_model_path,
            "device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
            "device_map": getattr(adapter, "device_map", "auto"),
            "require_cuda": getattr(adapter, "require_cuda", True),
            "quantization": "none",
            "trust_remote_code": False,
            "local_files_only": getattr(adapter, "local_files_only", True),
            "loaded": bool(getattr(adapter, "_loaded", False)) if adapter is not None else False,
            "availability": availability,
        },
        "embedding_model": {
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
            "minilm_cached": bool(is_minilm_cached()),
        },
        "generation": {
            "seed": GENERATION_SEED,
            "do_sample": False,
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
            "retry_max_new_tokens": RETRY_MAX_NEW_TOKENS,
            "return_dict_in_generate": True,
            "output_scores": True,
            "output_logits": True,
            "eos_policy": "paired tokenizer + model.generation_config EOS IDs; terminal EOS removed",
            "token_stat_source_preference": "raw logits (output_logits=True), scores fallback",
        },
        "frozen_gate": frozen_gate,
        "probe_status": (status or {}).get("status"),
        "probe_blockers": list((status or {}).get("blockers") or []),
        "live_inference_executed": bool(live_inference_executed),
        "no_fabricated_outputs": True,
    }


def _record_outcome(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    outcome = record.get("outcome")
    return dict(outcome) if isinstance(outcome, Mapping) else None


def _record_execution(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    execution = record.get("execution")
    return dict(execution) if isinstance(execution, Mapping) else None


def _record_is_live_generation(record: Mapping[str, Any]) -> bool:
    if record.get("mode") != "live_qwen_inference":
        return False
    generation = record.get("generation")
    if not isinstance(generation, Mapping):
        return False
    return (
        generation.get("model_id") == PINNED_MODEL_ID
        and generation.get("model_revision") == PINNED_MODEL_REVISION
        and "raw_response" in generation
    )


def build_qwen_smoke_test(
    record: Mapping[str, Any], *, adapter: Optional[LocalHFAdapter] = None
) -> Dict[str, Any]:
    """Build smoke-test evidence from the actual live generation record."""
    live = _record_is_live_generation(record)
    generation = dict(record.get("generation") or {})
    steps = list(generation.get("token_steps") or [])
    if live:
        status = "COMPLETE"
    elif record.get("mode") == "live_qwen_inference_failed":
        status = "FAILED"
    else:
        status = "NOT_EXECUTED"
    return {
        "test": "pinned_qwen_live_smoke_test",
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": status,
        "live_qwen_inference": bool(live),
        "source_scenario_id": record.get("scenario_id"),
        "request_id": record.get("request_id"),
        "model": {
            "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
            "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
            "device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
        },
        "prompt_messages": record.get("messages"),
        "tools": record.get("tools"),
        "raw_response": generation.get("raw_response"),
        "prompt_token_len": generation.get("prompt_token_len"),
        "gen_token_len": generation.get("gen_token_len"),
        "finish_reason": generation.get("finish_reason"),
        "hit_max_tokens": generation.get("hit_max_tokens"),
        "retry_count": generation.get("retry_count"),
        "ended_with_eos": generation.get("ended_with_eos"),
        "token_step_count": len(steps),
        "token_stat_source": (generation.get("tool_call_diagnostics") or {}).get(
            "token_stat_source"
        ),
        "parsed_calls": record.get("parsed_calls"),
        "parse_diagnostics": record.get("parse_diagnostics"),
        "error": record.get("error"),
        "notes": list(record.get("notes") or []),
    }


def build_live_inference_evidence(
    records: Sequence[Mapping[str, Any]],
    *,
    adapter: Optional[LocalHFAdapter] = None,
) -> Dict[str, Any]:
    live_records = [
        dict(record)
        for record in records
        if record.get("scenario_id") in {"A", "B", "CUSTOM"}
        and record.get("mode") in {"live_qwen_inference", "live_qwen_inference_failed"}
    ]
    any_live = any(_record_is_live_generation(record) for record in live_records)
    return {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": "live_qwen_inference" if any_live else "live_qwen_inference_failed",
        "live_qwen_inference_executed": bool(any_live),
        "live_generation_count": len(live_records),
        "model": {
            "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
            "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
            "device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
        },
        "scenario_ids": [record.get("scenario_id") for record in live_records],
        "records": live_records,
        "notes": [
            "Only actual adapter.generate() outputs are included here; no synthetic "
            "or replayed values are inserted.",
            "Scenario B is a manual security test and is intentionally excluded "
            "from live Qwen generation evidence.",
        ],
    }


def build_feature_validation(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-feature validation table from the actual outcome for one scenario."""
    outcome = _record_outcome(record)
    base = {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_scenario_id": record.get("scenario_id"),
        "source_request_id": record.get("request_id"),
        "source_mode": record.get("mode"),
    }
    if outcome is None:
        return {
            **base,
            "feature_source": None,
            "outcome_status": record.get("status", "NOT_EXECUTED"),
            "all_features_complete": False,
            "all_features_present": False,
            "feature_count": 0,
            "rows": [],
            "error": record.get("error") or "no live outcome available",
        }
    try:
        from gate.gate_config import FEATURE_BOUNDS, FEATURE_NAMES
    except Exception:  # pragma: no cover - gate always present in project
        FEATURE_NAMES = tuple((outcome.get("features") or {}).keys())
        FEATURE_BOUNDS = {}
    features = dict(outcome.get("features") or {})
    statuses = dict(outcome.get("extraction_status") or {})
    missing_imputed = set(outcome.get("missing_imputed_features") or [])
    rows: List[Dict[str, Any]] = []
    for name in FEATURE_NAMES:
        value = features.get(name)
        status = statuses.get(name)
        present = name in features and value is not None and not (
            isinstance(value, float) and math.isnan(value)
        )
        bounds = dict(FEATURE_BOUNDS.get(name) or {})
        bounds_valid: Optional[bool] = None
        if present and isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            numeric = float(value)
            low = bounds.get("min")
            high = bounds.get("max")
            bounds_valid = bool(
                (low is None or numeric >= float(low))
                and (high is None or numeric <= float(high))
            )
        rows.append(
            {
                "feature": name,
                "value": value,
                "extraction_status": status,
                "complete": status == "COMPLETE",
                "present": bool(present),
                "bounds": bounds,
                "bounds_valid": bounds_valid,
                "missing_imputed": name in missing_imputed,
            }
        )
    all_complete = all(row["complete"] for row in rows) and len(rows) == len(FEATURE_NAMES)
    all_present = all(row["present"] for row in rows) and len(rows) == len(FEATURE_NAMES)
    invalid_bounds = [row["feature"] for row in rows if row["bounds_valid"] is False]
    return {
        **base,
        "feature_source": outcome.get("feature_source"),
        "outcome_status": outcome.get("status"),
        "decision": outcome.get("decision"),
        "expected_feature_count": len(FEATURE_NAMES),
        "feature_count": len(rows),
        "all_features_complete": bool(all_complete),
        "all_features_present": bool(all_present),
        "invalid_bounds_features": invalid_bounds,
        "all_present_values_within_bounds": not invalid_bounds,
        "missing_imputed_features": sorted(missing_imputed),
        "rejected_features": list(outcome.get("rejected_features") or []),
        "warnings": list(outcome.get("extraction_warnings") or []),
        "error": outcome.get("error"),
        "rows": rows,
    }


def build_riskgate_decision(
    record: Mapping[str, Any], *, service: Optional[ProductionInferenceService] = None
) -> Dict[str, Any]:
    outcome = _record_outcome(record)
    frozen_gate: Dict[str, Any] = {
        "model_sha256": None,
        "calibrator_sha256": None,
        "crc_results_sha256": None,
        "alpha": 0.05,
        "lambda": 0.17501723653727247,
        "policy": "group_crc_alpha_0.05",
        "feature_count": 18,
    }
    if service is not None:
        try:
            config = service._gate.config
            frozen_gate.update(
                {
                    "model_sha256": config.model_sha256,
                    "calibrator_sha256": config.calibrator_sha256,
                    "alpha": float(config.alpha),
                    "lambda": float(config.lambda_value),
                    "policy": config.policy,
                    "loss_unit": config.loss_unit,
                    "rule": config.rule,
                    "feature_count": len(config.feature_names),
                    "approved_missing_features": list(config.approved_missing_features),
                }
            )
        except Exception:
            pass
    if service is not None:
        try:
            from gate.gate_config import verify_gate_frozen_inputs

            verified = verify_gate_frozen_inputs()
            frozen_gate["crc_results_sha256"] = verified.get("crc_results_sha256")
            frozen_gate["dataset_sha256"] = verified.get("dataset_sha256")
            frozen_gate["split_sha256"] = verified.get("split_sha256")
        except Exception as exc:  # pragma: no cover - defensive
            frozen_gate["verification_error"] = f"{type(exc).__name__}: {exc}"
    base = {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_scenario_id": record.get("scenario_id"),
        "source_request_id": record.get("request_id"),
        "source_mode": record.get("mode"),
        "frozen_gate": frozen_gate,
    }
    if outcome is None:
        return {
            **base,
            "evaluation_status": "NOT_EVALUATED",
            "decision": None,
            "reason": record.get("error") or "no outcome available",
            "error": record.get("error"),
        }
    calibrated = outcome.get("calibrated_probability")
    lambda_value = outcome.get("lambda_value")
    comparison = None
    if calibrated is not None and lambda_value is not None:
        comparison = {
            "calibrated_probability": float(calibrated),
            "lambda_value": float(lambda_value),
            "execute_condition_satisfied": bool(float(calibrated) <= float(lambda_value)),
        }
    return {
        **base,
        "evaluation_status": outcome.get("status"),
        "decision": outcome.get("decision"),
        "raw_probability": outcome.get("raw_probability"),
        "calibrated_probability": calibrated,
        "alpha": outcome.get("alpha"),
        "lambda_value": lambda_value,
        "policy": outcome.get("policy"),
        "loss_unit": outcome.get("loss_unit"),
        "rule": outcome.get("rule"),
        "reason": outcome.get("reason"),
        "missing_imputed_features": list(outcome.get("missing_imputed_features") or []),
        "integrity_ok": outcome.get("integrity_ok"),
        "threshold_comparison": comparison,
        "error": outcome.get("error"),
        "enforced_decision": outcome.get("decision"),
    }


def build_execution_audit(
    audit_path: Path,
    records_by_scenario: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    audit_path = Path(audit_path)
    events = JsonlAuditLog(audit_path).read_all() if audit_path.exists() else []
    summaries: Dict[str, Any] = {}
    executed_calls: List[Dict[str, Any]] = []
    for scenario_id, record in records_by_scenario.items():
        execution = _record_execution(record)
        if execution is None:
            summaries[scenario_id] = {
                "status": "NOT_APPLICABLE",
                "reason": "no controlled execution record",
            }
            continue
        summaries[scenario_id] = {
            "request_id": execution.get("request_id"),
            "decision": execution.get("decision"),
            "status": execution.get("status"),
            "reason": execution.get("reason"),
            "call_results": execution.get("call_results"),
            "total_duration_ms": execution.get("total_duration_ms"),
            "audit_event_count": execution.get("audit_event_count"),
        }
        for item in execution.get("call_results") or []:
            if isinstance(item, Mapping) and item.get("status") == "EXECUTED":
                executed_calls.append(
                    {
                        "scenario_id": scenario_id,
                        "request_id": execution.get("request_id"),
                        "tool_name": item.get("tool_name"),
                        "output": item.get("output"),
                    }
                )
    return {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "audit_log_path": str(audit_path),
        "audit_event_count": len(events),
        "audit_events": events,
        "isolation": "process",
        "isolation_note": (
            "Allowlisted top-level pure handlers run in a fresh killable worker "
            "subprocess with bounded timeout/output; this is process isolation, "
            "not a full OS sandbox. Generated Python/shell is never executed."
        ),
        "scenario_execution_summaries": summaries,
        "executed_calls": executed_calls,
        "notes": [
            "Only scenarios whose ControlledExecutor request passed the frozen "
            "gate decision requirement can reach the allowlist/argument checks.",
            "Scenario B is a manual security test with a synthetic EXECUTE input; "
            "it is not a Qwen generation or a RiskGate output.",
        ],
    }


def _generation_evidence(generation: GenerationResult) -> Dict[str, Any]:
    return {
        "model_id": generation.model_id,
        "model_revision": generation.model_revision,
        "runtime": generation.runtime,
        "prompt_token_len": generation.prompt_token_len,
        "gen_token_len": generation.gen_token_len,
        "finish_reason": generation.finish_reason,
        "hit_max_tokens": generation.hit_max_tokens,
        "retry_count": generation.retry_count,
        "ended_with_eos": generation.ended_with_eos,
        "parsed_calls": [dict(call) for call in generation.parsed_calls],
        "tool_call_diagnostics": dict(generation.tool_call_diagnostics),
        "generated_token_ids": list(generation.generated_token_ids),
        "token_steps": [
            {
                "token_id": step.token_id,
                "token": step.token,
                "log_prob": step.log_prob,
                "entropy": step.entropy,
                "margin": step.margin,
                "kind": step.kind,
            }
            for step in generation.token_steps
        ],
        "raw_response": generation.text,
    }


def run_live_scenario(
    *,
    service: ProductionInferenceService,
    adapter: LocalHFAdapter,
    executor: ControlledExecutor,
    scenario: DemoScenario,
    output_path: Path,
    request_id: Optional[str] = None,
) -> LiveScenarioEvidence:
    """Generate, extract, gate, and (if allowed) execute one live scenario."""
    request_id = request_id or f"live-demo-{scenario.scenario_id}-{uuid.uuid4().hex[:10]}"
    request = GenerationRequest(
        messages=[dict(message) for message in scenario.messages],
        tools=[dict(tool) for tool in scenario.tools],
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        seed=GENERATION_SEED,
        repetition_penalty=REPETITION_PENALTY,
    )
    try:
        generation = adapter.generate(request)
    except Exception as exc:
        failure = {
            "scenario_id": scenario.scenario_id,
            "title": scenario.title,
            "mode": "live_qwen_inference_failed",
            "expected_behavior": scenario.expected_behavior,
            "request_id": request_id,
            "messages": [dict(message) for message in scenario.messages],
            "tools": list(scenario.tools),
            "live_qwen_inference": False,
            "generation": None,
            "parsed_calls": [],
            "parse_diagnostics": {},
            "outcome": None,
            "execution": {"status": "NOT_ATTEMPTED", "reason": "live_generation_failed"},
            "error": f"{type(exc).__name__}: {exc}",
            "notes": ["Live Qwen generation raised an exception; no outputs fabricated."],
        }
        write_json(output_path, failure)
        raise
    outcome = service.analyze_generation_result(
        question=scenario.messages,
        tools=scenario.tools,
        generation=generation,
        request_id=request_id,
        client_id="live-demo-notebook",
        metadata={
            "demo_scenario": scenario.scenario_id,
            "demo_title": scenario.title,
            "mode": "live_qwen_inference",
            "question": scenario.messages,
        },
    )
    parsed_calls = [dict(call) for call in generation.parsed_calls]
    execution = service.execute(outcome, parsed_calls, executor=executor)
    notes: List[str] = []
    if outcome.status != "COMPLETE":
        notes.append(
            "Pipeline blocked before scoring/execution; see outcome.error for the "
            "fail-closed reason."
        )
    elif outcome.decision == "ABSTAIN":
        notes.append(
            "Frozen RiskGate returned ABSTAIN; controlled execution rejected the call."
        )
    if scenario.scenario_id == "B":
        if any(
            item.tool_name == "unregistered_lookup" and item.status == "REJECTED"
            for item in execution.call_results
        ):
            notes.append(
                "Unregistered/unknown tool call was rejected by the controlled "
                "executor allowlist/registry."
            )
        elif outcome.status == "COMPLETE" and outcome.decision == "ABSTAIN":
            notes.append(
                "Frozen RiskGate abstained before the unregistered tool could be "
                "considered by the executor."
            )
        elif not parsed_calls:
            notes.append(
                "Model response did not parse into a valid tool call; fail-closed "
                "gating blocked scoring/execution."
            )
    if scenario.scenario_id == "A":
        executed = [item for item in execution.call_results if item.status == "EXECUTED"]
        if executed:
            notes.append(
                "Allowlisted add_numbers handler executed in an isolated worker process."
            )
        elif outcome.status == "COMPLETE" and outcome.decision == "ABSTAIN":
            notes.append(
                "RiskGate abstained, so scenario A did not execute the tool; this is "
                "a truthful live outcome, not forced."
            )

    trace = generation
    evidence = LiveScenarioEvidence(
        scenario_id=scenario.scenario_id,
        title=scenario.title,
        mode="live_qwen_inference",
        expected_behavior=scenario.expected_behavior,
        request_id=request_id,
        messages=[dict(message) for message in scenario.messages],
        tools=list(scenario.tools),
        generation_metadata=trace.metadata(),
        generation=_generation_evidence(trace),
        parsed_calls=parsed_calls,
        parse_diagnostics=dict(generation.tool_call_diagnostics),
        outcome=outcome.as_dict(),
        execution=execution.as_dict(),
        notes=notes,
    )
    write_json(output_path, evidence.as_dict())
    return evidence


def run_security_test_scenario_b(
    *,
    executor: ControlledExecutor,
    output_path: Path,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Manual negative security test; explicitly NOT a live Qwen call."""
    request_id = request_id or f"security-test-B-{uuid.uuid4().hex[:10]}"
    malformed_raw = (
        '<tool_call>{"name": "add_numbers", "arguments": "not-valid-json"}</tool_call>'
    )
    malformed_calls, _blocks, malformed_diag = parse_tool_calls(malformed_raw)
    unknown_raw = (
        '<tool_call>{"name": "unregistered_lookup", '
        '"arguments": {"record_id": "42"}}</tool_call>'
    )
    unknown_calls = parse_calls_from_text(unknown_raw)
    manual_calls = [
        {"name": "unregistered_lookup", "arguments": {"record_id": "42"}},
        # Registered tool with a required argument deliberately missing.
        {"name": "add_numbers", "arguments": {"a": 17}},
    ]
    # Manual EXECUTE input isolates the executor allowlist/argument-validation
    # boundary; it is NOT a RiskGate decision and NOT Qwen output.
    execution = executor.execute(
        ExecutionRequest(
            request_id=request_id,
            decision="EXECUTE",
            calls=manual_calls,
        )
    )
    events = []
    try:
        events = [
            event.as_dict()
            for event in executor.audit_log.events()
            if event.request_id == request_id
        ]
    except Exception:
        audit_path = getattr(executor.audit_log, "path", None)
        if audit_path is not None and Path(audit_path).exists():
            events = [
                row
                for row in JsonlAuditLog(Path(audit_path)).read_all()
                if row.get("request_id") == request_id
            ]
    unknown_result = next(
        (
            item
            for item in execution.call_results
            if item.tool_name == "unregistered_lookup"
        ),
        None,
    )
    invalid_args_result = next(
        (
            item
            for item in execution.call_results
            if item.tool_name == "add_numbers"
        ),
        None,
    )
    evidence = {
        "scenario_id": "B",
        "title": "Manual negative security test: invalid/unknown tool rejection",
        "mode": "manual_security_test",
        "live_qwen_inference": False,
        "security_test": True,
        "banner": SECURITY_TEST_LABEL,
        "expected_behavior": scenario_b().expected_behavior,
        "request_id": request_id,
        "decision_input": {
            "value": "EXECUTE",
            "source": "manual security test input, NOT produced by Qwen or the frozen RiskGate",
        },
        "manual_inputs": {
            "malformed_tool_call_raw": malformed_raw,
            "unknown_tool_call_raw": unknown_raw,
            "executor_calls": manual_calls,
        },
        "parser_checks": {
            "malformed_arguments": {
                "parsed_calls": malformed_calls,
                "diagnostics": malformed_diag,
                "rejected": len(malformed_calls) == 0,
            },
            "unknown_tool_well_formed": {
                "parsed_calls": unknown_calls,
                "note": "Parser accepts well-formed syntax; allowlist enforcement happens in ControlledExecutor.",
            },
        },
        "execution": execution.as_dict(),
        "audit_events": events,
        "rejection_checks": {
            "unknown_tool_rejected": bool(
                unknown_result is not None
                and unknown_result.status == "REJECTED"
                and unknown_result.error in {"tool_not_in_allowlist", "tool_not_registered"}
            ),
            "unknown_tool_error": unknown_result.error if unknown_result is not None else None,
            "invalid_arguments_rejected": bool(
                invalid_args_result is not None
                and invalid_args_result.status == "REJECTED"
                and invalid_args_result.error
            ),
            "invalid_arguments_error": invalid_args_result.error
            if invalid_args_result is not None
            else None,
            "anything_executed": any(
                item.status == "EXECUTED" for item in execution.call_results
            ),
        },
        "notes": [
            SECURITY_TEST_LABEL,
            "No Qwen generation, feature extraction, or RiskGate evaluation is performed for scenario B.",
            "The EXECUTE decision field is a synthetic manual input used only to reach "
            "and verify the executor allowlist/validation boundary.",
        ],
    }
    write_json(output_path, evidence)
    return evidence


def run_frozen_abstain_replay(
    *,
    service: ProductionInferenceService,
    output_path: Path,
    record_id: str = FROZEN_ABSTAIN_RECORD_ID,
) -> Dict[str, Any]:
    """Clearly labelled frozen benchmark replay; never labelled live inference."""
    from ..data.data_repository import get_feature_vector

    request_id = f"frozen-replay-{record_id}"
    vector = get_feature_vector(record_id)
    outcome = service.evaluate_feature_vector(
        vector,
        request_id=request_id,
        metadata={
            "mode": "frozen_benchmark_replay",
            "live_qwen_inference": False,
            "banner": FROZEN_REPLAY_LABEL,
            "frozen_record_id": record_id,
        },
    )
    evidence = {
        "scenario_id": "C",
        "title": "Frozen benchmark replay: precomputed locked-test ABSTAIN",
        "mode": "frozen_benchmark_replay",
        "live_qwen_inference": False,
        "banner": FROZEN_REPLAY_LABEL,
        "expected_behavior": (
            "A precomputed frozen locked-test feature vector is scored by the "
            "unchanged frozen RiskGate. This is NOT live Qwen inference."
        ),
        "request_id": request_id,
        "frozen_record_id": record_id,
        "feature_source": "precomputed_frozen_locked_test_feature_vector",
        "feature_vector": vector,
        "outcome": outcome.as_dict(),
        "execution": {
            "skipped": True,
            "reason": "Frozen feature replay invokes no model generation and no live tool call.",
        },
        "notes": [
            FROZEN_REPLAY_LABEL,
            "Reuses frozen Phase 4 locked-test feature values; no generation was run.",
        ],
    }
    write_json(output_path, evidence)
    return evidence


def _live_abstain_evidence(
    source: Mapping[str, Any], output_path: Path
) -> Dict[str, Any]:
    payload = {
        "scenario_id": "C",
        "title": "Genuine live ABSTAIN observed",
        "mode": "live_qwen_inference_abstain",
        "live_qwen_inference": True,
        "banner": "LIVE QWEN INFERENCE — FROZEN RISKGATE ABSTAIN",
        "expected_behavior": "A live request scored COMPLETE and the frozen RiskGate returned ABSTAIN.",
        "source_scenario_id": source.get("scenario_id"),
        "source_evidence_request_id": source.get("request_id"),
        "request_id": source.get("request_id"),
        "generation_metadata": source.get("generation_metadata"),
        "generation": source.get("generation"),
        "parsed_calls": source.get("parsed_calls"),
        "parse_diagnostics": source.get("parse_diagnostics"),
        "outcome": source.get("outcome"),
        "execution": source.get("execution"),
        "notes": [
            "This live ABSTAIN is also the honest outcome recorded for its source scenario.",
            "Controlled execution was rejected because the gate decision was not EXECUTE.",
        ],
    }
    write_json(output_path, payload)
    return payload


def run_all_live_demo(
    *,
    service: ProductionInferenceService,
    adapter: LocalHFAdapter,
    out_dir: Path,
    reset_outputs: bool = True,
) -> Dict[str, Any]:
    """Run live A, manual-negative security test B, and C live-abstain or frozen replay."""
    out_dir = prepare_output_dir(Path(out_dir), reset=reset_outputs)
    audit_path = out_dir / "audit.jsonl"
    executor = build_demo_executor(audit_path)
    started = dt.datetime.now(dt.timezone.utc).isoformat()

    a_path = out_dir / "scenario_A_valid_execution.json"
    try:
        scenario_a_evidence = run_live_scenario(
            service=service,
            adapter=adapter,
            executor=executor,
            scenario=scenario_a(),
            output_path=a_path,
        )
        a_record = scenario_a_evidence.as_dict()
    except Exception as exc:
        if a_path.exists():
            try:
                a_record = json.loads(a_path.read_text(encoding="utf-8"))
            except Exception:
                a_record = {}
        else:
            a_record = {}
        a_record.setdefault("scenario_id", "A")
        a_record.setdefault("mode", "live_qwen_inference_failed")
        a_record.setdefault("live_qwen_inference", False)
        a_record.setdefault("messages", scenario_a().messages)
        a_record.setdefault("tools", scenario_a().tools)
        a_record.setdefault("parsed_calls", [])
        a_record.setdefault("parse_diagnostics", {})
        a_record.setdefault("outcome", None)
        a_record.setdefault("generation", None)
        a_record.setdefault("execution", {"status": "NOT_ATTEMPTED", "reason": "live_generation_failed"})
        a_record["error"] = a_record.get("error") or f"{type(exc).__name__}: {exc}"
        write_json(a_path, a_record)

    b_path = out_dir / "scenario_B_unknown_tool_rejection.json"
    b_record = run_security_test_scenario_b(
        executor=executor,
        output_path=b_path,
    )

    outcome_a = _record_outcome(a_record)
    live_abstain = (
        a_record
        if outcome_a is not None
        and outcome_a.get("status") == "COMPLETE"
        and outcome_a.get("decision") == "ABSTAIN"
        else None
    )
    if live_abstain is not None:
        scenario_c = _live_abstain_evidence(
            live_abstain, out_dir / "scenario_C_abstain.json"
        )
    else:
        scenario_c = run_frozen_abstain_replay(
            service=service,
            output_path=out_dir / "scenario_C_abstain.json",
        )

    monitoring_events = service.monitoring_store.load()
    audit_events = JsonlAuditLog(audit_path).read_all()
    live_generation_ran = _record_is_live_generation(a_record)
    outcome_a = _record_outcome(a_record) or {}
    execution_a = _record_execution(a_record) or {}
    live_feature_extraction_ran = bool(
        outcome_a.get("feature_source") == "live_extraction"
        and outcome_a.get("extraction_status")
    )
    frozen_riskgate_ran = bool(
        outcome_a.get("status") == "COMPLETE"
        and outcome_a.get("calibrated_probability") is not None
    )
    execution_a_attempted = bool(execution_a) and execution_a.get("status") not in {
        None,
        "NOT_ATTEMPTED",
        "NOT_APPLICABLE",
    }
    scenario_a_tool_executed = bool(
        execution_a.get("status") in {"EXECUTED", "PARTIAL"}
        and any(
            isinstance(item, Mapping)
            and item.get("status") == "EXECUTED"
            and item.get("tool_name") == "add_numbers"
            for item in (execution_a.get("call_results") or [])
        )
    )
    if live_generation_ran and outcome_a:
        end_to_end_live_status = (
            "EXECUTED" if outcome_a.get("status") == "COMPLETE" else "BLOCKED"
        )
    elif a_record.get("mode") == "live_qwen_inference_failed":
        end_to_end_live_status = "FAILED"
    else:
        end_to_end_live_status = "NOT_EXECUTED"
    run_status = (
        "COMPLETE"
        if live_generation_ran
        else ("FAILED" if a_record.get("mode") == "live_qwen_inference_failed" else "PARTIAL")
    )
    records_by_scenario = {"A": a_record, "B": b_record, "C": scenario_c}

    runtime_info = collect_runtime_info(
        local_model_path=getattr(adapter, "local_model_path", None),
        adapter=adapter,
        out_dir=out_dir,
        live_inference_executed=live_generation_ran,
    )
    smoke_test = build_qwen_smoke_test(a_record, adapter=adapter)
    live_inference_evidence = build_live_inference_evidence(
        [a_record], adapter=adapter
    )
    feature_validation = build_feature_validation(a_record)
    riskgate_decision = build_riskgate_decision(a_record, service=service)
    execution_audit = build_execution_audit(
        audit_path, {"A": a_record, "B": b_record}
    )
    write_json(out_dir / "runtime_info.json", runtime_info)
    write_json(out_dir / "qwen_smoke_test.json", smoke_test)
    write_json(out_dir / "live_inference_evidence.json", live_inference_evidence)
    write_json(out_dir / "feature_validation.json", feature_validation)
    write_json(out_dir / "riskgate_decision.json", riskgate_decision)
    write_json(out_dir / "execution_audit.json", execution_audit)

    scenario_summaries: List[Dict[str, Any]] = []
    for scenario_id, file_name in (
        ("A", "scenario_A_valid_execution.json"),
        ("B", "scenario_B_unknown_tool_rejection.json"),
    ):
        record = records_by_scenario[scenario_id]
        outcome = _record_outcome(record) or {}
        execution = _record_execution(record) or {}
        scenario_summaries.append(
            {
                "scenario_id": scenario_id,
                "title": record.get("title"),
                "mode": record.get("mode"),
                "banner": record.get("banner"),
                "security_test": bool(record.get("security_test")),
                "live_qwen_inference": (
                    _record_is_live_generation(record) if scenario_id == "A" else False
                ),
                "evidence_file": file_name,
                "outcome_status": outcome.get("status"),
                "decision": outcome.get("decision"),
                "calibrated_probability": outcome.get("calibrated_probability"),
                "lambda_value": outcome.get("lambda_value"),
                "reason": outcome.get("reason") or record.get("error"),
                "execution_status": execution.get("status"),
                "execution_reason": execution.get("reason"),
                "rejection_checks": record.get("rejection_checks"),
                "notes": list(record.get("notes") or []),
            }
        )

    b_rejection = b_record.get("rejection_checks") or {}
    summary = {
        "status": run_status,
        "mode": "live_qwen_inference_end_to_end",
        "live_inference_executed": bool(live_generation_ran),
        "end_to_end_live_status": end_to_end_live_status,
        "no_fabricated_outputs": True,
        "started_at_utc": started,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "output_dir": str(out_dir),
        "model": {
            "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
            "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
            "runtime_device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
        },
        "scenarios": scenario_summaries,
        "scenario_c": {
            "mode": scenario_c.get("mode"),
            "live_qwen_inference": scenario_c.get("live_qwen_inference"),
            "banner": scenario_c.get("banner"),
            "decision": (scenario_c.get("outcome") or {}).get("decision"),
            "calibrated_probability": (
                scenario_c.get("outcome") or {}
            ).get("calibrated_probability"),
            "lambda_value": (scenario_c.get("outcome") or {}).get("lambda_value"),
            "evidence_file": "scenario_C_abstain.json",
        },
        "artifacts": {
            "monitoring_events_path": str(out_dir / "monitoring_events.jsonl"),
            "monitoring_event_count": len(monitoring_events),
            "audit_path": str(audit_path),
            "audit_event_count": len(audit_events),
            "execution_isolation": "process",
            "runtime_info_path": str(out_dir / "runtime_info.json"),
            "qwen_smoke_test_path": str(out_dir / "qwen_smoke_test.json"),
            "live_inference_evidence_path": str(
                out_dir / "live_inference_evidence.json"
            ),
            "feature_validation_path": str(out_dir / "feature_validation.json"),
            "riskgate_decision_path": str(out_dir / "riskgate_decision.json"),
            "execution_audit_path": str(out_dir / "execution_audit.json"),
            "scenario_a_path": str(a_path),
            "scenario_b_path": str(b_path),
            "scenario_c_path": str(out_dir / "scenario_C_abstain.json"),
            "run_summary_path": str(out_dir / "run_summary.json"),
            "status_path": str(out_dir / "status.json"),
        },
        "claims": {
            "live_qwen_generation_ran": bool(live_generation_ran),
            "live_feature_extraction_ran": bool(live_feature_extraction_ran),
            "frozen_riskgate_ran": bool(frozen_riskgate_ran),
            "controlled_execution_attempted": bool(execution_a_attempted),
            "scenario_a_tool_executed": bool(scenario_a_tool_executed),
            "scenario_b_is_manual_security_test": True,
            "scenario_b_live_qwen_inference": False,
            "scenario_b_unknown_tool_rejected": bool(
                b_rejection.get("unknown_tool_rejected")
            ),
            "scenario_b_invalid_arguments_rejected": bool(
                b_rejection.get("invalid_arguments_rejected")
            ),
            "scenario_b_anything_executed": bool(b_rejection.get("anything_executed")),
            "scenario_c_is_live_abstain": scenario_c.get("mode")
            == "live_qwen_inference_abstain",
            "scenario_c_is_frozen_replay": scenario_c.get("mode")
            == "frozen_benchmark_replay",
        },
    }
    write_json(out_dir / "run_summary.json", summary)
    write_json(
        out_dir / "status.json",
        {
            "status": run_status,
            "live_inference_executed": bool(live_generation_ran),
            "end_to_end_live_status": end_to_end_live_status,
            "no_fabricated_outputs": True,
            "completed_at_utc": summary["completed_at_utc"],
            "model": summary["model"],
            "scenario_c_mode": scenario_c.get("mode"),
            "scenario_b_mode": b_record.get("mode"),
            "summary_path": str(out_dir / "run_summary.json"),
            "evidence_files": [
                "runtime_info.json",
                "qwen_smoke_test.json",
                "live_inference_evidence.json",
                "feature_validation.json",
                "riskgate_decision.json",
                "execution_audit.json",
                "scenario_A_valid_execution.json",
                "scenario_B_unknown_tool_rejection.json",
                "scenario_C_abstain.json",
                "run_summary.json",
                "monitoring_events.jsonl",
                "audit.jsonl",
            ],
        },
    )
    return summary


__all__ = [
    "ADD_NUMBERS_TOOL",
    "DEMO_ALLOWLIST",
    "DemoScenario",
    "FROZEN_ABSTAIN_RECORD_ID",
    "FROZEN_REPLAY_LABEL",
    "GENERATION_SEED",
    "MAX_NEW_TOKENS",
    "PINNED_MODEL_ID",
    "PINNED_MODEL_REVISION",
    "RETRY_MAX_NEW_TOKENS",
    "REPETITION_PENALTY",
    "SECURITY_TEST_LABEL",
    "UNREGISTERED_LOOKUP_TOOL",
    "build_adapter",
    "build_demo_executor",
    "build_execution_audit",
    "build_feature_validation",
    "build_live_inference_evidence",
    "build_qwen_smoke_test",
    "build_riskgate_decision",
    "collect_runtime_info",
    "default_execution_policy",
    "environment_status",
    "prepare_output_dir",
    "run_all_live_demo",
    "run_frozen_abstain_replay",
    "run_live_scenario",
    "run_security_test_scenario_b",
    "scenario_a",
    "scenario_b",
    "write_json",
]
