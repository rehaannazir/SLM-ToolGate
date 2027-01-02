"""Streamlit-independent Live Playground orchestration and metadata helpers.

The Live Playground page is a presentation shell over the existing production
pipeline: pinned local Qwen adapter -> V5.2 parser -> fail-closed 18-feature
extractor -> frozen LightGBM C / Platt / group-CRC RiskGate -> controlled
executor -> monitoring + JSONL audit. Nothing in this module changes ML
decisions, model artifacts, thresholds, or the frozen benchmark evidence.

Every stage status and duration comes from an operation that actually ran (or
was explicitly skipped because an upstream stage failed/blocked). Test adapters
must set ``test_adapter = True`` so their output is labelled as a test path and
never mistaken for live Qwen inference.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..adapters.base import GenerationRequest, GenerationResult
from ..execution import (
    ControlledExecutor,
    ExecutionPolicy,
    JsonlAuditLog,
    builtin_safe_tools,
    validate_arguments,
)
from ..features.embeddings import (
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    MiniLMEmbedder,
    is_minilm_cached,
)
from ..monitoring import MonitoringStore
from .live_demo import (
    FROZEN_ABSTAIN_RECORD_ID,
    FROZEN_REPLAY_LABEL,
    GENERATION_SEED,
    MAX_NEW_TOKENS,
    PINNED_MODEL_ID,
    PINNED_MODEL_REVISION,
    REPETITION_PENALTY,
    SECURITY_TEST_LABEL,
    build_adapter,
    default_execution_policy,
    run_frozen_abstain_replay,
    run_security_test_scenario_b,
)
from .production_inference import ProductionInferenceService
from .stage_events import (
    STAGE_ABSTAINED,
    STAGE_BLOCKED,
    STAGE_COMPLETED,
    STAGE_CRC_DECISION,
    STAGE_FAILED,
    STAGE_FEATURE_EXTRACTION,
    STAGE_INPUT_VALIDATION,
    STAGE_LIGHTGBM_PREDICTION,
    STAGE_MONITORING_AUDIT,
    STAGE_ORDER,
    STAGE_PASSED,
    STAGE_PLATT_CALIBRATION,
    STAGE_QWEN_GENERATION,
    STAGE_REJECTED,
    STAGE_RESPONSE_PARSING,
    STAGE_RUNNING,
    STAGE_SKIPPED,
    STAGE_TOOLGUARD_POLICY,
    STAGE_WORKER_EXECUTION,
    StageCallback,
    StageTracker,
    utc_now_iso,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAYGROUND_DIR = ROOT / "results" / "playground"

STATUS_SYSTEM_READY = "SYSTEM READY"
STATUS_MODEL_LOADING = "MODEL LOADING"
STATUS_GPU_UNAVAILABLE = "GPU UNAVAILABLE"
STATUS_MODEL_NOT_LOADED = "MODEL NOT LOADED"
STATUS_EXECUTION_DISABLED = "EXECUTION DISABLED"
STATUS_SYSTEM_ERROR = "SYSTEM ERROR"

CUDA_BLOCKED_HEADLINE = "LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE"
TEST_ADAPTER_NOTE = (
    "TEST ADAPTER — DETERMINISTIC TEST PATH (NOT LIVE QWEN INFERENCE)"
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a function-calling assistant. Use an available tool when it directly "
    "satisfies the user's request. Do not invent tool names or arguments."
)

GPU_MIN_COMPUTE_MAJOR = 7
GPU_MIN_VRAM_GB = 10.0


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Environment, paths, and metadata
# ---------------------------------------------------------------------------
def playground_output_dir() -> Path:
    override = os.environ.get("SLM_TOOLGATE_PLAYGROUND_DIR")
    return Path(override).expanduser() if override else DEFAULT_PLAYGROUND_DIR


def resolve_local_model_path() -> Optional[str]:
    """Resolve the pinned local Qwen snapshot directory if configured/present."""
    for key in ("SLM_TOOLGATE_QWEN_MODEL_DIR", "SLM_QWEN_LOCAL_DIR"):
        value = os.environ.get(key)
        if value:
            return str(Path(value).expanduser())
    default = Path("/content/qwen25_3b_pinned")
    if default.is_dir():
        return str(default)
    return None


def offered_tools(
    registry: Any = None,
    policy: Optional[ExecutionPolicy] = None,
) -> List[Dict[str, Any]]:
    """Build offered tool schemas from the actual registered safe tools/policy."""
    registry = registry or builtin_safe_tools()
    active_policy = policy or default_execution_policy()
    allowlist = set(active_policy.allowlist)
    tools: List[Dict[str, Any]] = []
    for spec in sorted(
        registry.describe(), key=lambda item: str(item.get("name", ""))
    ):
        name = str(spec.get("name"))
        if allowlist and name not in allowlist:
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(spec.get("description", "")),
                    "parameters": dict(spec.get("parameters") or {}),
                },
            }
        )
    return tools


def _disabled_execution_policy() -> ExecutionPolicy:
    base = default_execution_policy()
    return ExecutionPolicy(
        enabled=False,
        allowlist=base.allowlist,
        require_execute_decision=base.require_execute_decision,
        max_calls=base.max_calls,
        timeout_seconds=base.timeout_seconds,
        max_argument_bytes=base.max_argument_bytes,
        max_string_length=base.max_string_length,
        max_output_bytes=base.max_output_bytes,
        allow_requires_approval=base.allow_requires_approval,
    )


def playground_execution_policy(execution_enabled: bool) -> ExecutionPolicy:
    return default_execution_policy() if execution_enabled else _disabled_execution_policy()


def build_playground_executor(
    execution_enabled: bool,
    audit_path: Path,
) -> ControlledExecutor:
    return ControlledExecutor(
        builtin_safe_tools(),
        playground_execution_policy(execution_enabled),
        audit_log=JsonlAuditLog(Path(audit_path)),
    )


def playground_policy_summary(execution_enabled: bool = True) -> Dict[str, Any]:
    policy = playground_execution_policy(execution_enabled)
    registry = builtin_safe_tools()
    return {
        "enabled": bool(policy.enabled),
        "execution_enabled": bool(execution_enabled),
        "allowlist": list(policy.allowlist),
        "require_execute_decision": bool(policy.require_execute_decision),
        "max_calls": int(policy.max_calls),
        "timeout_seconds": float(policy.timeout_seconds),
        "max_argument_bytes": int(policy.max_argument_bytes),
        "max_string_length": int(policy.max_string_length),
        "max_output_bytes": int(policy.max_output_bytes),
        "allow_requires_approval": bool(policy.allow_requires_approval),
        "registered_tools": registry.names(),
        "registry_schemas": registry.describe(),
        "offered_tools": offered_tools(registry, policy),
        "isolation": "process",
        "isolation_note": (
            "Allowlisted top-level pure handlers run in a fresh killable worker "
            "subprocess with bounded timeout/output; this is process isolation, "
            "not a full OS sandbox. Generated Python/shell is never executed."
        ),
        "shipped_runtime_profiles_note": (
            "Shipped configs/runtime_profiles.yaml profiles remain execution-disabled "
            "unless explicitly opted in; the Playground policy is built explicitly "
            "from default_execution_policy() and never changes the shipped profiles."
        ),
    }


def registry_metadata() -> Dict[str, Any]:
    try:
        from ..registry.model_registry import (
            FROZEN_RELEASE_ID,
            load_registry,
            verify_registry,
        )

        registry = load_registry()
        entry = next(
            (
                item
                for item in registry.get("entries", [])
                if item.get("release_id") == FROZEN_RELEASE_ID
            ),
            None,
        )
        verification = verify_registry()
        return {
            "ok": bool(verification.get("ok")),
            "release_id": FROZEN_RELEASE_ID,
            "entry": entry,
            "verification": verification,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": _error_text(exc)}


def frozen_gate_metadata() -> Dict[str, Any]:
    """Read-only frozen gate/model/registry metadata (no policy changes)."""
    try:
        from gate.gate_config import (
            FEATURE_BOUNDS,
            verify_gate_frozen_inputs,
        )
        from .inference_service import get_risk_gate, model_information
    except Exception as exc:
        return {"ok": False, "error": _error_text(exc)}
    try:
        gate = get_risk_gate()
        config = gate.config
        info = model_information()
        verified = verify_gate_frozen_inputs()
    except Exception as exc:
        return {"ok": False, "error": _error_text(exc)}
    feature_names = list(config.feature_names)
    bounds = {
        name: dict(FEATURE_BOUNDS.get(name) or {}) for name in feature_names
    }
    return {
        "ok": True,
        "policy": str(config.policy),
        "alpha": float(config.alpha),
        "lambda_value": float(config.lambda_value),
        "loss_unit": str(getattr(config, "loss_unit", "")),
        "rule": str(getattr(config, "rule", "")),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "feature_bounds": bounds,
        "approved_missing_features": list(getattr(config, "approved_missing_features", [])),
        "model_sha256": str(config.model_sha256),
        "calibrator_sha256": str(config.calibrator_sha256),
        "crc_results_sha256": verified.get("crc_results_sha256"),
        "dataset_sha256": verified.get("dataset_sha256"),
        "split_sha256": verified.get("split_sha256"),
        "model_path": info.get("model_path"),
        "calibrator_path": info.get("calibrator_path"),
        "model_artifact_name": "LightGBM Configuration C",
        "calibrator_artifact_name": "StablePlattCalibrator (frozen selected_calibrator)",
        "registry": registry_metadata(),
        "notes": [
            "Alpha and lambda are separate frozen CRC policy parameters.",
            "CRC bounds expected group-level loss under exchangeability; it is not "
            "a per-call safety guarantee.",
        ],
    }


def pinned_model_metadata() -> Dict[str, Any]:
    return {
        "qwen": {
            "model_id": PINNED_MODEL_ID,
            "model_revision": PINNED_MODEL_REVISION,
            "device": "cuda",
            "dtype": "float16",
            "quantization": "none",
            "local_files_only": True,
            "device_map": "auto",
            "require_cuda": True,
        },
        "minilm": {
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
            "local_files_only": True,
        },
        "generation": {
            "seed": GENERATION_SEED,
            "do_sample": False,
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
    }


def playground_metadata() -> Dict[str, Any]:
    return {
        "pinned": pinned_model_metadata(),
        "frozen_gate": frozen_gate_metadata(),
        "policy": playground_policy_summary(True),
        "scenario_b_label": SECURITY_TEST_LABEL,
        "scenario_c_label": FROZEN_REPLAY_LABEL,
        "test_adapter_note": TEST_ADAPTER_NOTE,
    }


# ---------------------------------------------------------------------------
# Environment probe and runtime banner
# ---------------------------------------------------------------------------
def probe_playground_environment(
    *,
    local_model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Honest read-only runtime probe; never loads Qwen weights or fabricates output."""
    checks: Dict[str, Any] = {}
    blockers: List[str] = []
    fatal_errors: List[str] = []
    cuda_unavailable = False
    gpu_compatible: Optional[bool] = None

    try:
        import torch
    except Exception as exc:
        detail = _error_text(exc)
        checks["torch"] = {"ok": False, "detail": detail}
        fatal_errors.append(f"PyTorch unavailable: {detail}")
        blockers.append(f"PyTorch unavailable: {detail}")
    else:
        cuda_available = bool(torch.cuda.is_available())
        checks["torch"] = {
            "ok": True,
            "version": getattr(torch, "__version__", "unknown"),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "cuda_available": cuda_available,
        }
        if not cuda_available:
            cuda_unavailable = True
            detail = (
                "CUDA GPU is unavailable; the pinned live runtime requires FP16 on "
                "CUDA and refuses to fall back to CPU"
            )
            checks["gpu"] = {
                "ok": False,
                "compatible": False,
                "detail": detail,
                "requirements": {
                    "min_compute_capability_major": GPU_MIN_COMPUTE_MAJOR,
                    "min_total_vram_gb": GPU_MIN_VRAM_GB,
                },
            }
            blockers.append(detail)
        else:
            try:
                props = torch.cuda.get_device_properties(0)
                total_vram_gb = round(float(props.total_memory) / (1024**3), 2)
                compute_capability = f"{props.major}.{props.minor}"
                compatible = bool(
                    int(props.major) >= GPU_MIN_COMPUTE_MAJOR
                    and total_vram_gb >= GPU_MIN_VRAM_GB
                )
                gpu_compatible = compatible
                checks["gpu"] = {
                    "ok": compatible,
                    "name": getattr(props, "name", "unknown"),
                    "total_vram_gb": total_vram_gb,
                    "compute_capability": compute_capability,
                    "compatible": compatible,
                    "requirements": {
                        "min_compute_capability_major": GPU_MIN_COMPUTE_MAJOR,
                        "min_total_vram_gb": GPU_MIN_VRAM_GB,
                    },
                }
                if not compatible:
                    cuda_unavailable = True
                    detail = (
                        f"GPU {getattr(props, 'name', 'unknown')} is incompatible with "
                        f"the pinned runtime (compute capability {compute_capability}, "
                        f"{total_vram_gb} GB VRAM; require major >= "
                        f"{GPU_MIN_COMPUTE_MAJOR} and >= {GPU_MIN_VRAM_GB} GB)"
                    )
                    checks["gpu"]["detail"] = detail
                    blockers.append(detail)
            except Exception as exc:
                cuda_unavailable = True
                gpu_compatible = False
                detail = f"GPU inspection failed: {_error_text(exc)}"
                checks["gpu"] = {
                    "ok": False,
                    "compatible": False,
                    "detail": detail,
                }
                blockers.append(detail)

    try:
        import transformers
    except Exception as exc:
        detail = _error_text(exc)
        checks["transformers"] = {"ok": False, "detail": detail}
        fatal_errors.append(f"transformers unavailable: {detail}")
        blockers.append(f"transformers unavailable: {detail}")
    else:
        checks["transformers"] = {
            "ok": True,
            "version": getattr(transformers, "__version__", "unknown"),
        }

    # The launcher passes the pinned local snapshot through
    # SLM_TOOLGATE_QWEN_MODEL_DIR. Resolve it here too so the Streamlit page's
    # cached probe inspects the same local directory as the cached runtime
    # instead of looking only in the default Hugging Face cache.
    resolved_model_path = (
        str(Path(local_model_path).expanduser())
        if local_model_path
        else resolve_local_model_path()
    )
    qwen_available = False
    try:
        adapter = build_adapter(local_model_path=resolved_model_path)
        availability = adapter.availability()
        qwen_available = bool(availability.get("available"))
    except Exception as exc:
        availability = {"available": False, "reason": _error_text(exc)}
        qwen_available = False
    checks["qwen"] = {
        "ok": qwen_available,
        "model_id": PINNED_MODEL_ID,
        "model_revision": PINNED_MODEL_REVISION,
        "device": "cuda",
        "dtype": "float16",
        "quantization": "none",
        "availability": availability,
    }
    if not qwen_available:
        detail = str(availability.get("reason") or "Pinned Qwen local weights unavailable")
        blockers.append(detail)

    try:
        minilm_available = bool(is_minilm_cached())
    except Exception as exc:
        minilm_available = False
        checks["minilm"] = {
            "ok": False,
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
            "detail": _error_text(exc),
        }
    else:
        checks["minilm"] = {
            "ok": minilm_available,
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
        }
    if not minilm_available:
        blockers.append(
            f"Pinned {EMBEDDING_MODEL_ID}@{EMBEDDING_MODEL_REVISION} is not cached locally"
        )

    try:
        gate_meta = frozen_gate_metadata()
    except Exception as exc:  # pragma: no cover - defensive
        gate_meta = {"ok": False, "error": _error_text(exc)}
    gate_ok = bool(gate_meta.get("ok"))
    checks["frozen_gate"] = {
        "ok": gate_ok,
        "policy": gate_meta.get("policy"),
        "alpha": gate_meta.get("alpha"),
        "lambda_value": gate_meta.get("lambda_value"),
        "model_sha256": gate_meta.get("model_sha256"),
        "calibrator_sha256": gate_meta.get("calibrator_sha256"),
        "crc_results_sha256": gate_meta.get("crc_results_sha256"),
        "error": gate_meta.get("error"),
    }
    if not gate_ok:
        detail = str(gate_meta.get("error") or "Frozen gate verification failed")
        fatal_errors.append(f"Frozen gate verification failed: {detail}")
        blockers.append(f"Frozen gate verification failed: {detail}")

    return {
        "checked_at_utc": utc_now_iso(),
        "checks": checks,
        "blockers": blockers,
        "fatal_errors": fatal_errors,
        "cuda_unavailable": bool(cuda_unavailable),
        "gpu_compatible": gpu_compatible,
        "qwen_available": qwen_available,
        "minilm_available": minilm_available,
        "environment_ready": bool(not blockers and not fatal_errors),
        "note": (
            "This probe performs no Qwen generation and loads no Qwen weights. "
            "It checks the actual torch/CUDA/GPU compatibility, pinned local Qwen "
            "weights, pinned MiniLM cache, and frozen gate integrity."
        ),
    }


def runtime_banner(
    runtime: Optional["PlaygroundRuntime"],
    probe: Optional[Mapping[str, Any]] = None,
    *,
    execution_enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """Map actual runtime/probe state to one honest banner status."""
    test_adapter = bool(getattr(runtime, "test_adapter", False)) if runtime else False
    if execution_enabled is None:
        execution_enabled = (
            bool(getattr(runtime, "execution_enabled", False)) if runtime else False
        )
    load_error = getattr(runtime, "load_error", None) if runtime else None
    is_loading = bool(getattr(runtime, "is_loading", False)) if runtime else False
    loaded = bool(getattr(runtime, "loaded", False)) if runtime else False

    base: Dict[str, Any] = {
        "checked_at_utc": utc_now_iso(),
        "execution_enabled": bool(execution_enabled),
        "test_adapter": test_adapter,
        "model_loaded": loaded,
        "test_adapter_note": TEST_ADAPTER_NOTE,
    }

    if test_adapter:
        if not loaded:
            status = STATUS_MODEL_NOT_LOADED
            tone = "warn"
            detail = "Deterministic test adapter is not ready."
        elif execution_enabled:
            status = STATUS_SYSTEM_READY
            tone = "execute"
            detail = (
                f"{TEST_ADAPTER_NOTE}: deterministic adapter prepared in tests; "
                "no Qwen generation or GPU inference is implied."
            )
        else:
            status = STATUS_EXECUTION_DISABLED
            tone = "warn"
            detail = (
                f"{TEST_ADAPTER_NOTE}: deterministic adapter ready; explicit "
                "allowlisted execution policy is disabled."
            )
        return {
            **base,
            "status": status,
            "tone": tone,
            "headline": status,
            "detail": detail,
            "blockers": [],
            "environment_ready": True,
            "can_load": False,
            "can_run": bool(loaded),
            "blocked": not loaded,
            "checks": {},
        }

    probe = dict(
        probe
        or probe_playground_environment(
            local_model_path=getattr(runtime, "local_model_path", None) if runtime else None
        )
    )
    checks = dict(probe.get("checks") or {})
    blockers = list(probe.get("blockers") or [])
    fatal_errors = list(probe.get("fatal_errors") or [])
    cuda_unavailable = bool(probe.get("cuda_unavailable")) or (
        probe.get("gpu_compatible") is False
    )
    environment_ready = bool(probe.get("environment_ready"))

    if load_error:
        blockers = [str(load_error)] + [b for b in blockers if str(b) != str(load_error)]

    if fatal_errors:
        status = STATUS_SYSTEM_ERROR
        tone = "fail"
        headline = STATUS_SYSTEM_ERROR
        detail = "; ".join(str(item) for item in fatal_errors)
        blocked = True
        can_load = False
    elif cuda_unavailable:
        status = STATUS_GPU_UNAVAILABLE
        tone = "fail"
        headline = CUDA_BLOCKED_HEADLINE
        detail = "; ".join(str(item) for item in blockers) or (
            "CUDA GPU is unavailable; CPU fallback is refused."
        )
        blocked = True
        can_load = False
    elif load_error:
        status = STATUS_SYSTEM_ERROR
        tone = "fail"
        headline = STATUS_SYSTEM_ERROR
        detail = f"Model/runtime load failed: {load_error}"
        blocked = True
        can_load = False
    elif not environment_ready:
        status = STATUS_MODEL_NOT_LOADED
        tone = "warn"
        headline = STATUS_MODEL_NOT_LOADED
        detail = "; ".join(str(item) for item in blockers) or (
            "Pinned model/runtime requirements are not satisfied."
        )
        blocked = True
        can_load = False
    elif is_loading:
        status = STATUS_MODEL_LOADING
        tone = "info"
        headline = STATUS_MODEL_LOADING
        detail = "Loading pinned Qwen/Qwen2.5-3B-Instruct FP16 on CUDA…"
        blocked = True
        can_load = False
    elif not loaded or runtime is None:
        status = STATUS_MODEL_NOT_LOADED
        tone = "warn"
        headline = STATUS_MODEL_NOT_LOADED
        detail = (
            "Runtime checks passed (CUDA GPU, pinned Qwen weights, pinned MiniLM, "
            "frozen gate). The pinned Qwen model is not loaded yet."
        )
        blocked = True
        can_load = True
    elif not execution_enabled:
        status = STATUS_EXECUTION_DISABLED
        tone = "warn"
        headline = STATUS_EXECUTION_DISABLED
        detail = (
            "Pinned Qwen is loaded and the frozen gate is ready; explicit "
            "allowlisted tool execution is disabled in this session."
        )
        blocked = False
        can_load = False
    else:
        status = STATUS_SYSTEM_READY
        tone = "execute"
        headline = STATUS_SYSTEM_READY
        detail = (
            "Pinned Qwen is loaded on CUDA FP16; pinned MiniLM and frozen gate "
            "integrity are verified; explicit allowlisted execution is enabled."
        )
        blocked = False
        can_load = False

    can_run = bool(
        loaded
        and runtime is not None
        and not is_loading
        and status in {STATUS_SYSTEM_READY, STATUS_EXECUTION_DISABLED}
    )
    return {
        **base,
        "status": status,
        "tone": tone,
        "headline": headline,
        "detail": detail,
        "blockers": blockers,
        "environment_ready": environment_ready,
        "can_load": bool(can_load and environment_ready),
        "can_run": can_run,
        "blocked": bool(blocked),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Runtime singleton / loading
# ---------------------------------------------------------------------------
@dataclass
class PlaygroundRuntime:
    adapter: Any
    service: ProductionInferenceService
    local_model_path: Optional[str]
    audit_path: Path
    monitoring_path: Path
    output_dir: Path
    execution_enabled: bool = True
    test_adapter: bool = False
    test_adapter_label: Optional[str] = None
    is_loading: bool = False
    load_error: Optional[str] = None
    loaded_at_utc: Optional[str] = None
    load_duration_ms: Optional[float] = None
    _loaded: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def loaded(self) -> bool:
        if self._loaded:
            return True
        return bool(getattr(self.adapter, "_loaded", False))

    def runtime_info(self) -> Dict[str, Any]:
        adapter = self.adapter
        return {
            "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
            "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
            "device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
            "local_model_path": self.local_model_path,
            "execution_enabled": bool(self.execution_enabled),
            "test_adapter": bool(self.test_adapter),
            "test_adapter_label": self.test_adapter_label,
            "loaded": bool(self.loaded),
            "loaded_at_utc": self.loaded_at_utc,
            "load_duration_ms": self.load_duration_ms,
            "load_error": self.load_error,
        }


def build_playground_runtime(
    *,
    local_model_path: Optional[str] = None,
    execution_enabled: bool = True,
    output_dir: Optional[Path] = None,
    embedder: Any = None,
    test_adapter: Any = None,
    test_adapter_label: str = "DeterministicTestAdapter",
) -> PlaygroundRuntime:
    """Create the single Playground runtime (adapter + production service)."""
    out_dir = Path(output_dir) if output_dir is not None else playground_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    monitoring_path = out_dir / "monitoring_events.jsonl"
    audit_path = out_dir / "audit.jsonl"
    resolved_model_path = (
        str(Path(local_model_path).expanduser())
        if local_model_path
        else resolve_local_model_path()
    )
    is_test = test_adapter is not None
    if is_test:
        adapter = test_adapter
    else:
        adapter = build_adapter(local_model_path=resolved_model_path)
    service = ProductionInferenceService(
        embedder=embedder if embedder is not None else MiniLMEmbedder(),
        monitoring_store=MonitoringStore(monitoring_path),
        verify_integrity=True,
    )
    runtime = PlaygroundRuntime(
        adapter=adapter,
        service=service,
        local_model_path=resolved_model_path,
        audit_path=audit_path,
        monitoring_path=monitoring_path,
        output_dir=out_dir,
        execution_enabled=bool(execution_enabled),
        test_adapter=is_test,
        test_adapter_label=test_adapter_label if is_test else None,
        _loaded=is_test,
    )
    if is_test:
        runtime.loaded_at_utc = utc_now_iso()
    return runtime


def load_playground_runtime(runtime: PlaygroundRuntime) -> PlaygroundRuntime:
    """Explicitly load the pinned Qwen adapter (fail-closed; no CPU fallback)."""
    if runtime.loaded:
        return runtime
    if runtime.test_adapter:
        runtime._loaded = True
        runtime.loaded_at_utc = runtime.loaded_at_utc or utc_now_iso()
        return runtime
    with runtime.lock:
        if runtime.loaded:
            return runtime
        runtime.is_loading = True
        runtime.load_error = None
        started = time.perf_counter()
        try:
            runtime.adapter.load()
        except Exception as exc:
            runtime.load_error = _error_text(exc)
            raise
        else:
            runtime._loaded = True
            runtime.loaded_at_utc = utc_now_iso()
            runtime.load_duration_ms = round(
                (time.perf_counter() - started) * 1000.0, 4
            )
        finally:
            runtime.is_loading = False
    return runtime


# ---------------------------------------------------------------------------
# Feature and risk payload helpers
# ---------------------------------------------------------------------------
def _is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def feature_rows_from_outcome(
    outcome: Mapping[str, Any],
    *,
    gate_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Per-feature validation table (value/status/completeness/bounds)."""
    meta = dict(gate_meta or frozen_gate_metadata())
    feature_names = list(meta.get("feature_names") or [])
    bounds_map = dict(meta.get("feature_bounds") or {})
    features = dict(outcome.get("features") or {})
    statuses = dict(outcome.get("extraction_status") or {})
    missing_imputed = set(outcome.get("missing_imputed_features") or [])
    rows: List[Dict[str, Any]] = []
    for name in feature_names:
        value = features.get(name)
        status = statuses.get(name)
        present = _is_present(value)
        bounds = dict(bounds_map.get(name) or {})
        bounds_valid: Optional[bool] = None
        out_of_range = False
        if present and isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            low = bounds.get("min")
            high = bounds.get("max")
            if low is not None and numeric < float(low):
                bounds_valid = False
            elif high is not None and numeric > float(high):
                bounds_valid = False
            else:
                bounds_valid = True
            out_of_range = bounds_valid is False
        status_complete = status == "COMPLETE"
        rows.append(
            {
                "feature": name,
                "value": value,
                "extraction_status": status,
                "extraction_status_complete": status_complete,
                # A feature is complete only when its verification status is
                # COMPLETE and an actual numeric value is present; a COMPLETE
                # status with an absent value must not render as complete.
                "complete": bool(status_complete and present),
                "present": bool(present),
                "bounds": bounds,
                "bounds_valid": bounds_valid,
                "out_of_range": bool(out_of_range),
                "missing_imputed": name in missing_imputed,
            }
        )
    all_complete = bool(rows) and all(row["complete"] for row in rows)
    all_present = bool(rows) and all(row["present"] for row in rows)
    all_statuses_complete = bool(rows) and all(
        row["extraction_status_complete"] for row in rows
    )
    out_of_range_features = [row["feature"] for row in rows if row["out_of_range"]]
    return {
        "expected_feature_count": len(feature_names),
        "feature_count": len(rows),
        "all_features_complete": all_complete,
        "all_statuses_complete": all_statuses_complete,
        "all_features_present": all_present,
        "out_of_range_features": out_of_range_features,
        "all_present_values_within_bounds": not out_of_range_features,
        "missing_imputed_features": sorted(missing_imputed),
        "rejected_features": list(outcome.get("rejected_features") or []),
        "feature_source": outcome.get("feature_source"),
        "outcome_status": outcome.get("status"),
        "decision": outcome.get("decision"),
        "error": outcome.get("error"),
        "warnings": list(outcome.get("extraction_warnings") or []),
        "rows": rows,
    }


def riskgate_payload_from_outcome(
    outcome: Mapping[str, Any],
    *,
    gate_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    meta = dict(gate_meta or frozen_gate_metadata())
    calibrated = outcome.get("calibrated_probability")
    lambda_value = outcome.get("lambda_value")
    comparison = None
    if calibrated is not None and lambda_value is not None:
        comparison = {
            "calibrated_probability": float(calibrated),
            "lambda_value": float(lambda_value),
            "execute_condition_satisfied": bool(
                float(calibrated) <= float(lambda_value)
            ),
            "relation": "≤" if float(calibrated) <= float(lambda_value) else ">",
        }
    return {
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
        "frozen_gate": {
            "policy": meta.get("policy"),
            "alpha": meta.get("alpha"),
            "lambda_value": meta.get("lambda_value"),
            "model_sha256": meta.get("model_sha256"),
            "calibrator_sha256": meta.get("calibrator_sha256"),
            "crc_results_sha256": meta.get("crc_results_sha256"),
            "model_artifact_name": meta.get("model_artifact_name"),
            "calibrator_artifact_name": meta.get("calibrator_artifact_name"),
            "model_path": meta.get("model_path"),
            "calibrator_path": meta.get("calibrator_path"),
            "registry": meta.get("registry"),
        },
        "explanation": (
            "CRC calibrates the decision rule: EXECUTE iff calibrated p_fail ≤ "
            "frozen lambda. Alpha and lambda are separate frozen policy values; "
            "CRC controls expected bounded group loss under exchangeability, "
            "not a per-call safety guarantee."
        ),
    }


def _rejected_call_summary(call_results: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "index": item.get("index"),
            "tool_name": item.get("tool_name"),
            "status": item.get("status"),
            "error": item.get("error"),
        }
        for item in call_results
        if item.get("status") in {"REJECTED", "TIMEOUT", "ERROR"}
    ]


def toolguard_payload(
    *,
    policy: Mapping[str, Any],
    execution: Mapping[str, Any],
    parsed_calls: Sequence[Mapping[str, Any]],
    decision_input: Optional[str],
    outcome_status: Optional[str],
    auth_required: bool,
    registry: Any = None,
) -> Dict[str, Any]:
    registry = registry or builtin_safe_tools()
    registry_schemas = {
        str(item.get("name")): item
        for item in policy.get("registry_schemas") or []
        if isinstance(item, Mapping)
    }
    allowlist = set(policy.get("allowlist") or [])
    registered_tools = set(policy.get("registered_tools") or [])
    call_checks: List[Dict[str, Any]] = []
    for index, call in enumerate(parsed_calls):
        name = str(call.get("name", ""))
        arguments = call.get("arguments", {})
        schema = registry_schemas.get(name)
        if not isinstance(arguments, Mapping):
            arg_errors = ["arguments must be a JSON object"]
        elif schema is None:
            arg_errors = ["tool schema not registered"]
        else:
            arg_errors = validate_arguments(
                arguments,
                schema.get("parameters", {}),
                max_string_length=int(policy.get("max_string_length", 4096)),
            )
        call_checks.append(
            {
                "index": index,
                "tool_name": name,
                "arguments": (
                    dict(arguments) if isinstance(arguments, Mapping) else arguments
                ),
                "registered_tool": name in registered_tools,
                "in_allowlist": name in allowlist,
                "schema_available": schema is not None,
                "argument_errors": arg_errors,
                "arguments_valid": not arg_errors,
                "requires_approval": bool(schema and schema.get("requires_approval")),
            }
        )
    call_results = list(execution.get("call_results") or [])
    reached_worker = [
        item
        for item in call_results
        if item.get("status") in {"EXECUTED", "TIMEOUT", "ERROR"}
    ]
    rejected_calls = [item for item in call_results if item.get("status") == "REJECTED"]
    failed_worker_calls = [
        item for item in call_results if item.get("status") in {"TIMEOUT", "ERROR"}
    ]
    executed_calls = [item for item in call_results if item.get("status") == "EXECUTED"]
    worker_details = []
    for position, item in enumerate(reached_worker):
        call_index = item.get("index")
        if call_index is None:
            call_index = position
        parsed_call: Mapping[str, Any] = {}
        if (
            isinstance(call_index, int)
            and 0 <= call_index < len(parsed_calls)
            and isinstance(parsed_calls[call_index], Mapping)
        ):
            parsed_call = parsed_calls[call_index]
        tool_name = str(item.get("tool_name") or "")
        spec = registry.get(tool_name)
        handler_target = None
        handler_module = None
        handler_qualname = None
        if spec is not None:
            handler = getattr(spec, "handler", None)
            if handler is not None:
                handler_module = getattr(handler, "__module__", None)
                handler_qualname = getattr(handler, "__qualname__", None)
                if handler_module and handler_qualname:
                    handler_target = f"{handler_module}.{handler_qualname}"
        error_text = str(item.get("error") or "")
        status_text = str(item.get("status") or "")
        return_code = 0 if status_text == "EXECUTED" else None
        if error_text.startswith("worker_exit_"):
            suffix = error_text.split("worker_exit_", 1)[1]
            code_text = suffix.split(":", 1)[0].strip()
            try:
                return_code = int(code_text)
            except ValueError:
                return_code = None
        worker_details.append(
            {
                "index": call_index,
                "tool_name": item.get("tool_name"),
                "handler": handler_target,
                "handler_module": handler_module,
                "handler_qualname": handler_qualname,
                "arguments": parsed_call.get("arguments", {}),
                "isolation": "process",
                "status": item.get("status"),
                "duration_ms": item.get("duration_ms"),
                "output": item.get("output"),
                "error": item.get("error"),
                "return_code": return_code,
                "timeout": item.get("status") == "TIMEOUT",
            }
        )
    final_status = execution.get("status") or "NOT_RUN"
    return {
        "authorization": {
            "api_key_required": bool(auth_required),
            "authenticated": not bool(auth_required),
            "note": (
                "local_demo profile requires no API key; credentials are never "
                "displayed or stored by the Playground."
            ),
        },
        "registered_tools": list(policy.get("registered_tools") or []),
        "allowlist": list(policy.get("allowlist") or []),
        "registry_schemas": policy.get("registry_schemas") or [],
        "call_checks": call_checks,
        "decision_input": decision_input,
        "upstream_outcome_status": outcome_status,
        "policy": {
            key: policy.get(key)
            for key in (
                "enabled",
                "require_execute_decision",
                "max_calls",
                "timeout_seconds",
                "max_argument_bytes",
                "max_string_length",
                "max_output_bytes",
                "allow_requires_approval",
            )
        },
        "worker_config": {
            "isolation": policy.get("isolation", "process"),
            "isolation_note": policy.get("isolation_note"),
            "timeout_seconds": policy.get("timeout_seconds"),
            "max_output_bytes": policy.get("max_output_bytes"),
            "return_codes_note": (
                "Failed worker return codes are reported as worker_exit_<code> in "
                "the call error field."
            ),
        },
        "final_status": final_status,
        "final_reason": execution.get("reason"),
        "call_results": call_results,
        "rejected_calls": rejected_calls,
        "failed_worker_calls": failed_worker_calls,
        "executed_calls": executed_calls,
        "worker_launched": bool(reached_worker),
        "worker_details": worker_details,
        "rejection_summary": _rejected_call_summary(call_results),
        "total_duration_ms": execution.get("total_duration_ms"),
    }


def rejection_or_policy_block(
    execution: Mapping[str, Any],
    rejected_calls: Sequence[Mapping[str, Any]],
) -> bool:
    return bool(rejected_calls) or execution.get("status") == "REJECTED"


def build_final_report(run: Mapping[str, Any]) -> Dict[str, Any]:
    outcome = dict(run.get("outcome") or {})
    generation = dict(run.get("generation") or {})
    parse = dict(run.get("parse") or {})
    execution = dict(run.get("execution") or {})
    toolguard = dict(run.get("toolguard") or {})
    feature_validation = dict(run.get("feature_validation") or {})
    riskgate = dict(run.get("riskgate") or {})
    parsed_calls = list(parse.get("parsed_calls") or generation.get("parsed_calls") or [])
    call_results = list(execution.get("call_results") or [])
    worker_statuses = {"EXECUTED", "TIMEOUT", "ERROR"}
    reached_worker = [
        item for item in call_results if item.get("status") in worker_statuses
    ]
    rejected_calls = [item for item in call_results if item.get("status") == "REJECTED"]
    failed_worker = [
        item
        for item in reached_worker
        if item.get("status") in {"TIMEOUT", "ERROR"}
    ]
    executed_calls = [item for item in reached_worker if item.get("status") == "EXECUTED"]
    error = run.get("error")
    outcome_status = outcome.get("status")
    decision = outcome.get("decision")
    execution_status = execution.get("status")
    execution_reason = execution.get("reason")

    if error:
        overall_status = f"PIPELINE ERROR — {error}"
        overall_tone = "fail"
    elif outcome_status != "COMPLETE":
        detail = outcome.get("error") or execution_reason or error or "upstream blocked"
        overall_status = f"BLOCKED (fail-closed) — {detail}"
        overall_tone = "fail"
    elif decision == "ABSTAIN":
        if not parsed_calls:
            overall_status = (
                "ABSTAINED — no parsed tool call; frozen RiskGate returned ABSTAIN"
            )
        else:
            overall_status = (
                "ABSTAINED — frozen RiskGate returned ABSTAIN; no tool call executed"
            )
        overall_tone = "abstain"
    elif decision == "EXECUTE" and execution_status == "EXECUTED" and executed_calls:
        overall_status = (
            "EXECUTED — frozen RiskGate allowed and the ToolGuard worker returned output"
        )
        overall_tone = "execute"
    elif decision == "EXECUTE" and rejection_or_policy_block(execution, rejected_calls):
        detail = execution_reason or "policy/validation rejection"
        if rejected_calls:
            detail = (
                f"{detail} ({len(rejected_calls)} call(s) rejected: "
                + ", ".join(
                    f"{item.get('tool_name') or 'call'}={item.get('error')}"
                    for item in rejected_calls
                )
                + ")"
            )
        overall_status = f"TOOLGUARD REJECTED — {detail}"
        overall_tone = "fail"
    elif decision == "EXECUTE" and failed_worker:
        overall_status = (
            "WORKER FAILED/TIMEOUT — "
            + ", ".join(
                f"{item.get('tool_name')}={item.get('error') or item.get('status')}"
                for item in failed_worker
            )
        )
        overall_tone = "fail"
    elif decision == "EXECUTE" and execution_status in {"PARTIAL"}:
        overall_status = f"PARTIAL — {execution_reason or 'mixed execution results'}"
        overall_tone = "warn"
    elif decision == "EXECUTE":
        overall_status = (
            f"NOT EXECUTED — ToolGuard final status {execution_status or 'NOT_RUN'}"
            f" ({execution_reason or 'see execution details'})"
        )
        overall_tone = "warn"
    else:
        overall_status = "COMPLETED — no tool call executed"
        overall_tone = "neutral"

    if not parsed_calls:
        model_summary = "Model response produced no parsed tool call."
    else:
        model_summary = "Model predicted tool call(s): " + ", ".join(
            f"{call.get('name')}({json.dumps(call.get('arguments', {}), ensure_ascii=False)})"
            for call in parsed_calls
        )

    return {
        "overall_status": overall_status,
        "overall_tone": overall_tone,
        "model_prediction": {
            "summary": model_summary,
            "parsed_call_count": len(parsed_calls),
            "parsed_calls": parsed_calls,
            "raw_response_present": bool(generation.get("raw_response")),
            "model_id": generation.get("model_id"),
            "model_revision": generation.get("model_revision"),
            "test_adapter": bool(run.get("test_adapter")),
        },
        "feature_extraction": {
            "status": outcome_status,
            "feature_source": outcome.get("feature_source"),
            "all_features_complete": feature_validation.get("all_features_complete"),
            "out_of_range_features": feature_validation.get("out_of_range_features"),
            "error": outcome.get("error"),
        },
        "crc_decision": {
            "status": outcome_status,
            "decision": decision,
            "raw_probability": outcome.get("raw_probability"),
            "calibrated_probability": outcome.get("calibrated_probability"),
            "alpha": outcome.get("alpha"),
            "lambda_value": outcome.get("lambda_value"),
            "policy": outcome.get("policy"),
            "reason": outcome.get("reason"),
            "threshold_relation": (riskgate.get("threshold_comparison") or {}).get(
                "relation"
            ),
        },
        "toolguard": {
            "final_status": execution_status or "NOT_RUN",
            "final_reason": execution_reason,
            "rejected_call_count": len(rejected_calls),
            "rejected_calls": rejected_calls,
            "worker_launched": bool(reached_worker),
            "checks": toolguard.get("call_checks") or [],
        },
        "worker": {
            "launched": bool(reached_worker),
            "results": call_results,
            "executed_call_count": len(executed_calls),
            "failed_call_count": len(failed_worker),
            "timeout_count": sum(
                1 for item in reached_worker if item.get("status") == "TIMEOUT"
            ),
            "error_count": sum(
                1 for item in reached_worker if item.get("status") == "ERROR"
            ),
            "isolation": "process",
        },
        "monitoring_audit": {
            "monitoring_recorded": outcome.get("monitoring_recorded"),
            "monitoring_event_count": len(run.get("monitoring_events") or []),
            "audit_event_count": len(run.get("audit_events") or []),
        },
        "distinction": (
            "Model prediction = parsed Qwen tool call; CRC decision = frozen "
            "RiskGate EXECUTE/ABSTAIN; ToolGuard rejection = policy/allowlist/"
            "argument rejection; worker result = isolated subprocess output or failure."
        ),
        "error": error,
    }


# ---------------------------------------------------------------------------
# Live query orchestration
# ---------------------------------------------------------------------------
def _query_preview(query: str, limit: int = 160) -> str:
    text = str(query or "")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _token_trace_summary(generation: Any) -> Dict[str, Any]:
    steps = list(getattr(generation, "token_steps", ()) or ())
    kinds = {"name": 0, "args": 0, "other": 0}
    for step in steps:
        kind = getattr(step, "kind", None)
        if kind in kinds:
            kinds[kind] += 1
        else:
            kinds["other"] += 1
    log_probs = [
        float(step.log_prob)
        for step in steps
        if getattr(step, "log_prob", None) is not None
    ]
    entropies = [
        float(step.entropy)
        for step in steps
        if getattr(step, "entropy", None) is not None
    ]
    margins = [
        float(step.margin)
        for step in steps
        if getattr(step, "margin", None) is not None
    ]
    return {
        "token_step_count": len(steps),
        "kind_counts": kinds,
        "mean_log_prob": sum(log_probs) / len(log_probs) if log_probs else None,
        "mean_entropy": sum(entropies) / len(entropies) if entropies else None,
        "mean_margin": sum(margins) / len(margins) if margins else None,
    }


def _read_events_for_request(
    monitoring_path: Path,
    audit_path: Path,
    request_id: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "monitoring_path": str(monitoring_path),
        "audit_path": str(audit_path),
        "monitoring_file_exists": bool(monitoring_path.exists()),
        "audit_file_exists": bool(audit_path.exists()),
    }
    monitoring_events: List[Dict[str, Any]] = []
    if monitoring_path.exists():
        try:
            monitoring_events = [
                row
                for row in MonitoringStore(monitoring_path).load()
                if str(row.get("request_id")) == str(request_id)
            ]
        except Exception as exc:
            meta["monitoring_read_error"] = _error_text(exc)
    audit_events: List[Dict[str, Any]] = []
    if audit_path.exists():
        try:
            audit_events = [
                row
                for row in JsonlAuditLog(audit_path).read_all()
                if str(row.get("request_id")) == str(request_id)
            ]
        except Exception as exc:
            meta["audit_read_error"] = _error_text(exc)
    return monitoring_events, audit_events, meta


def run_live_query(
    *,
    runtime: PlaygroundRuntime,
    query: str,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    system_prompt: Optional[str] = None,
    execution_enabled: Optional[bool] = None,
    stage_callback: Optional[StageCallback] = None,
) -> Dict[str, Any]:
    """Run one arbitrary user query through the real pipeline with stage events."""
    started_iso = utc_now_iso()
    active_execution = (
        bool(runtime.execution_enabled)
        if execution_enabled is None
        else bool(execution_enabled)
    )
    request_id = f"live-playground-{uuid.uuid4().hex[:10]}"
    tracker = StageTracker(callback=stage_callback)
    query_text = "" if query is None else str(query)
    offered = [
        json.loads(json.dumps(dict(tool), default=str))
        for tool in (tools if tools is not None else offered_tools())
    ]
    offered_names = [
        str((tool.get("function") or {}).get("name") or "")
        for tool in offered
        if isinstance(tool, Mapping)
    ]
    messages = [
        {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": query_text},
    ]
    run: Dict[str, Any] = {
        "request_id": request_id,
        "timestamp_utc": started_iso,
        "mode": "test_adapter" if runtime.test_adapter else "live_qwen_inference",
        "live_qwen_inference": not runtime.test_adapter,
        "test_adapter": bool(runtime.test_adapter),
        "test_adapter_note": TEST_ADAPTER_NOTE if runtime.test_adapter else None,
        "query": query_text,
        "messages": messages,
        "tools": offered,
        "runtime": {
            **runtime.runtime_info(),
            "execution_enabled": active_execution,
        },
        "execution_enabled": active_execution,
        "generation": None,
        "parse": None,
        "outcome": None,
        "feature_validation": None,
        "riskgate": None,
        "execution": None,
        "toolguard": None,
        "policy": playground_policy_summary(active_execution),
        "monitoring_events": [],
        "audit_events": [],
        "monitoring_audit": {},
        "stages": [],
        "stage_events": [],
        "final_report": {},
        "error": None,
    }

    def _finish_run() -> Dict[str, Any]:
        tracker.skip_remaining("not reached; an earlier stage failed or blocked")
        tracker.finalize_pending("not reached")
        run["stages"] = tracker.records()
        run["stage_events"] = tracker.events()
        run["final_report"] = build_final_report(run)
        run["history_entry"] = history_entry_from_run(run)
        return run

    # 1) Input & request validation -------------------------------------
    validation_detail = {
        "query_chars": len(query_text),
        "query_empty": not bool(query_text.strip()),
        "offered_tool_names": offered_names,
        "model_loaded": bool(runtime.loaded),
        "execution_enabled": active_execution,
        "test_adapter": bool(runtime.test_adapter),
        "request_id": request_id,
    }
    tracker.start(STAGE_INPUT_VALIDATION, detail=validation_detail)
    validation_started = time.perf_counter()
    input_error: Optional[str] = None
    try:
        if not query_text.strip():
            input_error = "empty_query: enter an arbitrary user query for Qwen"
        elif not runtime.loaded:
            input_error = (
                "model_not_loaded: pinned Qwen model is not loaded"
                + (f" ({runtime.load_error})" if runtime.load_error else "")
            )
        elif not offered:
            input_error = "no_tools_offered: offered tools list is empty"
        else:
            runtime.service.guard.validate(
                question=query_text, tools=offered, calls=[]
            )
    except Exception as exc:
        input_error = _error_text(exc)
    validation_elapsed_ms = round((time.perf_counter() - validation_started) * 1000.0, 4)
    if input_error:
        tracker.finish(
            STAGE_INPUT_VALIDATION,
            STAGE_BLOCKED,
            {"error": input_error, **validation_detail},
            duration_ms=validation_elapsed_ms,
        )
        run["error"] = input_error
        return _finish_run()
    tracker.finish(
        STAGE_INPUT_VALIDATION,
        STAGE_PASSED,
        {**validation_detail, "validation": "passed"},
        duration_ms=validation_elapsed_ms,
    )

    # 2) Pinned Qwen generation ------------------------------------------
    adapter = runtime.adapter
    gen_started_detail = {
        "model_id": getattr(adapter, "model_id", PINNED_MODEL_ID),
        "model_revision": getattr(adapter, "model_revision", PINNED_MODEL_REVISION),
        "device": getattr(adapter, "device", "cuda"),
        "dtype": getattr(adapter, "dtype", "float16"),
        "prompt_chars": len(query_text),
        "tools_offered": offered_names,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "seed": GENERATION_SEED,
        "repetition_penalty": REPETITION_PENALTY,
        "exact_query": query_text,
        "test_adapter": bool(runtime.test_adapter),
    }
    tracker.start(STAGE_QWEN_GENERATION, detail=gen_started_detail)
    gen_started = time.perf_counter()
    try:
        request = GenerationRequest(
            messages=[dict(message) for message in messages],
            tools=[dict(tool) for tool in offered],
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            seed=GENERATION_SEED,
            repetition_penalty=REPETITION_PENALTY,
        )
        generation = adapter.generate(request)
    except Exception as exc:
        gen_elapsed_ms = round((time.perf_counter() - gen_started) * 1000.0, 4)
        error_text = _error_text(exc)
        tracker.finish(
            STAGE_QWEN_GENERATION,
            STAGE_FAILED,
            {**gen_started_detail, "error": error_text},
            duration_ms=gen_elapsed_ms,
        )
        run["error"] = f"generation_failed: {error_text}"
        return _finish_run()
    gen_elapsed_ms = round((time.perf_counter() - gen_started) * 1000.0, 4)
    if not isinstance(generation, GenerationResult):
        error_text = (
            "adapter returned "
            f"{type(generation).__name__} instead of GenerationResult"
        )
        tracker.finish(
            STAGE_QWEN_GENERATION,
            STAGE_FAILED,
            {**gen_started_detail, "error": error_text},
            duration_ms=gen_elapsed_ms,
        )
        run["error"] = error_text
        return _finish_run()
    raw_text = str(getattr(generation, "text", "") or "")
    parsed_calls = [dict(call) for call in (generation.parsed_calls or ())]
    diagnostics = dict(generation.tool_call_diagnostics or {})
    token_stat_source = diagnostics.get("token_stat_source")
    trace_summary = _token_trace_summary(generation)
    generation_info = {
        "model_id": generation.model_id,
        "model_revision": generation.model_revision,
        "runtime": generation.runtime,
        "device": getattr(adapter, "device", "cuda"),
        "dtype": getattr(adapter, "dtype", "float16"),
        "exact_query": query_text,
        "messages": messages,
        "raw_response": raw_text,
        "raw_response_chars": len(raw_text),
        "parsed_calls": parsed_calls,
        "prompt_token_len": int(generation.prompt_token_len),
        "gen_token_len": int(generation.gen_token_len),
        "finish_reason": generation.finish_reason,
        "ended_with_eos": bool(generation.ended_with_eos),
        "hit_max_tokens": bool(generation.hit_max_tokens),
        "retry_count": int(generation.retry_count),
        "token_stat_source": token_stat_source,
        "token_stat_source_recorded": token_stat_source is not None,
        "tool_call_diagnostics": diagnostics,
        "generated_token_ids": list(generation.generated_token_ids),
        "token_trace_summary": trace_summary,
        "duration_ms": gen_elapsed_ms,
        "test_adapter": bool(runtime.test_adapter),
    }
    run["generation"] = generation_info
    tracker.finish(
        STAGE_QWEN_GENERATION,
        STAGE_COMPLETED,
        {
            "model_id": generation.model_id,
            "model_revision": generation.model_revision,
            "runtime": generation.runtime,
            "device": getattr(adapter, "device", "cuda"),
            "dtype": getattr(adapter, "dtype", "float16"),
            "exact_query": query_text,
            "raw_response_chars": len(raw_text),
            "parsed_call_count": len(parsed_calls),
            "prompt_token_len": int(generation.prompt_token_len),
            "gen_token_len": int(generation.gen_token_len),
            "finish_reason": generation.finish_reason,
            "ended_with_eos": bool(generation.ended_with_eos),
            "hit_max_tokens": bool(generation.hit_max_tokens),
            "retry_count": int(generation.retry_count),
            "token_stat_source": token_stat_source,
            "token_step_count": trace_summary["token_step_count"],
            "test_adapter": bool(runtime.test_adapter),
        },
        duration_ms=gen_elapsed_ms,
    )

    # 3) Response parsing & schema validation ----------------------------
    tracker.start(
        STAGE_RESPONSE_PARSING,
        detail={
            "raw_response_chars": len(raw_text),
            "offered_tool_names": offered_names,
            "parser_diagnostics": diagnostics,
        },
    )
    parse_started = time.perf_counter()
    parse_error: Optional[str] = None
    call_checks: List[Dict[str, Any]] = []
    well_formed = True
    try:
        offered_by_name = {
            str((tool.get("function") or {}).get("name")): (tool.get("function") or {})
            for tool in offered
        }
        for index, call in enumerate(parsed_calls):
            name = call.get("name")
            arguments = call.get("arguments", {})
            if not isinstance(name, str) or not name:
                well_formed = False
                call_checks.append(
                    {
                        "index": index,
                        "name": name,
                        "arguments": arguments,
                        "offered_schema_match": False,
                        "schema_errors": ["missing or invalid tool name"],
                    }
                )
                continue
            if not isinstance(arguments, Mapping):
                well_formed = False
                call_checks.append(
                    {
                        "index": index,
                        "name": name,
                        "arguments": arguments,
                        "offered_schema_match": name in offered_by_name,
                        "schema_errors": ["arguments must be a JSON object"],
                    }
                )
                continue
            spec = offered_by_name.get(name)
            if spec is None:
                schema_errors = []
            else:
                schema_errors = validate_arguments(
                    dict(arguments),
                    dict(spec.get("parameters") or {}),
                    max_string_length=4096,
                )
            # Keep the argument values for inspection, but parse/schema errors
            # do not short-circuit: the controlled executor remains the policy
            # enforcement authority and rejects invalid calls with audit events.
            call_checks.append(
                {
                    "index": index,
                    "name": name,
                    "arguments": dict(arguments),
                    "offered_schema_match": spec is not None,
                    "schema_errors": schema_errors,
                }
            )
        malformed_blocks = int(diagnostics.get("malformed_tool_blocks", 0) or 0)
        if malformed_blocks > 0:
            parse_error = (
                "malformed_tool_call: parser rejected malformed tool-call output "
                f"(malformed_tool_blocks={malformed_blocks})"
            )
    except Exception as exc:
        parse_error = _error_text(exc)
    parse_elapsed_ms = round((time.perf_counter() - parse_started) * 1000.0, 4)
    schema_error_calls = [
        {"index": item["index"], "name": item["name"], "errors": item["schema_errors"]}
        for item in call_checks
        if item.get("schema_errors")
    ]
    unknown_tool_names = [
        item["name"] for item in call_checks if not item.get("offered_schema_match")
    ]
    parse_info = {
        "raw_response": raw_text,
        "parsed_calls": parsed_calls,
        "parsed_call_count": len(parsed_calls),
        "parser_diagnostics": diagnostics,
        "malformed_tool_blocks": diagnostics.get("malformed_tool_blocks"),
        "tool_call_attempted": diagnostics.get("tool_call_attempted"),
        "syntax_valid": diagnostics.get("syntax_valid"),
        "parse_complete": diagnostics.get("parse_complete"),
        "all_calls_well_formed": bool(well_formed),
        "call_schema_checks": call_checks,
        "schema_error_calls": schema_error_calls,
        "schema_validation_passed": not schema_error_calls,
        "unknown_tool_names": unknown_tool_names,
        "schema_validation_note": (
            "Schema validation is reported here for inspection; allowlist/argument "
            "policy enforcement happens in the controlled executor."
        ),
        "test_adapter": bool(runtime.test_adapter),
        "no_tool_call": not bool(parsed_calls),
    }
    run["parse"] = parse_info
    if parse_error:
        tracker.finish(
            STAGE_RESPONSE_PARSING,
            STAGE_FAILED,
            {**parse_info, "error": parse_error},
            duration_ms=parse_elapsed_ms,
        )
        run["error"] = parse_error
        return _finish_run()
    tracker.finish(
        STAGE_RESPONSE_PARSING,
        STAGE_PASSED if well_formed else STAGE_REJECTED,
        parse_info,
        duration_ms=parse_elapsed_ms,
    )

    # 4) Production extraction + frozen RiskGate -------------------------
    gate_meta = frozen_gate_metadata()
    try:
        outcome = runtime.service.analyze_generation_result(
            question=messages,
            tools=offered,
            generation=generation,
            calls=parsed_calls,
            request_id=request_id,
            client_id="live-playground",
            metadata={
                "mode": run["mode"],
                "live_qwen_inference": not runtime.test_adapter,
                "test_adapter": bool(runtime.test_adapter),
                "playground": True,
                "query_chars": len(query_text),
            },
            stage_callback=tracker.accept_external,
        )
    except Exception as exc:
        error_text = _error_text(exc)
        run["error"] = f"risk_pipeline_error: {error_text}"
        return _finish_run()
    run["outcome"] = outcome.as_dict()
    run["feature_validation"] = feature_rows_from_outcome(
        run["outcome"], gate_meta=gate_meta
    )
    run["riskgate"] = riskgate_payload_from_outcome(
        run["outcome"], gate_meta=gate_meta
    )

    # 5) Controlled execution (ToolGuard policy/allowlist/worker) --------
    decision_input = "BLOCKED" if outcome.status != "COMPLETE" else str(outcome.decision)
    execution_dict: Dict[str, Any] = {}
    execution_error: Optional[str] = None
    executor: Any = None
    try:
        executor = build_playground_executor(active_execution, runtime.audit_path)
        execution = runtime.service.execute(
            outcome,
            parsed_calls,
            executor=executor,
            stage_callback=tracker.accept_external,
        )
        execution_dict = execution.as_dict()
    except Exception as exc:
        execution_error = _error_text(exc)
        run["error"] = f"toolguard_execution_error: {execution_error}"
    run["execution"] = execution_dict
    run["toolguard"] = toolguard_payload(
        policy=playground_policy_summary(active_execution),
        execution=execution_dict,
        parsed_calls=parsed_calls,
        decision_input=decision_input,
        outcome_status=outcome.status,
        auth_required=bool(runtime.service.guard.profile.require_api_key),
        registry=executor.registry if executor is not None else None,
    )
    if execution_error is not None:
        # Service.execute emits FAILED/SKIPPED stage events before raising; any
        # remaining pending stages (e.g. monitoring/audit) must not be marked
        # successful.
        return _finish_run()

    # 6) Monitoring & audit JSONL inspection -----------------------------
    tracker.start(
        STAGE_MONITORING_AUDIT,
        detail={
            "request_id": request_id,
            "monitoring_path": str(runtime.monitoring_path),
            "audit_path": str(runtime.audit_path),
            "upstream_outcome_status": outcome.status,
        },
    )
    monitor_started = time.perf_counter()
    try:
        monitoring_events, audit_events, event_meta = _read_events_for_request(
            runtime.monitoring_path, runtime.audit_path, request_id
        )
        run["monitoring_events"] = monitoring_events
        run["audit_events"] = audit_events
        monitoring_expected = (
            outcome.status == "COMPLETE"
            and bool(runtime.service.profile.record_monitoring_events)
        )
        monitoring_ok = (not monitoring_expected) or bool(
            outcome.monitoring_recorded and monitoring_events
        )
        audit_expected = True  # controlled executor always writes request/result audit events
        audit_ok = (not audit_expected) or bool(audit_events)
        audit_meta = {
            **event_meta,
            "monitoring_event_count": len(monitoring_events),
            "audit_event_count": len(audit_events),
            "monitoring_expected": bool(monitoring_expected),
            "monitoring_recorded": bool(outcome.monitoring_recorded),
            "monitoring_event_types": [row.get("decision") for row in monitoring_events],
            "audit_event_types": [row.get("event_type") for row in audit_events],
            "monitoring_ok": bool(monitoring_ok),
            "audit_ok": bool(audit_ok),
            "privacy_note": (
                "Monitoring events store decision/probability metadata and a "
                "feature hash only; raw prompts and raw model responses are not "
                "written to the monitoring JSONL by this Playground."
            ),
        }
        run["monitoring_audit"] = audit_meta
        monitor_elapsed_ms = round(
            (time.perf_counter() - monitor_started) * 1000.0, 4
        )
        audit_status = (
            STAGE_COMPLETED if (monitoring_ok and audit_ok) else STAGE_FAILED
        )
        tracker.finish(
            STAGE_MONITORING_AUDIT,
            audit_status,
            audit_meta,
            duration_ms=monitor_elapsed_ms,
        )
        if audit_status != STAGE_COMPLETED:
            run["error"] = run["error"] or (
                "monitoring_audit_failed: expected monitoring or audit events "
                "were not found for this request"
            )
    except Exception as exc:
        error_text = _error_text(exc)
        monitor_elapsed_ms = round(
            (time.perf_counter() - monitor_started) * 1000.0, 4
        )
        tracker.finish(
            STAGE_MONITORING_AUDIT,
            STAGE_FAILED,
            {"error": error_text, "request_id": request_id},
            duration_ms=monitor_elapsed_ms,
        )
        run["monitoring_audit"] = {
            "error": error_text,
            "request_id": request_id,
        }
        run["error"] = f"monitoring_audit_error: {error_text}"

    return _finish_run()


# ---------------------------------------------------------------------------
# Session history and separate recorded scenarios
# ---------------------------------------------------------------------------
def history_entry_from_run(run: Mapping[str, Any]) -> Dict[str, Any]:
    outcome = run.get("outcome") or {}
    execution = run.get("execution") or {}
    parse = run.get("parse") or {}
    parsed_calls = list(parse.get("parsed_calls") or ())
    call_results = list(execution.get("call_results") or [])
    rejected_calls = [item for item in call_results if item.get("status") == "REJECTED"]
    failed_worker = [
        item
        for item in call_results
        if item.get("status") in {"TIMEOUT", "ERROR"}
    ]
    executed_calls = [item for item in call_results if item.get("status") == "EXECUTED"]
    execution_status = execution.get("status")
    decision = outcome.get("decision")
    # A normal ABSTAIN path leaves execution at REJECTED/gate_decision_not_execute;
    # that is the CRC decision, not a ToolGuard policy rejection. Count ToolGuard
    # rejections only when the executor rejected after an EXECUTE decision or
    # rejected individual calls (allowlist/schema/argument policy).
    toolguard_rejected = bool(rejected_calls) or (
        execution_status == "REJECTED" and decision == "EXECUTE"
    )
    query = str(run.get("query") or "")
    return {
        "timestamp_utc": run.get("timestamp_utc"),
        "request_id": run.get("request_id"),
        "query_preview": _query_preview(query),
        "query_chars": len(query),
        "tool_names": [
            str(call.get("name")) for call in parsed_calls if isinstance(call, Mapping)
        ],
        "parsed_call_count": len(parsed_calls),
        "raw_probability": outcome.get("raw_probability"),
        "calibrated_probability": outcome.get("calibrated_probability"),
        "lambda_value": outcome.get("lambda_value"),
        "decision": outcome.get("decision"),
        "outcome_status": outcome.get("status"),
        "execution_status": execution_status,
        "execution_reason": execution.get("reason"),
        "executed_call_count": len(executed_calls),
        "toolguard_rejected": bool(toolguard_rejected),
        "toolguard_rejected_call_count": len(rejected_calls),
        "worker_failed_call_count": len(failed_worker),
        "failed_execution": bool(failed_worker) or execution_status == "FAILED",
        "mode": run.get("mode"),
        "test_adapter": bool(run.get("test_adapter")),
        "overall_status": (run.get("final_report") or {}).get("overall_status"),
    }


def history_statistics(history: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    entries = list(history)
    live = [entry for entry in entries if not entry.get("test_adapter")]
    return {
        "total_runs": len(entries),
        "total_live_runs": len(live),
        "execute_count": sum(1 for entry in entries if entry.get("decision") == "EXECUTE"),
        "abstain_count": sum(1 for entry in entries if entry.get("decision") == "ABSTAIN"),
        "toolguard_rejections": sum(
            1 for entry in entries if entry.get("toolguard_rejected")
        ),
        "failed_executions": sum(
            1 for entry in entries if entry.get("failed_execution")
        ),
        "executed_run_count": sum(
            1 for entry in entries if int(entry.get("executed_call_count") or 0) > 0
        ),
    }


def run_playground_scenario_b(runtime: PlaygroundRuntime) -> Dict[str, Any]:
    """Manual security test B; never labelled live and never overwrites live evidence."""
    scenario_dir = runtime.output_dir / "recorded_scenarios"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    # Dedicated audit log so manual security-test events never mix with live runs.
    executor = build_playground_executor(
        True, scenario_dir / "scenario_b_audit.jsonl"
    )
    return run_security_test_scenario_b(
        executor=executor,
        output_path=scenario_dir / "scenario_B_security_test.json",
    )


def run_playground_scenario_c(runtime: PlaygroundRuntime) -> Dict[str, Any]:
    """Frozen benchmark replay C (java_14 ABSTAIN); not live Qwen inference."""
    scenario_dir = runtime.output_dir / "recorded_scenarios"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    # Dedicated monitoring store so frozen replay events never mix with live runs.
    replay_service = ProductionInferenceService(
        embedder=runtime.service.extractor.embedder,
        monitoring_store=MonitoringStore(
            scenario_dir / "scenario_c_monitoring.jsonl"
        ),
        verify_integrity=True,
    )
    return run_frozen_abstain_replay(
        service=replay_service,
        output_path=scenario_dir / "scenario_C_frozen_replay.json",
        record_id=FROZEN_ABSTAIN_RECORD_ID,
    )


__all__ = [
    "CUDA_BLOCKED_HEADLINE",
    "DEFAULT_PLAYGROUND_DIR",
    "DEFAULT_SYSTEM_PROMPT",
    "PlaygroundRuntime",
    "STATUS_EXECUTION_DISABLED",
    "STATUS_GPU_UNAVAILABLE",
    "STATUS_MODEL_LOADING",
    "STATUS_MODEL_NOT_LOADED",
    "STATUS_SYSTEM_ERROR",
    "STATUS_SYSTEM_READY",
    "TEST_ADAPTER_NOTE",
    "build_final_report",
    "build_playground_executor",
    "build_playground_runtime",
    "feature_rows_from_outcome",
    "frozen_gate_metadata",
    "history_entry_from_run",
    "history_statistics",
    "load_playground_runtime",
    "offered_tools",
    "playground_execution_policy",
    "playground_metadata",
    "playground_output_dir",
    "playground_policy_summary",
    "pinned_model_metadata",
    "probe_playground_environment",
    "registry_metadata",
    "resolve_local_model_path",
    "riskgate_payload_from_outcome",
    "run_live_query",
    "run_playground_scenario_b",
    "run_playground_scenario_c",
    "runtime_banner",
    "toolguard_payload",
]
