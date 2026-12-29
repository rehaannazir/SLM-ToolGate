"""Phase 5 Experiment C: optional cross-model (Llama) availability check.

This script only inspects the local environment/cache and optional local Ollama
endpoint.  If no Llama model, runtime, weights, GPU, or service is available, it
records the blocker without generating features or predictions.  It never
fabricates Llama outputs or claims a cross-model result that was not run.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import compare_snapshots, snapshot_frozen_artifacts, verify_all_frozen_artifacts  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase5_common import (  # noqa: E402
    CROSS_MODEL_DIR,
    ensure_phase5_directories,
    relpath,
    write_csv_file,
    write_json,
    write_text_file,
)

FEASIBILITY_JSON = CROSS_MODEL_DIR / "cross_model_feasibility.json"
STATUS_CSV = CROSS_MODEL_DIR / "cross_model_status.csv"
REPORT_MD = ROOT / "reports" / "phase5" / "CROSS_MODEL_REPORT.md"


def _installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _llama_files_in_hf_cache() -> List[str]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return []
    found: List[str] = []
    for directory in sorted(hub.iterdir()):
        if "llama" not in directory.name.lower():
            continue
        if not directory.is_dir():
            continue
        for candidate in directory.rglob("*"):
            if candidate.is_file():
                found.append(str(candidate))
    return found


def _local_libraries() -> Dict[str, bool]:
    names = ["torch", "transformers", "vllm", "llama_cpp", "peft", "bitsandbytes", "accelerate"]
    return {name: _installed(name) for name in names}


def _check_ollama() -> Dict[str, Any]:
    base = os.environ.get("OLLAMA_API_BASE")
    result: Dict[str, Any] = {
        "ollama_api_base_configured": bool(base),
        "ollama_api_base_is_localhost": bool(
            base and ("127.0.0.1" in base or "localhost" in base)
        ),
        "ollama_reachable": False,
        "ollama_models": [],
        "error": None,
    }
    if not base:
        return result
    try:
        response = requests.get(base.rstrip("/") + "/api/tags", timeout=4)
        result["http_status"] = int(response.status_code)
        if response.ok:
            payload = response.json()
            models = payload.get("models", []) if isinstance(payload, dict) else []
            names = [
                str(model.get("name", ""))
                for model in models
                if isinstance(model, dict)
            ]
            result["ollama_models"] = names
            result["ollama_reachable"] = True
            result["llama_models_available"] = any(
                "llama" in name.lower() for name in names
            )
    except Exception as exc:  # pragma: no cover - environment-dependent
        result["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    return result


def _cuda_information() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch_available": _installed("torch"),
        "torch_version": None,
        "cuda_available": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:  # pragma: no cover - environment-dependent
        info["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return info


def run_cross_model_feasibility() -> Dict[str, Any]:
    ensure_phase5_directories()
    before = snapshot_frozen_artifacts()
    verification = verify_all_frozen_artifacts()

    libraries = _local_libraries()
    cuda = _cuda_information()
    hf_llama_files = _llama_files_in_hf_cache()
    ollama = _check_ollama()

    blockers: List[str] = []
    if not cuda.get("cuda_available", False):
        blockers.append("no CUDA/GPU available (CPU-only torch)")
    if not hf_llama_files:
        blockers.append("no Llama model files found in the local Hugging Face cache")
    if not any(libraries.get(name, False) for name in ("vllm", "llama_cpp", "transformers")):
        blockers.append("no Llama-capable inference library installed")
    elif not any(libraries.get(name, False) for name in ("vllm", "llama_cpp")):
        blockers.append(
            "no optimized Llama runtime (vllm/llama_cpp) installed; transformers alone "
            "has no local Llama weights and no GPU"
        )
    if not ollama.get("ollama_reachable", False):
        blockers.append("local Ollama-compatible service is not reachable")
    elif not ollama.get("llama_models_available", False):
        blockers.append("local Ollama service is reachable but exposes no Llama model")

    feasible = not blockers
    status = "available_not_executed" if feasible else "blocked"
    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError("Frozen artifacts changed during cross-model feasibility check")

    summary: Dict[str, Any] = {
        "schema_version": "phase5_cross_model_feasibility_v1",
        "run": "phase5_optional_cross_model_check_v1",
        "status": status,
        "experiment_executed": False,
        "decision": (
            "Llama resources appear available; a separately versioned cross-model run "
            "could be scheduled after review. This optional check did not execute inference."
            if feasible
            else "blocked; no Llama features or predictions were generated"
        ),
        "blockers": blockers,
        "environment": {
            "libraries": libraries,
            "cuda": cuda,
            "hf_cache_llama_file_count": len(hf_llama_files),
            "hf_cache_llama_file_examples": hf_llama_files[:10],
            "ollama": ollama,
            "llama_llm_endpoint_env_present": bool(os.environ.get("LLAMA_LLM_ENDPOINT")),
        },
        "frozen_preservation": preservation,
        "frozen_verification": verification,
        "no_fabricated_llama_features": True,
        "no_change_to_primary_qwen_evidence": True,
    }
    write_json(FEASIBILITY_JSON, summary)
    status_rows = [
        {
            "experiment": "C_cross_model_llama",
            "status": status,
            "experiment_executed": False,
            "n_predictions_generated": 0,
            "primary_qwen_evidence_unchanged": True,
            "blockers": "; ".join(blockers) if blockers else "none",
            "decision": summary["decision"],
        }
    ]
    write_csv_file(STATUS_CSV, pd.DataFrame(status_rows))
    summary["outputs"] = {
        relpath(FEASIBILITY_JSON): {
            "sha256": sha256_file(FEASIBILITY_JSON),
            "size_bytes": FEASIBILITY_JSON.stat().st_size,
        },
        relpath(STATUS_CSV): {
            "sha256": sha256_file(STATUS_CSV),
            "size_bytes": STATUS_CSV.stat().st_size,
        },
    }
    report = render_cross_model_report(summary)
    write_text_file(REPORT_MD, report)
    summary["outputs"][relpath(REPORT_MD)] = {
        "sha256": sha256_file(REPORT_MD),
        "size_bytes": REPORT_MD.stat().st_size,
    }
    write_json(FEASIBILITY_JSON, summary)
    return summary


def render_cross_model_report(summary: Dict[str, Any]) -> str:
    blockers = summary["blockers"]
    env = summary["environment"]
    lines = [
        "# Phase 5 Experiment C: Optional Llama Cross-Model Check",
        "",
        "**Status:** `" + str(summary["status"]) + "`",
        "",
        "## Decision",
        "",
        summary["decision"],
        "",
        "No Llama inference was run, no Llama calls/features were generated, and no "
        "cross-model performance numbers are reported. The primary Qwen-based evidence is unchanged.",
        "",
        "## Blockers",
        "",
    ]
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- None detected; however, this optional check was not executed as an inference run.")
    lines.extend(
        [
            "",
            "## Environment checks",
            "",
            f"- Installed libraries: `{json.dumps(env['libraries'], sort_keys=True)}`",
            f"- Torch version: `{env['cuda'].get('torch_version')}`; CUDA available: `{env['cuda'].get('cuda_available')}`",
            f"- Local Hugging Face cache Llama files: `{env['hf_cache_llama_file_count']}`",
            f"- Ollama endpoint configured: `{env['ollama']['ollama_api_base_configured']}` (localhost: `{env['ollama']['ollama_api_base_is_localhost']}`); reachable: `{env['ollama']['ollama_reachable']}`",
            f"- Ollama models exposed: `{env['ollama']['ollama_models']}`",
            f"- `LLAMA_LLM_ENDPOINT` environment variable present: `{env['llama_llm_endpoint_env_present']}`",
            "",
            "## Protocol if resources become available",
            "",
            "A future separately versioned run would need to generate Llama calls and the same "
            "18 features under the frozen prompt/schema protocol, then apply the frozen Qwen-trained "
            "LightGBM C -> Platt -> CRC RiskGate without retraining. It must be reported separately "
            "from the primary Qwen results and must not alter frozen artifacts.",
            "",
            "## Artifacts",
            "",
            "- `results/phase5/cross_model/cross_model_feasibility.json`",
            "- `results/phase5/cross_model/cross_model_status.csv`",
            "",
            "Frozen artifacts were hash-verified unchanged by this check.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    summary = run_cross_model_feasibility()
    print(
        f"Phase 5 optional cross-model check: status={summary['status']}; "
        f"blockers={len(summary['blockers'])}; frozen unchanged={summary['frozen_preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
