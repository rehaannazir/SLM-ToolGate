"""Honest feasibility checks for V3 Stages 4 and 5 live re-inference.

These runners inspect local resources, preserve an explicit blocked status when
required model weights/compute are absent, and never substitute recorded
predictions or synthetic feature perturbations for live model output.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V3_RESULTS = ROOT / "results" / "v3"
V3_REPORTS = ROOT / "reports" / "v3"

QWEN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
LLAMA_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_ALTERNATIVES = (
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "Llama-3.1-8B-Instruct",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
MIN_WEIGHT_BYTES = 100 * 1024 * 1024


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _torch_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch_available": _module_available("torch"),
        "torch_version": None,
        "cuda_available": False,
    }
    if info["torch_available"]:
        try:
            import torch

            info["torch_version"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:  # pragma: no cover - environment dependent
            info["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return info


def _hub_cache_roots() -> List[Path]:
    roots = []
    env_home = os.environ.get("HF_HOME")
    if env_home:
        roots.append(Path(env_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    deduped = []
    for root in roots:
        if root not in deduped:
            deduped.append(root)
    return deduped


def inspect_local_model(
    model_id: str,
    *,
    revision: Optional[str] = None,
    local_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Inspect local disk/HF cache for weight files without network access."""
    candidates: List[Path] = []
    if local_path:
        candidates.append(Path(local_path).expanduser())
    cache_dir_name = "models--" + model_id.replace("/", "--")
    for root in _hub_cache_roots():
        model_root = root / cache_dir_name
        if revision:
            candidates.append(model_root / "snapshots" / revision)
        if model_root.exists():
            candidates.extend(sorted(model_root.glob("snapshots/*")))
    weight_files: List[Dict[str, Any]] = []
    tokenizer_files: List[str] = []
    checked_paths: List[str] = []
    for candidate in candidates:
        if not candidate.exists() or not candidate.is_dir():
            continue
        checked_paths.append(str(candidate))
        for path in sorted(candidate.rglob("*")):
            if not path.is_file():
                continue
            name = path.name
            size = path.stat().st_size
            if name.endswith(WEIGHT_SUFFIXES):
                is_index = name.endswith(".index.json")
                if not is_index and size >= MIN_WEIGHT_BYTES:
                    weight_files.append(
                        {"path": str(path), "name": name, "size_bytes": size}
                    )
                elif not is_index and size > 0:
                    tokenizer_files.append(name)
            elif name in {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "chat_template.jinja",
            }:
                tokenizer_files.append(name)
    # Deduplicate weight entries by path.
    dedup: Dict[str, Dict[str, Any]] = {item["path"]: item for item in weight_files}
    weight_files = list(dedup.values())
    return {
        "model_id": model_id,
        "revision": revision,
        "candidate_paths": checked_paths,
        "weight_files": weight_files,
        "weight_file_count": len(weight_files),
        "weight_bytes": int(sum(item["size_bytes"] for item in weight_files)),
        "weights_available": bool(weight_files),
        "tokenizer_or_config_files_present": bool(tokenizer_files),
        "tokenizer_or_config_file_examples": sorted(set(tokenizer_files))[:12],
    }


def environment_evidence(model_id: str, revision: Optional[str] = None) -> Dict[str, Any]:
    torch_info = _torch_info()
    model_info = inspect_local_model(model_id, revision=revision)
    transformer_available = _module_available("transformers")
    blockers = []
    if not model_info["weights_available"]:
        revision_note = f" revision {revision}" if revision else ""
        blockers.append(
            f"local model cache for {model_id}{revision_note} contains no model weight "
            "files (tokenizer/config only or absent)"
        )
    if not transformer_available:
        blockers.append("transformers runtime is not installed")
    if not torch_info["cuda_available"]:
        blockers.append("CUDA GPU unavailable; host is CPU-only")
    return {
        "checked_model_id": model_id,
        "checked_revision": revision,
        "model_cache": model_info,
        "runtime": {
            "python": os.sys.version.split()[0],
            "torch": torch_info,
            "transformers_available": transformer_available,
            "accelerate_available": _module_available("accelerate"),
            "bitsandbytes_available": _module_available("bitsandbytes"),
        },
        "blockers": blockers,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_qwen_schema_drift_feasibility() -> Dict[str, Any]:
    result_dir = V3_RESULTS / "stage4_qwen_schema_drift"
    report_path = V3_REPORTS / "STAGE4_QWEN_SCHEMA_DRIFT.md"
    evidence = environment_evidence(QWEN_MODEL_ID, QWEN_REVISION)
    blocked = bool(evidence["blockers"])
    summary = {
        "stage": "V3 Stage 4: live Qwen schema-drift re-inference",
        "status": "BLOCKED" if blocked else "READY_NOT_EXECUTED",
        "experiment_executed": False,
        "n_predictions_generated": 0,
        "decision": (
            "blocked; no live Qwen schema-drift predictions were generated and "
            "the existing synthetic feature-level Phase 5A diagnostic is not substituted"
            if blocked
            else "resources detected; execute src/run_qwen_schema_drift.py with weights"
        ),
        "expected_original_protocol": {
            "model_id": QWEN_MODEL_ID,
            "model_revision": QWEN_REVISION,
            "max_new_tokens": 512,
            "retry_max_new_tokens": 1024,
            "do_sample": False,
            "repetition_penalty": 1.0,
            "seed": 42,
            "original_runtime": "cuda:Tesla T4/torch.float16",
            "row_pool": "608 frozen locked-test rows",
            "drift_source": "results/phase5/schema_drift/schema_drift_parameter_map.csv",
        },
        "environment": evidence,
        "existing_phase5a_scope": (
            "Synthetic feature-level diagnostic only; not live model re-inference "
            "and not overwritten by V3."
        ),
        "no_fabricated_outputs": True,
        "no_frozen_changes": True,
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "status.json"
    _write_json(result_path, summary)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = f"""# V3 Stage 4: Live Qwen Schema-Drift Re-Inference

**Status:** `{summary['status']}`

## Decision

{summary['decision']}.

No live Qwen outputs, token log-probabilities, features, or risk decisions were
generated. The existing `results/phase5/schema_drift/` experiment remains an
explicitly synthetic feature-level diagnostic and was not modified or reused
as a live model run.

## Original protocol (preserved for a future authorized run)

| Item | Value |
|---|---|
| Model | `{QWEN_MODEL_ID}` |
| Revision | `{QWEN_REVISION}` |
| Original runtime | `cuda:Tesla T4/torch.float16` |
| Generation | greedy (`do_sample=false`), `max_new_tokens=512`, retry 1024, seed 42 |
| Evaluation pool | 608 frozen locked-test rows |
| Drift mapping | `results/phase5/schema_drift/schema_drift_parameter_map.csv` |

## Blockers observed on this host

{chr(10).join(f"- {item}" for item in evidence['blockers']) or '- none'}

## Local cache evidence

- Candidates inspected: `{len(evidence['model_cache']['candidate_paths'])}`
- Weight files meeting size threshold: `{evidence['model_cache']['weight_file_count']}`
- Total weight bytes: `{evidence['model_cache']['weight_bytes']}`
- Tokenizer/config files present: `{evidence['model_cache']['tokenizer_or_config_files_present']}`

## Reproducible runner contract

`src/run_qwen_schema_drift.py` always performs the local availability check first.
If local weights and a valid runtime are present it can invoke the adapter module
`src/slm_toolgate/adapters/local_hf.py`; otherwise it writes this blocked record.
It refuses to fall back to recorded Qwen outputs or synthetic feature drift.

## Preservation

No frozen dataset, split, label, model, calibrator, threshold, or Phase 1-5
result was modified. New artifacts live under `results/v3/stage4_qwen_schema_drift/`
and `reports/v3/`.
"""
    report_path.write_text(report, encoding="utf-8")
    summary["outputs"] = {
        "status_json": str(result_path.relative_to(ROOT)).replace("\\", "/"),
        "report_md": str(report_path.relative_to(ROOT)).replace("\\", "/"),
    }
    return summary


def _llama_cache_evidence() -> Dict[str, Any]:
    inspected = {
        model_id: inspect_local_model(model_id)
        for model_id in LLAMA_ALTERNATIVES
    }
    available = any(item["weights_available"] for item in inspected.values())
    weight_files = [
        item
        for entry in inspected.values()
        for item in entry["weight_files"]
    ]
    return {
        "checked_model_ids": list(LLAMA_ALTERNATIVES),
        "model_caches": inspected,
        "weights_available": available,
        "weight_file_count": len(weight_files),
        "weight_files": weight_files[:20],
    }


def run_llama_cross_model_feasibility() -> Dict[str, Any]:
    result_dir = V3_RESULTS / "stage5_llama_cross_model"
    report_path = V3_REPORTS / "STAGE5_LLAMA_CROSS_MODEL.md"
    llama = _llama_cache_evidence()
    torch_info = _torch_info()
    libraries = {
        name: _module_available(name)
        for name in ("torch", "transformers", "accelerate", "bitsandbytes", "vllm", "llama_cpp")
    }
    blockers = []
    if not llama["weights_available"]:
        blockers.append("no Llama model weight files found in local Hugging Face cache")
    if not libraries["vllm"] and not libraries["llama_cpp"]:
        blockers.append(
            "no optimized Llama runtime (vllm/llama_cpp) installed; transformer CPU path only"
        )
    if not torch_info["cuda_available"]:
        blockers.append("CUDA GPU unavailable; host is CPU-only")
    # Preserve the existing V2 Phase 5C evidence record without modifying it.
    existing_cross_model = ROOT / "results" / "phase5" / "cross_model" / "cross_model_feasibility.json"
    existing_status = None
    if existing_cross_model.exists():
        try:
            existing_status = json.loads(
                existing_cross_model.read_text(encoding="utf-8")
            ).get("status")
        except Exception:
            existing_status = "unreadable"
    summary = {
        "stage": "V3 Stage 5: Llama cross-model live inference",
        "status": "DEFERRED",
        "experiment_executed": False,
        "n_predictions_generated": 0,
        "decision": (
            "DEFERRED — Single-model research scope selected for this release. "
            "No Llama calls, features, or predictions were generated."
        ),
        "scope_note": (
            "This release finalizes the single-model Qwen/Qwen2.5-3B-Instruct "
            "tool-call risk gate; Llama cross-model implementation, downloads, "
            "and runs are explicitly deferred."
        ),
        "expected_protocol": {
            "candidate_model_ids": list(LLAMA_ALTERNATIVES),
            "row_pool": "608 frozen locked-test rows",
            "features": "exact same 18-feature Configuration C schema",
            "gate": "frozen Qwen-trained LightGBM C + Platt + group CRC, no retraining",
            "threshold": "frozen primary lambda 0.17501723653727247",
        },
        "environment": {
            "llama_cache": llama,
            "torch": torch_info,
            "libraries": libraries,
        },
        "existing_phase5c_status": existing_status,
        "no_fabricated_outputs": True,
        "no_frozen_changes": True,
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "status.json"
    _write_json(result_path, summary)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = f"""# V3 Stage 5: Llama Cross-Model Live Inference

**Status:** `{summary['status']}`

## Decision

`DEFERRED — Single-model research scope selected for this release.`

No Llama model outputs, token statistics, features, or gate decisions were
generated. The existing V2 Phase 5C feasibility artifact reported
`{existing_status}` and was left unchanged. Llama implementation, model
download, and execution are explicitly out of scope for this single-model
Qwen/Qwen2.5-3B-Instruct release.

## Environment observations on this host (not a deferred-task blocker)

{chr(10).join(f'- {item}' for item in blockers) or '- none'}

## Cache and runtime evidence

- Candidate model IDs checked: `{len(LLAMA_ALTERNATIVES)}`
- Weight files found: `{llama['weight_file_count']}`
- Portable libraries: `{json.dumps(libraries, sort_keys=True)}`
- Torch version: `{torch_info.get('torch_version')}`; CUDA: `{torch_info.get('cuda_available')}`

## Protocol if resources are supplied

The runner `src/run_llama_cross_model.py` requires a local weight directory or
explicitly authorized model cache and uses the exact 18-feature extractor and
the frozen Qwen-trained RiskGate without retraining. Outputs would be isolated
under `results/v3/stage5_llama_cross_model/` and never substituted into frozen
Phase 4/5 evidence.

## Preservation

No frozen dataset, split, label, model, calibrator, threshold, or historical
result was modified.
"""
    report_path.write_text(report, encoding="utf-8")
    summary["outputs"] = {
        "status_json": str(result_path.relative_to(ROOT)).replace("\\", "/"),
        "report_md": str(report_path.relative_to(ROOT)).replace("\\", "/"),
    }
    return summary
