"""Run or probe the pinned live Qwen SLM-ToolGate end-to-end demo.

Local-only by default: the adapter refuses network downloads and requires local
pinned weights. On a host without CUDA/weights the script writes an honest
``BLOCKED`` status file under ``results/live_demo/`` and exits non-zero; it
never simulates generation or fabricates predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.monitoring import MonitoringStore  # noqa: E402
from slm_toolgate.services.live_demo import (  # noqa: E402
    PINNED_MODEL_ID,
    PINNED_MODEL_REVISION,
    build_adapter,
    collect_runtime_info,
    environment_status,
    prepare_output_dir,
    run_all_live_demo,
    write_json,
)
from slm_toolgate.services.production_inference import (  # noqa: E402
    ProductionInferenceService,
)


def _print_summary(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "live_demo"),
        help="Evidence directory (default: results/live_demo).",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Local pinned Qwen snapshot directory (no network downloads).",
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Only probe environment/artifact readiness and write status.json.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    status = environment_status(local_model_path=args.model_path)
    if args.status_only or status["status"] != "READY":
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "status.json", status)
        adapter = build_adapter(local_model_path=args.model_path)
        runtime_info = collect_runtime_info(
            local_model_path=args.model_path,
            adapter=adapter,
            status=status,
            out_dir=out_dir,
            live_inference_executed=False,
        )
        write_json(out_dir / "runtime_info.json", runtime_info)
        summary = {
            "status": status["status"],
            "live_inference_executed": False,
            "end_to_end_live_status": "NOT_EXECUTED",
            "blockers": status["blockers"],
            "status_path": str(out_dir / "status.json"),
            "runtime_info_path": str(out_dir / "runtime_info.json"),
            "note": (
                "No live Qwen inference was executed. This is an honest readiness "
                "probe only."
            ),
        }
        _print_summary(summary)
        if args.status_only:
            return 0
        return 2

    adapter = build_adapter(local_model_path=args.model_path)
    try:
        adapter.load()
        prepare_output_dir(out_dir, reset=True)
        service = ProductionInferenceService(
            monitoring_store=MonitoringStore(out_dir / "monitoring_events.jsonl"),
            verify_integrity=True,
        )
    except Exception as exc:
        status["status"] = "FAILED"
        status["live_inference_executed"] = False
        status["end_to_end_live_status"] = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        status["blockers"] = list(status["blockers"]) + [
            f"Live runtime initialization failed: {failure}"
        ]
        write_json(out_dir / "status.json", status)
        write_json(
            out_dir / "runtime_info.json",
            collect_runtime_info(
                local_model_path=args.model_path,
                adapter=adapter,
                status=status,
                out_dir=out_dir,
                live_inference_executed=False,
            ),
        )
        _print_summary(
            {
                "status": "FAILED",
                "live_inference_executed": False,
                "blockers": status["blockers"],
            }
        )
        return 3
    if not service.integrity_ok:
        status["status"] = "BLOCKED"
        status["live_inference_executed"] = False
        status["end_to_end_live_status"] = "NOT_EXECUTED"
        status["blockers"] = list(status["blockers"]) + [
            f"ProductionInferenceService integrity failed: {service._integrity_error}"
        ]
        write_json(out_dir / "status.json", status)
        write_json(
            out_dir / "runtime_info.json",
            collect_runtime_info(
                local_model_path=args.model_path,
                adapter=adapter,
                status=status,
                out_dir=out_dir,
                live_inference_executed=False,
            ),
        )
        _print_summary(
            {
                "status": "BLOCKED",
                "live_inference_executed": False,
                "blockers": status["blockers"],
            }
        )
        return 2
    summary = run_all_live_demo(
        service=service,
        adapter=adapter,
        out_dir=out_dir,
        reset_outputs=True,
    )
    _print_summary(
        {
            "status": summary["status"],
            "live_inference_executed": summary["live_inference_executed"],
            "end_to_end_live_status": summary["end_to_end_live_status"],
            "model": summary["model"],
            "scenarios": summary["scenarios"],
            "scenario_c": summary["scenario_c"],
            "artifacts": summary["artifacts"],
            "claims": summary["claims"],
        }
    )
    return 0 if summary["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    raise SystemExit(main())
