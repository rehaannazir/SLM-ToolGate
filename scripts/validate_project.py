"""V3 integrated validation script for code, frozen artifacts, runtime, and packaging.

Runs read-only checks and prints explicit statuses. Docker build is attempted only
when the local Docker daemon is reachable; otherwise syntax is validated and the
build is reported as unverified.
"""
from __future__ import annotations

import argparse
import compileall
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SRC), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _check(name: str, function) -> Dict[str, Any]:
    try:
        result = function()
        if isinstance(result, tuple):
            ok, detail = result
        elif isinstance(result, dict):
            ok = bool(result.get("ok", False))
            detail = result
        else:
            ok = bool(result)
            detail = ""
        return {
            "name": name,
            "ok": bool(ok),
            "status": "PASS" if ok else "FAIL",
            "detail": detail if not isinstance(detail, str) else detail,
        }
    except Exception as exc:
        return {
            "name": name,
            "ok": False,
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        }


def check_compileall() -> tuple[bool, str]:
    ok = compileall.compile_dir(str(ROOT / "src"), quiet=1, force=False)
    ok = compileall.compile_dir(str(ROOT / "scripts"), quiet=1, force=False) and ok
    return bool(ok), "Python source and scripts compile"


def check_imports() -> tuple[bool, str]:
    modules = [
        "slm_toolgate.adapters",
        "slm_toolgate.adjudication",
        "slm_toolgate.drift",
        "slm_toolgate.execution",
        "slm_toolgate.features",
        "slm_toolgate.monitoring",
        "slm_toolgate.registry",
        "slm_toolgate.research",
        "slm_toolgate.security",
        "slm_toolgate.services.production_inference",
        "slm_toolgate.services.v3_service",
    ]
    importlib.invalidate_caches()
    for name in modules:
        importlib.import_module(name)
    return True, f"{len(modules)} V3 modules import"


def check_repository() -> tuple[bool, Any]:
    from repo_checks import run_all_checks

    checks = run_all_checks(skip_artifact_checks=False)
    failures = [check for check in checks if not check["ok"]]
    return not failures, {
        "checks": [
            {"name": check["name"], "ok": check["ok"], "detail": check["detail"]}
            for check in checks
        ],
        "passed": len(checks) - len(failures),
        "total": len(checks),
    }


def check_registry() -> tuple[bool, Any]:
    from slm_toolgate.registry import verify_registry

    result = verify_registry()
    return bool(result["ok"]), result


def check_stage3() -> tuple[bool, Any]:
    path = (
        ROOT
        / "results"
        / "v3"
        / "stage3_repeated_splits"
        / "repeated_split_summary.json"
    )
    if not path.exists():
        return False, f"missing {path.relative_to(ROOT)}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    overall = payload.get("overall", {})
    ok = overall.get("status") == "COMPLETE" and int(overall.get("n_splits", 0)) >= 500
    return ok, {
        "status": overall.get("status"),
        "n_splits": overall.get("n_splits"),
        "mean_lambda": (overall.get("lambda_selected") or {}).get("mean"),
    }


def check_adjudication() -> tuple[bool, Any]:
    from slm_toolgate.adjudication import AdjudicationService

    service = AdjudicationService(ROOT)
    template = service.template_path("pilot_review_template.csv")
    register = ROOT / "adjudication" / "register.csv"
    ok = template.exists() and register.exists()
    return ok, {
        "template": template.exists(),
        "register": register.exists(),
        "label_files": len(service.all_label_files()),
        "human_labels_present": len(service.all_label_files()) > 0,
    }


def check_feature_extractor() -> tuple[bool, Any]:
    from slm_toolgate.features import FeatureExtractor, StaticEmbedder
    from slm_toolgate.features.extractor import compute_argument_count_ratio, compute_schema_complexity

    tools = [
        {
            "name": "sample_tool",
            "description": "Look up a city temperature.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["city"],
            },
        }
    ]
    calls = [{"name": "sample_tool", "arguments": {"city": "Paris", "unit": "C"}}]
    schema_complexity = compute_schema_complexity(calls, tools)
    ratio = compute_argument_count_ratio(calls, tools)
    extractor = FeatureExtractor(embedder=StaticEmbedder())
    result = extractor.extract(
        {
            "question": "What is the temperature in Paris in Celsius?",
            "tools": tools,
            "parsed_calls": calls,
        },
        include_semantic=True,
    )
    ok = (
        schema_complexity is not None
        and schema_complexity > 0
        and ratio == 1.0
        and len(result.features) == 18
        and result.features.get("num_pred_calls") == 1
        and result.features.get("name_in_schema_frac") == 1.0
        and result.features.get("required_coverage") == 1.0
        and result.features.get("schema_complexity") is not None
        and abs(float(result.features.get("schema_complexity")) - schema_complexity) < 1e-12
        and result.extraction_status.get("arg_grounding_frac") == "COMPLETE"
        and result.extraction_status.get("query_tool_cosine") == "COMPLETE"
        and all(
            status == "COMPLETE"
            for status in result.extraction_status.values()
        )
    )
    return bool(ok), {
        "feature_count": len(result.features),
        "schema_complexity": schema_complexity,
        "argument_count_ratio": ratio,
    }


def check_runtime_profiles() -> tuple[bool, Any]:
    from slm_toolgate.security import load_runtime_profiles

    profiles = load_runtime_profiles()
    ok = {"local_demo", "staging_controlled", "production_restricted"}.issubset(profiles)
    return ok, {name: profile.as_dict()["allow_tool_execution"] for name, profile in profiles.items()}


def check_docker_syntax() -> Dict[str, Any]:
    import yaml

    errors: List[str] = []
    dockerfile = ROOT / "Dockerfile"
    compose = ROOT / "docker-compose.yml"
    ignore = ROOT / ".dockerignore"
    healthcheck = ROOT / "scripts" / "healthcheck.py"
    for path in (dockerfile, compose, ignore, healthcheck):
        if not path.exists():
            errors.append(f"missing {path.name}")
    if dockerfile.exists():
        text = dockerfile.read_text(encoding="utf-8")
        for required in ("FROM ", "USER ", "HEALTHCHECK ", "CMD "):
            if required not in text:
                errors.append(f"Dockerfile missing {required.strip()}")
    compose_data = None
    if compose.exists():
        try:
            compose_data = yaml.safe_load(compose.read_text(encoding="utf-8"))
            if not isinstance(compose_data, dict) or "services" not in compose_data:
                errors.append("compose file has no services mapping")
        except Exception as exc:
            errors.append(f"compose YAML parse failed: {exc}")
    docker_cli = shutil.which("docker")
    daemon_reachable = False
    if docker_cli:
        probe = subprocess.run(
            [docker_cli, "info", "--format", "{{json .ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        daemon_reachable = probe.returncode == 0
    status = "SYNTAX_VALIDATED_BUILD_UNVERIFIED"
    if errors:
        status = "FAILED"
    return {
        "ok": not errors,
        "status": status,
        "errors": errors,
        "docker_cli": docker_cli,
        "daemon_reachable": daemon_reachable,
        "build_executed": False,
        "note": (
            "Docker daemon reachable; build not attempted by default. Use --docker-build."
            if daemon_reachable
            else "Docker CLI/daemon unavailable; build could not be validated on this host."
        ),
    }


def check_fresh_inference(full: bool) -> tuple[bool, Any]:
    from slm_toolgate.services.inference_service import (
        run_fresh_inference,
        verify_all_locked_test_predictions,
    )

    if full:
        result = verify_all_locked_test_predictions()
        return bool(result["ok"]), result
    outcome = run_fresh_inference("java_10")
    ok = (
        outcome.decision == "EXECUTE"
        and outcome.decision_matches
        and outcome.probabilities_match
        and outcome.integrity_ok
    )
    return ok, {
        "record_id": "java_10",
        "decision": outcome.decision,
        "calibrated_probability": outcome.calibrated_probability,
        "decision_matches": outcome.decision_matches,
        "probabilities_match": outcome.probabilities_match,
        "integrity_ok": outcome.integrity_ok,
    }


def check_packaging_metadata() -> tuple[bool, Any]:
    import tomllib

    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = payload.get("project", {})
    packages = payload.get("tool", {}).get("setuptools", {}).get("packages", [])
    required = {
        "slm_toolgate.adapters",
        "slm_toolgate.adjudication",
        "slm_toolgate.drift",
        "slm_toolgate.execution",
        "slm_toolgate.features",
        "slm_toolgate.monitoring",
        "slm_toolgate.registry",
        "slm_toolgate.research",
        "slm_toolgate.security",
    }
    allowed_versions = {"4.0.0rc1", "4.0.0-rc.1", "4.0.0"}
    ok = project.get("version") in allowed_versions and required.issubset(set(packages))
    return bool(ok), {"version": project.get("version"), "package_count": len(packages)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--full-inference", action="store_true", default=True)
    parser.add_argument("--quick-inference", action="store_true")
    parser.add_argument("--docker-build", action="store_true")
    args = parser.parse_args()
    results: List[Dict[str, Any]] = []
    results.append(_check("compileall", check_compileall))
    results.append(_check("v3_imports", check_imports))
    results.append(_check("repository_checks", check_repository))
    results.append(_check("model_registry", check_registry))
    results.append(_check("stage3_repeated_splits", check_stage3))
    results.append(_check("adjudication_infrastructure", check_adjudication))
    results.append(_check("feature_extractor", check_feature_extractor))
    results.append(_check("runtime_profiles", check_runtime_profiles))
    docker = check_docker_syntax()
    docker.setdefault("name", "docker_assets")
    docker.setdefault("detail", docker.get("status", ""))
    if args.docker_build and docker["daemon_reachable"]:
        process = subprocess.run(
            [docker["docker_cli"], "build", "-t", "slm-toolgate:4.0.0rc1-local", str(ROOT)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        docker["build_executed"] = True
        docker["build_returncode"] = process.returncode
        docker["build_tail"] = (process.stdout + process.stderr)[-2000:]
        docker["ok"] = process.returncode == 0 and docker["ok"]
        docker["status"] = "BUILD_PASS" if process.returncode == 0 else "BUILD_FAILED"
    results.append(docker)
    results.append(
        _check(
            "fresh_inference",
            lambda: check_fresh_inference(not args.quick_inference),
        )
    )
    results.append(_check("packaging_metadata", check_packaging_metadata))
    passed = sum(1 for item in results if item["ok"])
    payload = {
        "status": "COMPLETE" if passed == len(results) else "FAILED",
        "checks_passed": passed,
        "checks_total": len(results),
        "checks": results,
        "environment": {
            "python": sys.version.split()[0],
            "platform": os.name,
            "profile": os.environ.get("SLM_TOOLGATE_PROFILE", "local_demo"),
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        for item in results:
            detail = item.get("detail", item.get("status", ""))
            if isinstance(detail, (dict, list)):
                detail = json.dumps(detail, default=str)
            print(f"[{item['status']}] {item['name']}: {str(detail)[:240]}")
        print(f"\n[{payload['status']}] {passed}/{len(results)} validation checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
