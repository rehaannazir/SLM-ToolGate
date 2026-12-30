"""Phase 2 feature-extraction verification against the frozen raw master.

Reads the frozen raw master CSV read-only, recomputes every deterministically
recomputable feature using the V3 extractor, and writes measured agreement
statistics to ``results/v3/feature_verification/feature_verification_summary.json``.
No frozen input is modified and no approximate feature is relabelled as exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.features.embeddings import MiniLMEmbedder  # noqa: E402
from slm_toolgate.features.extractor import (  # noqa: E402
    FEATURE_EXTRACTION_STATUS,
    _matched_tools,
    _schema_features,
    compute_arg_grounding_frac,
    compute_argument_count_ratio,
    compute_schema_complexity,
    extract_feature_vector,
    question_text,
)

RAW_MASTER = ROOT / "data" / "raw" / "BFCL_ML_Project_V5_2" / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
OUT_PATH = ROOT / "results" / "v3" / "feature_verification" / "feature_verification_summary.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA


def _error_stats(predictions: List[Any], targets: List[float]) -> Dict[str, Any]:
    exact = 0
    finite_errs = []
    missing_predictions = 0
    for prediction, target in zip(predictions, targets):
        if prediction is None or (isinstance(prediction, float) and math.isnan(prediction)):
            missing_predictions += 1
            finite_errs.append(1.0)
            continue
        error = abs(float(prediction) - float(target))
        finite_errs.append(error)
        if error < 1e-9:
            exact += 1
    array = np.asarray(finite_errs, dtype=float)
    return {
        "rows_compared": len(targets),
        "exact_matches": exact,
        "mismatches": len(targets) - exact,
        "exact_match_rate": exact / len(targets) if targets else None,
        "missing_predictions": missing_predictions,
        "mae": float(array.mean()) if len(array) else None,
        "max_abs_error": float(array.max()) if len(array) else None,
        "p95_abs_error": float(np.percentile(array, 95)) if len(array) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cosine-limit",
        type=int,
        default=250,
        help="Number of non-missing rows used for the deterministic cosine row-order sample (0 = all).",
    )
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    frame = pd.read_csv(RAW_MASTER, low_memory=False)
    n_rows = int(len(frame))
    summary: Dict[str, Any] = {
        "audit": "v3_phase2_feature_extraction_verification",
        "raw_master": str(RAW_MASTER.relative_to(ROOT)).replace("\\", "/"),
        "raw_master_sha256": _sha256(RAW_MASTER),
        "rows": n_rows,
        "feature_status": dict(FEATURE_EXTRACTION_STATUS),
        "features": {},
        "notes": [
            "Recorded token aggregates are verified by contract tests on synthetic traces and coverage checks; the frozen raw master stores only final aggregates, not per-token log-probability/entropy traces, so independent row-level recomputation of those seven aggregates is not possible from this file.",
            "arg_grounding_frac and query_tool_cosine remain PARTIAL approximations; measured errors against frozen recorded values are reported below and they are blocked fail-closed from live frozen RiskGate evaluation.",
        ],
    }

    tools_list = [json.loads(text) for text in frame["tools_json"].astype(str)]
    calls_list = [json.loads(text) for text in frame["parsed_calls_json"].astype(str)]

    # Structural counts / recorded-only token metadata.
    for name, computed in (
        ("num_available_tools", [len(tools) for tools in tools_list]),
        ("num_pred_calls", [len(calls) for calls in calls_list]),
    ):
        targets = frame[name].astype(float).tolist()
        stats = _error_stats(computed, targets)
        summary["features"][name] = {
            "status": FEATURE_EXTRACTION_STATUS[name],
            "recomputed": True,
            "method": "len(parsed JSON list from frozen raw input)",
            **stats,
        }
    for name in ("prompt_token_len", "gen_token_len"):
        series = frame[name].dropna().astype(float)
        summary["features"][name] = {
            "status": FEATURE_EXTRACTION_STATUS[name],
            "recomputed": False,
            "recorded_non_missing": int(series.size),
            "recorded_min": float(series.min()),
            "recorded_max": float(series.max()),
            "method": "exact generation metadata field; live extraction takes trace metadata verbatim",
        }
    for name in (
        "mean_log_prob",
        "min_token_prob",
        "mean_entropy",
        "max_entropy",
        "mean_margin",
        "name_mean_log_prob",
        "args_mean_log_prob",
    ):
        series = frame[name].dropna().astype(float)
        summary["features"][name] = {
            "status": FEATURE_EXTRACTION_STATUS[name],
            "recomputed": False,
            "recorded_non_missing": int(series.size),
            "recorded_missing": int(n_rows - series.size),
            "recorded_min": float(series.min()),
            "recorded_max": float(series.max()),
            "method": "exact aggregate of real token trace statistics; trace absent from raw master",
        }

    # Schema-alignment features.
    schema_predictions: Dict[str, List[Any]] = {
        "name_in_schema_frac": [],
        "required_coverage": [],
        "unknown_param_frac": [],
    }
    schema_targets: Dict[str, List[float]] = {key: [] for key in schema_predictions}
    for index in range(n_rows):
        values = _schema_features(calls_list[index], tools_list[index])
        for key in schema_predictions:
            target = frame.at[index, key]
            if _is_missing(target):
                continue
            schema_predictions[key].append(values[key])
            schema_targets[key].append(float(target))
    for key in schema_predictions:
        stats = _error_stats(schema_predictions[key], schema_targets[key])
        summary["features"][key] = {
            "status": FEATURE_EXTRACTION_STATUS[key],
            "recomputed": True,
            "method": "phase5_common.compute_schema_features via _schema_features",
            **stats,
        }

    # Structural schema complexity and argument-count ratio.
    complexity_predictions: List[Any] = []
    complexity_targets: List[float] = []
    ratio_predictions: List[Any] = []
    ratio_targets: List[float] = []
    for index in range(n_rows):
        calls = calls_list[index]
        tools = tools_list[index]
        if not _is_missing(frame.at[index, "schema_complexity"]):
            complexity_predictions.append(compute_schema_complexity(calls, tools))
            complexity_targets.append(float(frame.at[index, "schema_complexity"]))
        if not _is_missing(frame.at[index, "argument_count_ratio"]):
            ratio_predictions.append(compute_argument_count_ratio(calls, tools))
            ratio_targets.append(float(frame.at[index, "argument_count_ratio"]))
    summary["features"]["schema_complexity"] = {
        "status": FEATURE_EXTRACTION_STATUS["schema_complexity"],
        "recomputed": True,
        "method": "mean ln(1 + props + 2*required + enum + maxdepth) over matched tools",
        **_error_stats(complexity_predictions, complexity_targets),
    }
    summary["features"]["argument_count_ratio"] = {
        "status": FEATURE_EXTRACTION_STATUS["argument_count_ratio"],
        "recomputed": True,
        "method": "mean len(arguments)/len(parameters.properties) over matched tools",
        **_error_stats(ratio_predictions, ratio_targets),
    }

    # Partial: arg grounding.
    grounding_predictions: List[Any] = []
    grounding_targets: List[float] = []
    empty_denominator_targets: Dict[str, int] = {}
    for index in range(n_rows):
        target = frame.at[index, "arg_grounding_frac"]
        if _is_missing(target):
            continue
        prediction = compute_arg_grounding_frac(
            calls_list[index], tools_list[index], frame.at[index, "question_json"]
        )
        grounding_predictions.append(prediction)
        grounding_targets.append(float(target))
        if prediction is None:
            key = str(float(target))
            empty_denominator_targets[key] = empty_denominator_targets.get(key, 0) + 1
    summary["features"]["arg_grounding_frac"] = {
        "status": FEATURE_EXTRACTION_STATUS["arg_grounding_frac"],
        "recomputed": True,
        "method": "matched-tool schema + all-question-message text grounding heuristic",
        "no_value_predicted_returns_none_target_distribution": empty_denominator_targets,
        **_error_stats(grounding_predictions, grounding_targets),
    }

    # Partial: query-tool cosine (deterministic row-order sample or full).
    cosine_indices = [
        int(index)
        for index in frame.index[frame["query_tool_cosine"].notna().to_numpy()]
    ]
    if args.cosine_limit and args.cosine_limit > 0:
        cosine_indices = cosine_indices[: args.cosine_limit]
    embedder = MiniLMEmbedder()
    started = time.perf_counter()
    cosine_predictions: List[Any] = []
    cosine_targets: List[float] = []
    # Batched computation of the exact documented formula (query_text vs JSON
    # of each matched tool, normalized cosine, mean over matched tools).
    batch_size = 128
    for start in range(0, len(cosine_indices), batch_size):
        batch_indices = cosine_indices[start : start + batch_size]
        query_texts: List[str] = []
        tool_groups: List[List[str]] = []
        for index in batch_indices:
            query_text = question_text(frame.at[index, "question_json"])
            matched = _matched_tools(calls_list[index], tools_list[index])
            query_texts.append(query_text)
            tool_groups.append(
                [json.dumps(dict(tool), ensure_ascii=False) for tool in matched]
            )
        all_texts: List[str] = []
        offsets: List[Tuple[int, int]] = []
        for query_text, tool_texts in zip(query_texts, tool_groups):
            offset = len(all_texts)
            all_texts.append(query_text)
            all_texts.extend(tool_texts)
            offsets.append((offset, len(tool_texts)))
        vectors = embedder.embed(all_texts)
        for position, ((offset, n_tools), index) in enumerate(
            zip(offsets, batch_indices)
        ):
            if n_tools == 0:
                prediction = None
            else:
                query_vector = vectors[offset]
                query_norm = float(np.linalg.norm(query_vector))
                cosines = []
                for tool_offset in range(offset + 1, offset + 1 + n_tools):
                    vector = vectors[tool_offset]
                    norm = float(np.linalg.norm(vector))
                    if norm > 0 and query_norm > 0:
                        cosines.append(
                            float(np.dot(query_vector, vector) / (query_norm * norm))
                        )
                prediction = float(np.mean(cosines)) if cosines else None
            cosine_predictions.append(prediction)
            cosine_targets.append(float(frame.at[index, "query_tool_cosine"]))
    cosine_seconds = time.perf_counter() - started
    summary["features"]["query_tool_cosine"] = {
        "status": FEATURE_EXTRACTION_STATUS["query_tool_cosine"],
        "recomputed": True,
        "method": "batched exact application of documented formula: all-message query text vs matched-tool JSON, local all-MiniLM-L6-v2 normalized cosine mean",
        "embedding_model": embedder.name,
        "evaluation_scope": "all non-missing rows"
        if len(cosine_indices) == int(frame["query_tool_cosine"].notna().sum())
        else f"first {len(cosine_indices)} non-missing rows in frozen row order (deterministic sample)",
        "evaluation_seconds": round(cosine_seconds, 3),
        **_error_stats(cosine_predictions, cosine_targets),
    }

    # Identity replay: extractor returns recorded frozen values unchanged in exact
    # feature order when prefer_recorded_values=True (no semantic embedding).
    try:
        from gate.gate_config import FEATURE_NAMES

        order = list(FEATURE_NAMES)
    except Exception:
        order = list(FEATURE_EXTRACTION_STATUS)
    replay_checked = replay_mismatch = 0
    for index in range(n_rows):
        record = frame.iloc[index].to_dict()
        result = extract_feature_vector(
            record,
            include_semantic=False,
            prefer_recorded_values=True,
        )
        for name in order:
            raw = record[name]
            expected = None if _is_missing(raw) else (
                int(raw)
                if name
                in {
                    "prompt_token_len",
                    "gen_token_len",
                    "num_available_tools",
                    "num_pred_calls",
                }
                else float(raw)
            )
            actual = result.features[name]
            if expected is None:
                if actual is not None:
                    replay_mismatch += 1
            elif actual is None or abs(float(actual) - float(expected)) > 1e-12:
                replay_mismatch += 1
            replay_checked += 1
    summary["recorded_value_replay_identity"] = {
        "rows": n_rows,
        "cell_checks": replay_checked,
        "mismatches": replay_mismatch,
        "feature_order_exact": list(result.features) == order,
        "note": "Verifies exact-order pass-through identity for recorded frozen values; not an independent recomputation of token aggregates.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
