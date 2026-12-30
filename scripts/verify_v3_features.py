"""Phase 2 feature-extraction verification against the frozen raw master.

Reads the frozen raw master CSV read-only, recomputes every deterministically
recomputable feature using the V3 extractor, and writes measured agreement
statistics to ``results/v3/feature_verification/feature_verification_summary.json``.
No frozen input is modified.

``arg_grounding_frac`` and ``query_tool_cosine`` use the exact definitions
recovered from the original V5.2 generation notebook on 2026-12-30 and are
verified here across all 3,975 rows (grounding) and all 3,134 non-missing
cosine rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.features.embeddings import MiniLMEmbedder  # noqa: E402
from slm_toolgate.features.extractor import (  # noqa: E402
    FEATURE_EXTRACTION_STATUS,
    _normalized_tool_specs,
    _schema_features,
    _v52_extract_tool_map,
    compute_arg_grounding_frac,
    compute_argument_count_ratio,
    compute_schema_complexity,
    extract_feature_vector,
    format_bfcl_messages,
    query_text,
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


def _error_stats(
    predictions: List[Any],
    targets: List[float],
    *,
    tolerance: float = 1e-9,
) -> Dict[str, Any]:
    exact_strict = 0
    within_tolerance = 0
    finite_errs: List[float] = []
    missing_predictions = 0
    for prediction, target in zip(predictions, targets):
        if prediction is None or (isinstance(prediction, float) and math.isnan(prediction)):
            missing_predictions += 1
            finite_errs.append(1.0)
            continue
        error = abs(float(prediction) - float(target))
        finite_errs.append(error)
        if error < 1e-9:
            exact_strict += 1
        if error <= tolerance:
            within_tolerance += 1
    array = np.asarray(finite_errs, dtype=float)
    return {
        "rows_compared": len(targets),
        "tolerance": tolerance,
        "within_tolerance_matches": within_tolerance,
        "mismatches": len(targets) - within_tolerance,
        "within_tolerance_match_rate": within_tolerance / len(targets) if targets else None,
        "exact_strict_lt_1e-9": exact_strict,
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
        default=0,
        help="Number of non-missing rows used for the cosine check (0 = all).",
    )
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    frame = pd.read_csv(RAW_MASTER, low_memory=False)
    n_rows = int(len(frame))
    tools_raw = [json.loads(text) for text in frame["tools_json"].astype(str)]
    calls_list = [json.loads(text) for text in frame["parsed_calls_json"].astype(str)]
    tools_norm = [_normalized_tool_specs(tools) for tools in tools_raw]

    summary: Dict[str, Any] = {
        "audit": "v3_phase2_feature_extraction_verification",
        "raw_master": str(RAW_MASTER.relative_to(ROOT)).replace("\\", "/"),
        "raw_master_sha256": _sha256(RAW_MASTER),
        "rows": n_rows,
        "feature_status": dict(FEATURE_EXTRACTION_STATUS),
        "features": {},
        "notes": [
            "Recorded token aggregates are verified by contract tests on synthetic traces and coverage checks; the frozen raw master stores only final aggregates, not per-token log-probability/entropy traces, so independent row-level recomputation of those seven aggregates is not possible from this file.",
            "arg_grounding_frac and query_tool_cosine use the exact definitions recovered from the original V5.2 notebook (2026-12-30); all rows are checked and no approximate formulas remain.",
            "query_tool_cosine values are compared with tolerance 1e-6, reflecting float32 matrix-operation ordering differences between the original Tesla T4 run and local CPU inference; maximum observed difference is recorded below.",
        ],
    }

    # Structural counts.
    for name, computed in (
        ("num_available_tools", [len(tools) for tools in tools_raw]),
        ("num_pred_calls", [len(calls) for calls in calls_list]),
    ):
        summary["features"][name] = {
            "status": FEATURE_EXTRACTION_STATUS[name],
            "recomputed": True,
            "method": "len(parsed JSON list from frozen raw input)",
            **_error_stats(computed, frame[name].astype(float).tolist(), tolerance=1e-12),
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

    # Schema-alignment features (normalized tools to mirror live extraction).
    schema_predictions: Dict[str, List[Any]] = {
        "name_in_schema_frac": [],
        "required_coverage": [],
        "unknown_param_frac": [],
    }
    schema_targets: Dict[str, List[float]] = {key: [] for key in schema_predictions}
    for index in range(n_rows):
        values = _schema_features(calls_list[index], tools_norm[index])
        for key in schema_predictions:
            target = frame.at[index, key]
            if _is_missing(target):
                continue
            schema_predictions[key].append(values[key])
            schema_targets[key].append(float(target))
    for key in schema_predictions:
        summary["features"][key] = {
            "status": FEATURE_EXTRACTION_STATUS[key],
            "recomputed": True,
            "method": "phase5_common.compute_schema_features via _schema_features on normalized tools",
            **_error_stats(schema_predictions[key], schema_targets[key], tolerance=1e-12),
        }

    # Structural schema complexity and argument-count ratio.
    complexity_predictions: List[Any] = []
    complexity_targets: List[float] = []
    ratio_predictions: List[Any] = []
    ratio_targets: List[float] = []
    for index in range(n_rows):
        calls = calls_list[index]
        tools = tools_norm[index]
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
        **_error_stats(complexity_predictions, complexity_targets, tolerance=1e-12),
    }
    summary["features"]["argument_count_ratio"] = {
        "status": FEATURE_EXTRACTION_STATUS["argument_count_ratio"],
        "recomputed": True,
        "method": "mean len(arguments)/len(parameters.properties) over matched tools",
        **_error_stats(ratio_predictions, ratio_targets, tolerance=1e-12),
    }

    # Exact V5.2 arg_grounding_frac over all rows (missing-pattern and values).
    grounding_predictions_all: List[Optional[float]] = []
    grounding_present_pred: List[Any] = []
    grounding_present_target: List[float] = []
    grounding_missing_pattern_mismatches = 0
    for index in range(n_rows):
        prediction = compute_arg_grounding_frac(
            calls_list[index], tools_raw[index], frame.at[index, "question_json"]
        )
        grounding_predictions_all.append(prediction)
        target = frame.at[index, "arg_grounding_frac"]
        target_missing = _is_missing(target)
        if (prediction is None) != target_missing:
            grounding_missing_pattern_mismatches += 1
        if not target_missing:
            grounding_present_pred.append(prediction)
            grounding_present_target.append(float(target))
    summary["features"]["arg_grounding_frac"] = {
        "status": FEATURE_EXTRACTION_STATUS["arg_grounding_frac"],
        "recomputed": True,
        "method": "exact recovered V5.2 schema_features grounding predicate (user-only query text, normalized tool schema, scalar-leaf flattening, numeric/substring/token rule)",
        "all_rows": n_rows,
        "missing_pattern_mismatches": grounding_missing_pattern_mismatches,
        **_error_stats(grounding_present_pred, grounding_present_target, tolerance=1e-12),
    }

    # Exact V5.2 query_tool_cosine (all rows by default; deterministic limit
    # option is only for quick diagnostics).
    embedder = MiniLMEmbedder()
    started = time.perf_counter()
    cosine_target_present_mask = frame["query_tool_cosine"].notna().to_numpy()
    cosine_indices = [int(i) for i in np.where(cosine_target_present_mask)[0]]
    all_nonmissing = len(cosine_indices)
    eval_indices = (
        cosine_indices
        if not args.cosine_limit or args.cosine_limit <= 0
        else cosine_indices[: args.cosine_limit]
    )
    all_texts: List[str] = []
    eval_slices: List[Tuple[int, int]] = []
    for index in eval_indices:
        calls = calls_list[index]
        pairs: List[Tuple[str, str]] = []
        if calls:
            messages = format_bfcl_messages(
                json.loads(frame.at[index, "question_json"])
                if isinstance(frame.at[index, "question_json"], str)
                else frame.at[index, "question_json"]
            )
            query = query_text(messages)
            tool_map = _v52_extract_tool_map(tools_raw[index])
            for call in calls:
                if not isinstance(call, dict):
                    continue
                doc = tool_map.get(call.get("name"))
                if not doc:
                    continue
                pairs.append((query, doc))
        start = len(all_texts)
        for query, doc in pairs:
            all_texts.append(query)
            all_texts.append(doc)
        eval_slices.append((start, len(pairs)))
    vectors = embedder.embed(all_texts) if all_texts else np.zeros((0, 0))
    cosine_eval_predictions: List[Optional[float]] = []
    for start, n_pairs in eval_slices:
        if n_pairs == 0:
            cosine_eval_predictions.append(None)
            continue
        scores = []
        for pair_index in range(n_pairs):
            base = start + 2 * pair_index
            scores.append(float(np.dot(vectors[base], vectors[base + 1])))
        cosine_eval_predictions.append(float(np.mean(scores)))
    cosine_seconds = time.perf_counter() - started
    cosine_eval_targets = [float(frame.at[i, "query_tool_cosine"]) for i in eval_indices]
    cosine_missing_pattern_mismatches: Optional[int] = None
    if len(eval_indices) == all_nonmissing:
        cosine_missing_pattern_mismatches = 0
        for index in range(n_rows):
            target_missing = _is_missing(frame.at[index, "query_tool_cosine"])
            prediction = (
                cosine_eval_predictions[eval_indices.index(index)]
                if not target_missing
                else None
            )
            if (prediction is None) != target_missing:
                cosine_missing_pattern_mismatches += 1
    summary["features"]["query_tool_cosine"] = {
        "status": FEATURE_EXTRACTION_STATUS["query_tool_cosine"],
        "recomputed": True,
        "method": "exact recovered V5.2 add_query_tool_cosine (user-only query text and matched-tool document name/description/property key/description/type; pinned local AutoTokenizer+AutoModel MiniLM mean-pooled 256-token L2-normalized embeddings; per-call dot product averaged over matched calls)",
        "embedding_model": embedder.name,
        "embedding_max_sequence_length": embedder.max_length,
        "all_rows": n_rows,
        "missing_pattern_mismatches": cosine_missing_pattern_mismatches,
        "non_missing_rows_total": all_nonmissing,
        "evaluation_scope": "all non-missing rows"
        if len(eval_indices) == all_nonmissing
        else f"first {len(eval_indices)} non-missing rows in frozen row order (deterministic sample)",
        "evaluation_seconds": round(cosine_seconds, 3),
        **_error_stats(cosine_eval_predictions, cosine_eval_targets, tolerance=1e-6),
    }

    # Identity replay of recorded frozen values in exact feature order.
    try:
        from gate.gate_config import FEATURE_NAMES

        order = list(FEATURE_NAMES)
    except Exception:
        order = list(FEATURE_EXTRACTION_STATUS)
    replay_checked = replay_mismatch = 0
    result = None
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
        "feature_order_exact": list(result.features) == order if result is not None else False,
        "note": "Verifies exact-order pass-through identity for recorded frozen values; not an independent recomputation of token aggregates.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
