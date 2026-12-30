"""Exact-schema 18-feature extraction with explicit verification statuses.

Feature status legend (six-status V3 vocabulary):
* COMPLETE - implemented and verified exactly against frozen raw values where
  source inputs are available.
* PARTIAL - deterministic implementation exists, but the original
  feature-generation source is absent and benchmark verification is not exact
  for every row; documented approximation only.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:  # Source checkout: use the frozen Phase 5 definition directly.
    from phase5_common import compute_schema_features
except ModuleNotFoundError:  # Installed wheel fallback (no top-level scripts).
    compute_schema_features = None  # type: ignore[assignment]

from .embeddings import EmbeddingBackend, EmbeddingUnavailableError, MiniLMEmbedder


def _compute_schema_features_compat(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Exact copy of frozen ``phase5_common.compute_schema_features``.

    Used only when the package is imported from an installed wheel where the
    top-level frozen Phase 5 script is not on ``sys.path``. In the repository
    source tree the frozen function itself is called.
    """
    tool_map = {
        str(t.get("name")): (t.get("parameters") or {}) for t in tools
    }
    if not calls:
        return {
            "name_in_schema_frac": 0.0,
            "required_coverage": 0.0,
            "unknown_param_frac": 0.0,
        }
    name_hits = 0
    required_covs: List[float] = []
    unknown_fracs: List[float] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = str(call.get("name"))
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, Mapping):
            args = {}
        if name in tool_map:
            name_hits += 1
            params = tool_map[name] if isinstance(tool_map[name], Mapping) else {}
            props = params.get("properties") or {}
            if not isinstance(props, Mapping):
                props = {}
            required = params.get("required") or []
            if required:
                covered = sum(1 for key in required if key in args)
                required_covs.append(float(covered / len(required)))
            else:
                required_covs.append(1.0)
            total_args = len(args)
            unknown = sum(1 for key in args if key not in props)
            if total_args:
                unknown_fracs.append(float(unknown / total_args))
            else:
                unknown_fracs.append(0.0)
        else:
            required_covs.append(0.0)
            unknown_fracs.append(1.0)
    n_calls = len(calls)
    return {
        "name_in_schema_frac": float(name_hits / n_calls),
        "required_coverage": float(np.mean(required_covs)) if required_covs else 0.0,
        "unknown_param_frac": float(np.mean(unknown_fracs)) if unknown_fracs else 0.0,
    }


def _schema_features(
    calls: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> Dict[str, float]:
    function = compute_schema_features or _compute_schema_features_compat
    return function(calls, tools)

FEATURE_EXTRACTION_STATUS: Dict[str, str] = {
    "prompt_token_len": "COMPLETE",
    "gen_token_len": "COMPLETE",
    "num_available_tools": "COMPLETE",
    "num_pred_calls": "COMPLETE",
    "mean_log_prob": "COMPLETE",
    "min_token_prob": "COMPLETE",
    "mean_entropy": "COMPLETE",
    "max_entropy": "COMPLETE",
    "mean_margin": "COMPLETE",
    "name_mean_log_prob": "COMPLETE",
    "args_mean_log_prob": "COMPLETE",
    "name_in_schema_frac": "COMPLETE",
    "required_coverage": "COMPLETE",
    "unknown_param_frac": "COMPLETE",
    "arg_grounding_frac": "PARTIAL",
    "schema_complexity": "COMPLETE",
    "argument_count_ratio": "COMPLETE",
    "query_tool_cosine": "PARTIAL",
}

STRUCTURAL_MISSING_FEATURES = (
    "schema_complexity",
    "argument_count_ratio",
    "query_tool_cosine",
)

_ALNUM_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?")
_NUMERIC_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_STOPWORDS = {
    "the", "and", "for", "with", "of", "to", "a", "an", "in", "on", "at", "is",
    "are", "be", "or", "it", "this", "that", "from", "by", "as", "your", "you",
    "me", "my", "i", "we", "can", "will", "would", "please", "need", "want",
    "use", "using",
}


@dataclass(frozen=True)
class TokenStep:
    """One generated token statistic (natural-log probability)."""

    token: str
    log_prob: float
    entropy: Optional[float] = None
    margin: Optional[float] = None
    kind: Optional[str] = None  # "name" | "args" | "other" | None


@dataclass(frozen=True)
class GenerationTrace:
    """Token-level generation information needed by the 18-feature extractor."""

    prompt_token_len: int
    token_steps: Tuple[TokenStep, ...] = ()
    gen_token_len: Optional[int] = None
    raw_response: Optional[str] = None

    def as_token_rows(self) -> List[Dict[str, Any]]:
        return [
            {
                "token": step.token,
                "log_prob": float(step.log_prob),
                "entropy": None if step.entropy is None else float(step.entropy),
                "margin": None if step.margin is None else float(step.margin),
                "kind": step.kind,
            }
            for step in self.token_steps
        ]


@dataclass
class FeatureExtractionResult:
    """Exact-order feature mapping plus provenance and quality metadata."""

    features: Dict[str, Optional[float]]
    extraction_status: Dict[str, str] = field(
        default_factory=lambda: dict(FEATURE_EXTRACTION_STATUS)
    )
    approximations: Tuple[str, ...] = ("arg_grounding_frac", "query_tool_cosine")
    warnings: List[str] = field(default_factory=list)

    def as_vector(self) -> Dict[str, Optional[float]]:
        return dict(self.features)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "features": dict(self.features),
            "extraction_status": dict(self.extraction_status),
            "approximations": list(self.approximations),
            "warnings": list(self.warnings),
        }


def _parse_json_value(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    if value is pd.NA:
        return default
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return default
        try:
            return json.loads(text)
        except Exception:
            return default
    return default


def parse_question_messages(question: Any) -> List[Dict[str, Any]]:
    parsed = _parse_json_value(question, [])
    messages: List[Dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict) and "role" in node and "content" in node:
            messages.append(node)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(parsed)
    return messages


def question_text(question: Any) -> str:
    """Join all message contents (including system context when present)."""
    messages = parse_question_messages(question)
    if messages:
        return " ".join(str(message.get("content", "")) for message in messages)
    if isinstance(question, str):
        return question
    try:
        return json.dumps(question, ensure_ascii=False)
    except Exception:
        return str(question)


def _normalise_for_tokens(text: Any) -> str:
    value = str(text).lower()
    value = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", value)
    return value


def _tokens(value: Any) -> List[str]:
    return _ALNUM_TOKEN_RE.findall(_normalise_for_tokens(value))


def _has_alnum(value: Any) -> bool:
    return bool(re.search(r"[a-z0-9]", str(value).lower()))


def _flatten_argument_values(value: Any, output: List[Any]) -> None:
    """Flatten JSON-scalar leaves; exclude null and booleans matching frozen denominator."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, dict):
        for item in value.values():
            _flatten_argument_values(item, output)
    elif isinstance(value, list):
        for item in value:
            _flatten_argument_values(item, output)
    else:
        output.append(value)


def _number_value(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, str):
        text = value.strip().lower().replace(",", "")
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            try:
                return float(text)
            except ValueError:
                return None
    return None


def _tool_schema_text(tool: Mapping[str, Any]) -> str:
    """Text representation used by the documented grounding/cosine approximation."""
    parts = [str(tool.get("name", "")), str(tool.get("description", ""))]

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("description"), str):
                parts.append(node["description"])
            properties = node.get("properties")
            if isinstance(properties, dict):
                for key, child in properties.items():
                    parts.append(str(key))
                    walk(child)
            if isinstance(node.get("items"), dict):
                walk(node["items"])
            if isinstance(node.get("enum"), list):
                parts.extend(str(item) for item in node["enum"])
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(tool.get("parameters") or {})
    return " ".join(part for part in parts if part)


def _call_arguments(call: Mapping[str, Any]) -> Dict[str, Any]:
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except Exception:
            parsed = {}
        args = parsed
    return dict(args) if isinstance(args, Mapping) else {}


def _matched_tools(
    calls: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> List[Mapping[str, Any]]:
    tool_map = {
        str(tool.get("name")): tool
        for tool in tools
        if isinstance(tool, Mapping)
    }
    matched: List[Mapping[str, Any]] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = str(call.get("name"))
        if name in tool_map:
            matched.append(tool_map[name])
    return matched


def _schema_score(parameters: Mapping[str, Any]) -> float:
    """Frozen structural schema score (verified 3,134/3,134 on frozen rows)."""
    stats = {"props": 0, "req": 0, "enum": 0, "maxdepth": 0}

    def walk(node: Any, depth: int) -> None:
        if not isinstance(node, dict):
            return
        properties = node.get("properties")
        if isinstance(properties, dict) and properties:
            stats["props"] += len(properties)
            child_depth = depth + 1
            stats["maxdepth"] = max(stats["maxdepth"], child_depth)
            for child in properties.values():
                walk(child, child_depth)
        required = node.get("required")
        if isinstance(required, list):
            stats["req"] += len(required)
        enum = node.get("enum")
        if isinstance(enum, list):
            stats["enum"] += len(enum)
        items = node.get("items")
        if isinstance(items, dict):
            child_depth = depth + 1
            stats["maxdepth"] = max(stats["maxdepth"], child_depth)
            walk(items, child_depth)
        elif isinstance(items, list):
            for item in items:
                child_depth = depth + 1
                stats["maxdepth"] = max(stats["maxdepth"], child_depth)
                walk(item, child_depth)
        for keyword in ("anyOf", "oneOf", "allOf"):
            variants = node.get(keyword)
            if isinstance(variants, list):
                for variant in variants:
                    walk(variant, depth + 1)

    walk(parameters or {}, 0)
    return float(
        1
        + stats["props"]
        + 2 * stats["req"]
        + stats["enum"]
        + stats["maxdepth"]
    )


def compute_schema_complexity(
    calls: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> Optional[float]:
    """Mean ln(schema_score) over matched-name calls; None when none matched."""
    matched = _matched_tools(calls, tools)
    if not matched:
        return None
    values = []
    for tool in matched:
        parameters = tool.get("parameters") or {}
        score = _schema_score(parameters if isinstance(parameters, Mapping) else {})
        values.append(math.log(max(score, 1.0)))
    return float(np.mean(values))


def compute_argument_count_ratio(
    calls: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> Optional[float]:
    """Mean len(arguments)/len(parameters.properties) for matched-name calls."""
    tool_map = {
        str(tool.get("name")): tool
        for tool in tools
        if isinstance(tool, Mapping)
    }
    ratios: List[float] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = str(call.get("name"))
        if name not in tool_map:
            continue
        parameters = tool_map[name].get("parameters") or {}
        properties = (
            parameters.get("properties") if isinstance(parameters, Mapping) else None
        )
        count = len(properties) if isinstance(properties, Mapping) else 0
        arguments = _call_arguments(call)
        ratios.append(len(arguments) / count if count > 0 else 0.0)
    if not ratios:
        return None
    return float(np.mean(ratios))


def compute_arg_grounding_frac(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    question: Any,
) -> Optional[float]:
    """Heuristic value-grounding fraction (PARTIAL reconstruction).

    Denominator matches the frozen scalar-leaf convention exactly (null/boolean
    leaves excluded and values without alphanumeric content dropped). The
    numerator predicate is a deterministic approximation using question text,
    matched-tool schema text, numeric normalization, and substring/token hits;
    it is not claimed to reproduce every frozen value.
    """
    values: List[Any] = []
    for call in calls:
        if isinstance(call, Mapping):
            _flatten_argument_values(_call_arguments(call), values)
    values = [value for value in values if _has_alnum(value)]
    if not values:
        return None
    matched = _matched_tools(calls, tools)
    context = question_text(question)
    if matched:
        context = context + " " + " ".join(_tool_schema_text(tool) for tool in matched)
    context_lower = context.lower()
    context_tokens = set(_tokens(context))
    context_numbers = [
        numeric
        for numeric in (_number_value(item) for item in _NUMERIC_RE.findall(context))
        if numeric is not None
    ]
    grounded = 0
    for value in values:
        text = str(value).lower().strip()
        if text and text in context_lower:
            grounded += 1
            continue
        numeric = _number_value(value)
        if numeric is not None:
            if any(
                abs(candidate - numeric) <= 1e-9
                or (numeric != 0 and abs(candidate / numeric - 1.0) <= 1e-4)
                for candidate in context_numbers
            ):
                grounded += 1
                continue
        value_tokens = [token for token in _tokens(value) if token not in _STOPWORDS]
        if value_tokens and all(token in context_tokens for token in value_tokens):
            grounded += 1
    return float(grounded / len(values))


def compute_query_tool_cosine(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    question: Any,
    *,
    embedder: Optional[EmbeddingBackend] = None,
) -> Optional[float]:
    """Documented approximation of query-tool cosine (PARTIAL reconstruction).

    Uses the local MiniLM embedding model with a JSON-serialized matched tool
    and full message text; returns None when no call matches a tool or when the
    local embedding model is unavailable.
    """
    matched = _matched_tools(calls, tools)
    if not matched:
        return None
    embedder = embedder or MiniLMEmbedder()
    query = question_text(question)
    tool_texts = [json.dumps(dict(tool), ensure_ascii=False) for tool in matched]
    try:
        vectors = embedder.embed([query] + tool_texts)
    except EmbeddingUnavailableError:
        return None
    query_vector = vectors[0]
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 0:
        return None
    cosines = []
    for vector in vectors[1:]:
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            continue
        cosines.append(float(np.dot(query_vector, vector) / (query_norm * norm)))
    return float(np.mean(cosines)) if cosines else None


def token_statistics_from_trace(
    trace: GenerationTrace,
) -> Dict[str, Optional[float]]:
    """Compute token feature aggregates from a live generation trace."""
    steps = list(trace.token_steps)
    if not steps:
        return {
            "gen_token_len": trace.gen_token_len,
            "mean_log_prob": None,
            "min_token_prob": None,
            "mean_entropy": None,
            "max_entropy": None,
            "mean_margin": None,
            "name_mean_log_prob": None,
            "args_mean_log_prob": None,
        }
    log_probs = [float(step.log_prob) for step in steps]
    entropies = [step.entropy for step in steps if step.entropy is not None]
    margins = [step.margin for step in steps if step.margin is not None]
    name_lps = [
        float(step.log_prob)
        for step in steps
        if step.kind == "name" and step.log_prob is not None
    ]
    args_lps = [
        float(step.log_prob)
        for step in steps
        if step.kind == "args" and step.log_prob is not None
    ]
    return {
        "gen_token_len": int(
            trace.gen_token_len if trace.gen_token_len is not None else len(steps)
        ),
        "mean_log_prob": float(np.mean(log_probs)),
        "min_token_prob": float(math.exp(min(log_probs))),
        "mean_entropy": float(np.mean(entropies)) if entropies else None,
        "max_entropy": float(np.max(entropies)) if entropies else None,
        "mean_margin": float(np.mean(margins)) if margins else None,
        "name_mean_log_prob": float(np.mean(name_lps)) if name_lps else None,
        "args_mean_log_prob": float(np.mean(args_lps)) if args_lps else None,
    }


def extract_feature_vector(
    record: Mapping[str, Any],
    *,
    trace: Optional[GenerationTrace] = None,
    embedder: Optional[EmbeddingBackend] = None,
    prefer_recorded_values: bool = False,
    include_semantic: bool = True,
) -> FeatureExtractionResult:
    """Extract the exact 18 Configuration C features from a structured record.

    ``record`` may contain raw fields (``question_json``/``question``,
    ``tools_json``/``tools``, ``parsed_calls_json``/``parsed_calls``) and/or
    already-aggregated recorded features. When ``prefer_recorded_values`` is
    true, present recorded frozen feature values are used verbatim for replay
    verification; live extraction uses only structured inputs plus ``trace``.
    """
    try:
        from gate.gate_config import FEATURE_NAMES
    except ModuleNotFoundError:  # installed wheel without top-level gate package
        FEATURE_NAMES = tuple(FEATURE_EXTRACTION_STATUS)

    tools = _parse_json_value(
        record.get("tools_json", record.get("tools")), []
    )
    calls = _parse_json_value(
        record.get(
            "parsed_calls_json",
            record.get("parsed_calls", record.get("calls")),
        ),
        [],
    )
    tools = tools if isinstance(tools, list) else []
    calls = calls if isinstance(calls, list) else []
    question = record.get("question_json", record.get("question"))

    warnings: List[str] = []
    if trace is None:
        # Build a trace only when token fields are explicitly recorded. No
        # token statistics are invented if they are absent.
        trace = GenerationTrace(
            prompt_token_len=int(record.get("prompt_token_len") or 0),
            token_steps=(),
            gen_token_len=(
                int(record["gen_token_len"])
                if record.get("gen_token_len") is not None
                and not pd.isna(record.get("gen_token_len"))
                else None
            ),
            raw_response=record.get("raw_response"),
        )

    token_stats = token_statistics_from_trace(trace)
    schema_alignment = _schema_features(calls, tools)
    features: Dict[str, Optional[float]] = {
        "prompt_token_len": (
            int(record["prompt_token_len"])
            if record.get("prompt_token_len") is not None
            and not pd.isna(record.get("prompt_token_len"))
            else int(trace.prompt_token_len)
        ),
        "gen_token_len": (
            int(record["gen_token_len"])
            if record.get("gen_token_len") is not None
            and not pd.isna(record.get("gen_token_len"))
            else token_stats["gen_token_len"]
        ),
        "num_available_tools": int(
            record.get("num_available_tools")
            if record.get("num_available_tools") is not None
            and not pd.isna(record.get("num_available_tools"))
            else len(tools)
        ),
        "num_pred_calls": int(
            record.get("num_pred_calls")
            if record.get("num_pred_calls") is not None
            and not pd.isna(record.get("num_pred_calls"))
            else len(calls)
        ),
        "mean_log_prob": token_stats["mean_log_prob"],
        "min_token_prob": token_stats["min_token_prob"],
        "mean_entropy": token_stats["mean_entropy"],
        "max_entropy": token_stats["max_entropy"],
        "mean_margin": token_stats["mean_margin"],
        "name_mean_log_prob": token_stats["name_mean_log_prob"],
        "args_mean_log_prob": token_stats["args_mean_log_prob"],
        "name_in_schema_frac": schema_alignment["name_in_schema_frac"],
        "required_coverage": schema_alignment["required_coverage"],
        "unknown_param_frac": schema_alignment["unknown_param_frac"],
        "arg_grounding_frac": compute_arg_grounding_frac(calls, tools, question),
        "schema_complexity": compute_schema_complexity(calls, tools),
        "argument_count_ratio": compute_argument_count_ratio(calls, tools),
        "query_tool_cosine": (
            compute_query_tool_cosine(calls, tools, question, embedder=embedder)
            if include_semantic
            else None
        ),
    }

    if prefer_recorded_values:
        for name in FEATURE_NAMES:
            if name in record:
                value = record[name]
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    features[name] = None
                elif not pd.isna(value):
                    features[name] = (
                        int(value)
                        if name
                        in {
                            "prompt_token_len",
                            "gen_token_len",
                            "num_available_tools",
                            "num_pred_calls",
                        }
                        else float(value)
                    )
    elif trace.token_steps:
        for token_feature in (
            "mean_log_prob",
            "min_token_prob",
            "mean_entropy",
            "max_entropy",
            "mean_margin",
            "name_mean_log_prob",
            "args_mean_log_prob",
        ):
            if features[token_feature] is None and token_feature in record:
                # Keep missing when trace lacks the needed statistic; do not
                # silently mix recorded aggregates into live extraction.
                warnings.append(
                    f"{token_feature} unavailable from live trace; left missing"
                )
    if features["query_tool_cosine"] is None:
        warnings.append(
            "query_tool_cosine is missing when no call matches a tool schema or "
            "the local embedding model is unavailable"
        )
    ordered = {name: features.get(name) for name in FEATURE_NAMES}
    return FeatureExtractionResult(
        features=ordered,
        warnings=warnings,
    )


class FeatureExtractor:
    """Reusable extractor object with an optional embedding backend."""

    def __init__(self, *, embedder: Optional[EmbeddingBackend] = None) -> None:
        self.embedder = embedder

    def extract(
        self,
        record: Mapping[str, Any],
        *,
        trace: Optional[GenerationTrace] = None,
        prefer_recorded_values: bool = False,
        include_semantic: bool = True,
    ) -> FeatureExtractionResult:
        return extract_feature_vector(
            record,
            trace=trace,
            embedder=self.embedder,
            prefer_recorded_values=prefer_recorded_values,
            include_semantic=include_semantic,
        )
