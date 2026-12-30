"""Exact-schema 18-feature extraction with explicit verification statuses.

Feature status legend (six-status V3 vocabulary):
* COMPLETE - implemented and verified exactly against frozen raw values where
  source inputs are available.

The original V5.2 feature-generation notebook was recovered on 2026-12-30
(``BFCL_Qwen25_V5_2_COMPLETE_3975_T4.ipynb``, external provenance recorded in
``reports/v3/DATA_AND_MODEL_PROVENANCE.md``). The notebook's exact definitions
for ``arg_grounding_frac``, ``query_tool_cosine``, schema normalization and
query formatting are implemented below and verified against the frozen raw
master (see ``results/v3/feature_verification/feature_verification_summary.json``).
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
    "arg_grounding_frac": "COMPLETE",
    "schema_complexity": "COMPLETE",
    "argument_count_ratio": "COMPLETE",
    "query_tool_cosine": "COMPLETE",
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
    approximations: Tuple[str, ...] = ()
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


# ---------------------------------------------------------------------------
# Recovered V5.2 notebook input-preparation helpers (verbatim semantics)
# ---------------------------------------------------------------------------
_TYPE_MAP = {
    "dict": "object", "hashmap": "object", "hashtable": "object",
    "map": "object", "object": "object",
    "float": "number", "double": "number", "number": "number",
    "int": "integer", "integer": "integer", "long": "integer",
    "short": "integer", "byte": "integer",
    "bool": "boolean", "boolean": "boolean",
    "str": "string", "string": "string", "char": "string",
    "list": "array", "array": "array", "arraylist": "array",
    "tuple": "array", "queue": "array", "stack": "array", "set": "array",
}


def _convert_schema(node: Any) -> Any:
    if not isinstance(node, dict):
        return node
    out = dict(node)
    typ = out.get("type")
    if isinstance(typ, str):
        key = typ.strip().lower()
        if key == "any":
            out.pop("type", None)
        else:
            out["type"] = _TYPE_MAP.get(key, typ)
    if isinstance(out.get("properties"), dict):
        out["properties"] = {
            k: _convert_schema(v) for k, v in out["properties"].items()
        }
    if isinstance(out.get("items"), dict):
        out["items"] = _convert_schema(out["items"])
    return out


def format_bfcl_messages(question_field: Any) -> List[Dict[str, Any]]:
    """Recovered V5.2 ``format_bfcl_messages`` semantics."""
    if isinstance(question_field, str):
        return [{"role": "user", "content": question_field}]
    if isinstance(question_field, list) and question_field:
        if isinstance(question_field[0], list):
            return question_field[0]
        if isinstance(question_field[0], dict):
            return question_field
    return [{"role": "user", "content": str(question_field)}]


def query_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Recovered V5.2 ``query_text``: user-role message contents joined by newline."""
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "user"
    )


def _decoded_question(question: Any) -> Any:
    """Decode frozen ``question_json`` transports while preserving plain strings."""
    if isinstance(question, str):
        parsed = _parse_json_value(question, question)
        return parsed
    return question


def normalize_tools_schema(
    function_field: Any, normalize_types: bool = True
) -> List[Dict[str, Any]]:
    """Recovered V5.2 ``normalize_tools_schema`` helper."""
    if not function_field:
        return []
    if isinstance(function_field, dict):
        function_field = [function_field]
    if not isinstance(function_field, (list, tuple)):
        return []
    tools: List[Dict[str, Any]] = []
    for fn in function_field:
        if not isinstance(fn, dict):
            continue
        spec = fn["function"] if fn.get("type") == "function" and "function" in fn else fn
        if not isinstance(spec, dict):
            continue
        params = spec.get("parameters")
        if not isinstance(params, dict) or not params:
            params = {"type": "object", "properties": {}}
        if normalize_types:
            params = _convert_schema(params)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(spec.get("name", "")),
                    "description": str(spec.get("description", "")),
                    "parameters": params,
                },
            }
        )
    return tools


def _tool_specs(tool_specs: Any) -> List[Dict[str, Any]]:
    """Return flat function specs from wrapped or already-flat tool specs."""
    result: List[Dict[str, Any]] = []
    for tool in tool_specs or []:
        if not isinstance(tool, dict):
            continue
        spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if isinstance(spec, dict):
            result.append(spec)
    return result


def _normalized_tool_specs(tool_specs: Any) -> List[Dict[str, Any]]:
    """Normalize any accepted tool representation to flat function specs."""
    return _tool_specs(normalize_tools_schema(tool_specs, True))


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


_V52_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _v52_norm_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _v52_query_numbers(text: str) -> set:
    out: set = set()
    for value in _V52_NUM_RE.findall(text):
        try:
            out.add(float(value.replace(",", "")))
        except ValueError:
            pass
    return out


def _v52_scalar_leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _v52_scalar_leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _v52_scalar_leaves(item)
    else:
        yield value


def _v52_is_grounded(
    value: Any,
    query_norm: str,
    query_words: set,
    query_nums: set,
    context_norm: str,
) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return (
            float(value) in query_nums
            or f" {_v52_norm_text(value)} " in f" {query_norm} {context_norm} "
        )
    normalized = _v52_norm_text(value)
    if not normalized:
        return None
    haystack = f" {query_norm} {context_norm} "
    if f" {normalized} " in haystack:
        return True
    words = normalized.split()
    known = query_words | set(context_norm.split())
    return (sum(word in known for word in words) / len(words)) >= 0.5


def compute_arg_grounding_frac(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    question: Any,
) -> Optional[float]:
    """Exact V5.2 ``arg_grounding_frac`` from the recovered source notebook.

    Matches frozen raw values on 3,975/3,975 rows (3,175/3,175 non-missing)
    with zero mismatches. Returns ``None`` when no parsed calls exist (frozen
    NaN) and ``1.0`` when calls exist but every scalar leaf is null/boolean or
    normalizes to empty (notebook's documented empty-denominator convention).
    """
    call_list = [call for call in calls if isinstance(call, Mapping)]
    if not call_list:
        return None
    specs = _normalized_tool_specs(tools)
    spec_map = {str(spec.get("name", "")): spec for spec in specs}
    messages = format_bfcl_messages(_decoded_question(question))
    query = query_text(messages)
    q_norm = _v52_norm_text(query)
    q_words = set(q_norm.split())
    q_nums = _v52_query_numbers(query)
    grounding_hits = 0
    grounding_total = 0
    for call in call_list:
        spec = spec_map.get(str(call.get("name", "")))
        args = _call_arguments(call)
        if spec is None:
            props: Dict[str, Any] = {}
        else:
            params = spec.get("parameters")
            if not isinstance(params, dict):
                params = {}
            props = params.get("properties")
            if not isinstance(props, dict):
                props = {}
        for key, value in args.items():
            pspec = props.get(key) if isinstance(props.get(key), dict) else {}
            enum_values = pspec.get("enum") or []
            context_norm = _v52_norm_text(
                str(pspec.get("description", ""))
                + " "
                + " ".join(map(str, enum_values))
            )
            for leaf in _v52_scalar_leaves(value):
                grounded = _v52_is_grounded(
                    leaf, q_norm, q_words, q_nums, context_norm
                )
                if grounded is not None:
                    grounding_total += 1
                    grounding_hits += int(grounded)
    return (
        float(grounding_hits / grounding_total) if grounding_total else 1.0
    )


def _v52_extract_tool_map(function_field: Any) -> Dict[str, str]:
    """Exact V5.2 ``_extract_tool_map`` document strings."""
    specs = normalize_tools_schema(function_field, True)
    result: Dict[str, str] = {}
    for tool in specs:
        fn = tool["function"]
        params = fn.get("parameters")
        if not isinstance(params, dict):
            params = {}
        parts: List[Any] = [fn.get("name", ""), fn.get("description", "")]
        props = params.get("properties")
        if not isinstance(props, dict):
            props = {}
        for key, spec in props.items():
            if isinstance(spec, dict):
                parts.extend(
                    [key, str(spec.get("description", "")), str(spec.get("type", ""))]
                )
        result[str(fn.get("name", ""))] = " ".join(
            str(part) for part in parts if part
        ).strip()
    return result


def compute_query_tool_cosine(
    calls: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    question: Any,
    *,
    embedder: Optional[EmbeddingBackend] = None,
) -> Optional[float]:
    """Exact V5.2 ``query_tool_cosine`` from the recovered source notebook.

    Builds one (user-only query text, matched-tool document) pair per parsed
    call whose tool name maps to a non-empty document, embeds each pair with
    local ``sentence-transformers/all-MiniLM-L6-v2`` at the pinned revision
    (256-token truncation, mean pooling, L2 normalization), takes the dot
    product per call, and averages over calls. Verified on all 3,134 frozen
    non-missing rows (max absolute difference 5.37e-07 from float precision).
    """
    call_list = [call for call in calls if isinstance(call, Mapping)]
    if not call_list:
        return None
    messages = format_bfcl_messages(_decoded_question(question))
    query = query_text(messages)
    tool_map = _v52_extract_tool_map(tools)
    pairs: List[Tuple[str, str]] = []
    for call in call_list:
        doc = tool_map.get(call.get("name"))
        if not doc:
            continue
        pairs.append((query, doc))
    if not pairs:
        return None
    embedder = embedder or MiniLMEmbedder()
    all_texts = [text for pair in pairs for text in pair]
    try:
        vectors = np.asarray(embedder.embed(all_texts), dtype=float)
    except EmbeddingUnavailableError:
        return None
    if vectors.ndim != 2 or len(vectors) != len(all_texts):
        return None
    scores: List[float] = []
    for pair_index in range(len(pairs)):
        q_vec = vectors[2 * pair_index]
        d_vec = vectors[2 * pair_index + 1]
        scores.append(float(np.dot(q_vec, d_vec)))
    return float(np.mean(scores)) if scores else None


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
    tools = _normalized_tool_specs(tools)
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
            "query_tool_cosine is missing when no parsed call maps to a non-empty "
            "matched tool document or the local MiniLM embedding model is unavailable"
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
