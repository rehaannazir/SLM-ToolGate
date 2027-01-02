"""V5.2-aligned tool-call parsing and token-span utilities.

The parsing semantics mirror the recovered V5.2 feature-generation notebook
(cell 11) exactly:

* ``_coerce_call`` requires an object with a non-empty string ``name`` and
  ``arguments``/``parameters`` that is either a JSON object or a JSON string
  that parses to a JSON object. Malformed argument strings are rejected, never
  silently coerced to ``{}``.
* ``<tool_call>...</tool_call>`` blocks are parsed individually; each block may
  contain a single object or a list of objects. Unclosed blocks, invalid JSON,
  invalid calls, empty lists, and excess closing tags all increment the
  malformed counter.
* Fallback bare/fenced JSON is attempted only when neither ``<tool_call>`` nor
  ``</tool_call>`` tags appear in the text.

A narrow compatibility extension is applied only to the fallback path so
existing callers that supply OpenAI-style ``{"tool_calls": [...]}`` or
``{"calls": [...]}`` wrappers (and ``function`` wrappers inside those lists)
continue to parse. Invalid argument strings still fail rather than becoming
``{}``.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_NAME_RE = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ARGS_KEY_RE = re.compile(r'"(?:arguments|parameters)"\s*:\s*')
_OPEN_TAG = "<tool_call>"
_CLOSE_TAG = "</tool_call>"
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

CallDict = Dict[str, Any]
BlockSpan = Tuple[int, int]


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def _coerce_call(obj: Any) -> Optional[CallDict]:
    """Validate one candidate call object using exact V5.2 semantics."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = _try_json(args)
    if not isinstance(args, dict):
        return None
    return {"name": name.strip(), "arguments": args}


def _coerce_unwrapped_call(obj: Any) -> Optional[CallDict]:
    """Compatibility adapter for OpenAI-style ``function`` wrappers.

    This is only used in the no-tag fallback path. It preserves V5.2's strict
    argument validation: an invalid JSON string argument is rejected.
    """
    if isinstance(obj, dict) and isinstance(obj.get("function"), dict):
        fn = obj["function"]
        if "name" not in obj and "name" in fn:
            obj = {
                "name": fn.get("name"),
                "arguments": fn.get("arguments", fn.get("parameters", {})),
            }
    return _coerce_call(obj)


def _fallback_items(obj: Any) -> List[Any]:
    """Expand optional tool_calls/calls wrapper objects for fallback parsing."""
    if isinstance(obj, dict):
        for key in ("tool_calls", "calls"):
            if isinstance(obj.get(key), list):
                return list(obj[key])
    if isinstance(obj, list):
        return list(obj)
    return [obj]


def parse_tool_calls(text: str) -> Tuple[List[CallDict], List[BlockSpan], Dict[str, int]]:
    """Parse tool calls and return ``(calls, blocks, diagnostics)``.

    ``blocks`` are character offsets ``(body_start, body_end)`` used by the
    token-span annotation helpers to classify generated tokens into
    ``name``/``args``/``other`` regions.
    """
    text = text or ""
    calls: List[CallDict] = []
    blocks: List[BlockSpan] = []
    malformed = 0
    attempted = (_OPEN_TAG in text) or (_CLOSE_TAG in text)

    pos = 0
    found_open = False
    while True:
        start = text.find(_OPEN_TAG, pos)
        if start < 0:
            break
        found_open = True
        body_start = start + len(_OPEN_TAG)
        end = text.find(_CLOSE_TAG, body_start)
        if end < 0:
            malformed += 1
            blocks.append((body_start, len(text)))
            break

        body = text[body_start:end].strip()
        obj = _try_json(body)
        if obj is None:
            malformed += 1
        else:
            items = obj if isinstance(obj, list) else [obj]
            valid_in_block = 0
            for item in items:
                call = _coerce_call(item)
                if call is None:
                    malformed += 1
                else:
                    calls.append(call)
                    valid_in_block += 1
            if valid_in_block:
                blocks.append((body_start, end))
            if not valid_in_block and not items:
                malformed += 1
        pos = end + len(_CLOSE_TAG)

    # A closing tag with no matching opening tag is malformed too.
    if text.count(_CLOSE_TAG) > text.count(_OPEN_TAG):
        malformed += text.count(_CLOSE_TAG) - text.count(_OPEN_TAG)

    # Fallback only when no explicit tool-call tags were present.
    if not found_open and not attempted:
        cleaned = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        fence = _FENCE_RE.search(cleaned)
        candidate = (fence.group(1) if fence else cleaned).strip()
        obj = _try_json(candidate)
        if obj is not None:
            wrapper_list = isinstance(obj, dict) and any(
                isinstance(obj.get(key), list) for key in ("tool_calls", "calls")
            )
            items = _fallback_items(obj)
            for item in items:
                call = (
                    _coerce_unwrapped_call(item)
                    if wrapper_list or isinstance(item, dict)
                    else _coerce_call(item)
                )
                if call is None:
                    malformed += 1
                else:
                    calls.append(call)
                    blocks.append((0, len(text)))
            if calls and not wrapper_list and isinstance(obj, list):
                # Bare list parsed above; skip the duplicate generic attempt.
                pass
            elif calls and not wrapper_list:
                # A plain {"name": ...} object yields one block only when valid.
                blocks = [(0, len(text))]
            attempted = bool(calls)

    diagnostics = {
        "tool_call_attempted": int(attempted or bool(calls)),
        "malformed_tool_blocks": int(malformed),
        "parse_complete": int(malformed == 0),
        "syntax_valid": int(len(calls) > 0),
    }
    return calls, blocks, diagnostics


def parse_calls_from_text(text: str) -> List[CallDict]:
    """Return the parsed calls from generated text (empty list if none)."""
    calls, _blocks, _diagnostics = parse_tool_calls(text)
    return calls


def token_char_ends(tokenizer: Any, ids: Sequence[int]) -> List[int]:
    """Cumulative character end offsets of generated tokens (V5.2 cell 11)."""
    ends = [
        len(
            tokenizer.decode(
                list(ids[: i + 1]),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
        for i in range(len(ids))
    ]
    return list(np.maximum.accumulate(ends)) if ends else []


def call_spans(text: str, blocks: Sequence[BlockSpan]) -> Tuple[List[BlockSpan], List[BlockSpan]]:
    """Character spans for the function name and arguments inside call blocks."""
    name_spans: List[BlockSpan] = []
    arg_spans: List[BlockSpan] = []
    for block_start, block_end in sorted(set(tuple(b) for b in blocks)):
        body = text[block_start:block_end]
        name_match = _NAME_RE.search(body)
        if name_match:
            name_spans.append(
                (block_start + name_match.start(1), block_start + name_match.end(1))
            )
        args_match = _ARGS_KEY_RE.search(body)
        if args_match:
            arg_spans.append((block_start + args_match.end(), block_end))
    return name_spans, arg_spans


def span_token_indices(
    ends: Sequence[int], spans: Sequence[BlockSpan]
) -> List[int]:
    """Indices of tokens overlapping any character span."""
    starts = [0] + list(ends[:-1])
    selected = set()
    for span_start, span_end in spans:
        for index, (token_start, token_end) in enumerate(zip(starts, ends)):
            if token_end > span_start and token_start < span_end:
                selected.add(index)
    return sorted(selected)


__all__ = [
    "call_spans",
    "parse_calls_from_text",
    "parse_tool_calls",
    "span_token_indices",
    "token_char_ends",
]
