"""Grouped 18-feature inspector and feature-schema presentation helpers."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import streamlit as st

from ...analytics.metrics import feature_order_from_config
from ...utils.formatting import esc, fmt_feature
from .layout import badge

# Presentation grouping only. The exact feature order and validation contract
# remain authoritative in configs/features.yaml and src/gate/gate_config.py.
FEATURE_GROUPS: List[Dict[str, Any]] = [
    {
        "name": "Input & context",
        "description": "Recorded input and offered-tool budget",
        "features": [
            "prompt_token_len",
            "gen_token_len",
            "num_available_tools",
        ],
    },
    {
        "name": "Generation & uncertainty",
        "description": "Predicted call count, token confidence, and call-level certainty",
        "features": [
            "num_pred_calls",
            "mean_log_prob",
            "min_token_prob",
            "mean_entropy",
            "max_entropy",
            "mean_margin",
            "name_mean_log_prob",
            "args_mean_log_prob",
        ],
    },
    {
        "name": "Schema & call structure",
        "description": "Alignment between predicted calls and the offered tool schema",
        "features": [
            "name_in_schema_frac",
            "required_coverage",
            "unknown_param_frac",
            "schema_complexity",
            "argument_count_ratio",
        ],
    },
    {
        "name": "Grounding & similarity",
        "description": "Argument grounding in the request and query-tool similarity",
        "features": [
            "arg_grounding_frac",
            "query_tool_cosine",
        ],
    },
]


def validate_feature_groups(feature_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Validate that presentation groups cover the configured schema exactly."""
    configured = list(feature_names)
    grouped: List[str] = []
    for group in FEATURE_GROUPS:
        grouped.extend(group["features"])
    if len(grouped) != len(set(grouped)):
        raise ValueError("Feature grouping contains duplicate feature names")
    if set(grouped) != set(configured):
        missing = sorted(set(configured) - set(grouped))
        extra = sorted(set(grouped) - set(configured))
        raise ValueError(
            f"Feature grouping does not match configured schema: missing={missing}, extra={extra}"
        )
    if len(configured) != 18:
        raise ValueError(f"Expected 18 configured features, found {len(configured)}")
    return FEATURE_GROUPS


def grouped_feature_rows(
    features_config: Dict[str, Any], feature_vector: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Return grouped display rows for the exact 18-feature input vector."""
    meta = {item["name"]: item for item in features_config["features"]}
    names = feature_order_from_config(features_config)
    if list(feature_vector.keys()) != names:
        raise ValueError(
            "Feature vector order/keys do not match the configured Configuration C schema"
        )
    validate_feature_groups(names)
    groups: List[Dict[str, Any]] = []
    for group in FEATURE_GROUPS:
        rows = []
        for name in group["features"]:
            value = feature_vector.get(name)
            item = meta[name]
            rows.append(
                {
                    "name": name,
                    "description": item.get("description", ""),
                    "family": item.get("family", ""),
                    "value": value,
                    "display_value": fmt_feature(value),
                    "is_missing": value is None,
                    "approved_missing": bool(
                        item.get("approved_structural_missing", False)
                    ),
                    "status": (
                        "median imputed" if value is None else "supplied"
                    ),
                }
            )
        groups.append({"name": group["name"], "description": group["description"], "rows": rows})
    return groups


def feature_inspector_html(groups: List[Dict[str, Any]]) -> str:
    """Build the compact grouped 18-feature inspector HTML.

    The markup is emitted as one line with no leading indentation so Streamlit's
    Markdown parser always treats it as raw HTML instead of an indented code
    block.
    """
    blocks = []
    for group in groups:
        rows_html = []
        for row in group["rows"]:
            if row["is_missing"]:
                status_html = (
                    f'<span class="tg-missing">{esc("NaN · imputed")}</span>'
                )
                value_class = "tg-feature-value tg-missing"
            else:
                status_html = '<span class="tg-supplied">supplied</span>'
                value_class = "tg-feature-value"
            rows_html.append(
                "<tr><td>"
                f'<div class="tg-feature-name">{esc(row["name"])}</div>'
                f'<div class="tg-feature-desc">{esc(row["description"])}</div>'
                "</td>"
                f'<td class="{value_class}">{esc(row["display_value"])}</td>'
                f'<td class="tg-feature-status">{status_html}</td>'
                "</tr>"
            )
        blocks.append(
            '<div class="tg-feature-group">'
            '<div class="tg-feature-group-title">'
            f'<span>{esc(group["name"])} · {len(group["rows"])}</span>'
            '<span style="color:#5B6D79;font-weight:520;letter-spacing:0;'
            'text-transform:none;font-size:0.64rem;">'
            f'{esc(group["description"])}</span>'
            "</div>"
            '<table class="tg-feature-table"><tbody>'
            + "".join(rows_html)
            + "</tbody></table></div>"
        )
    return "".join(blocks)


def render_feature_inspector(
    feature_vector: Dict[str, Any], features_config: Dict[str, Any]
) -> None:
    """Render the grouped exact-18 feature inspector into the page."""
    groups = grouped_feature_rows(features_config, feature_vector)
    st.markdown(feature_inspector_html(groups), unsafe_allow_html=True)


def feature_schema_table(features_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return flat feature schema rows for tables and documentation views."""
    rows = []
    for item in features_config["features"]:
        rows.append(
            {
                "Feature": item["name"],
                "Family": item.get("family", ""),
                "Description": item.get("description", ""),
                "Approved missing": (
                    "Yes — structural only"
                    if bool(item.get("approved_structural_missing", False))
                    else "No"
                ),
            }
        )
    return rows
