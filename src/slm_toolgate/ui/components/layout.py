"""Layout and presentation components shared across all ToolGuard pages.

These helpers render restrained, theme-aware HTML. They contain no ML or
policy logic; pages pass values from services into these presentation blocks.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd
import streamlit as st

from ...utils.formatting import esc
from ..theme import TONE_STYLES

VALID_TONES = set(TONE_STYLES)


def _tone(tone: str) -> Tuple[str, str, str]:
    return TONE_STYLES.get(tone, TONE_STYLES["neutral"])


def badge(text: Any, tone: str = "neutral") -> str:
    """Return an inline status pill."""
    fg, bg, border = _tone(tone)
    return (
        f'<span class="tg-pill" style="color:{fg};background:{bg};border-color:{border};">'
        f"{esc(text)}</span>"
    )


def chip(text: Any, tone: str = "neutral") -> str:
    """Return a page-header chip."""
    safe_tone = tone if tone in VALID_TONES else "neutral"
    return f'<span class="tg-chip tg-chip-{safe_tone}">{esc(text)}</span>'


def page_header(
    eyebrow: str,
    title: str,
    description: str,
    chips: Sequence[Tuple[str, str]] | None = None,
) -> None:
    """Render the consistent page header used by all seven destinations."""
    chip_markup = ""
    if chips:
        chip_markup = '<div class="tg-chip-row">' + "".join(
            chip(text, tone) for text, tone in chips
        ) + "</div>"
    st.markdown(
        f"""
        <div class="tg-page-header">
          <div class="tg-page-header-main">
            <div class="tg-eyebrow">{esc(eyebrow)}</div>
            <div class="tg-page-title">{esc(title)}</div>
            <p class="tg-page-desc">{esc(description)}</p>
          </div>
          {chip_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, description: str | None = None) -> None:
    """Render a compact section heading with optional supporting line."""
    desc_html = (
        f'<div class="tg-section-desc">{esc(description)}</div>' if description else ""
    )
    st.markdown(
        f'<div class="tg-section"><div class="tg-section-title">{esc(title)}</div>{desc_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card_html(
    label: str, value: Any, helper: str = "", tone: str = "neutral"
) -> str:
    accent, _, _ = _tone(tone)
    helper_html = f'<div class="tg-metric-helper">{esc(helper)}</div>' if helper else ""
    return (
        f'<div class="tg-metric" style="--tg-accent:{accent};">'
        f'<div class="tg-metric-label">{esc(label)}</div>'
        f'<div class="tg-metric-value">{esc(value)}</div>'
        f"{helper_html}</div>"
    )


def metric_grid_html(items: Iterable[Tuple[str, Any, str, str]]) -> str:
    """Build an equal-height CSS grid of metric cards.

    Each item is ``(label, value, helper, tone)``.
    """
    cards = []
    for item in items:
        label, value, helper, tone = item
        cards.append(metric_card_html(str(label), value, str(helper), str(tone)))
    return '<div class="tg-metric-grid">' + "".join(cards) + "</div>"


def render_metric_grid(items: Iterable[Tuple[str, Any, str, str]]) -> None:
    st.markdown(metric_grid_html(items), unsafe_allow_html=True)


def callout_html(title: str, body_html: str, tone: str = "info") -> str:
    """Build a callout with a trusted HTML body and a tone accent."""
    accent, _, _ = _tone(tone)
    return (
        f'<div class="tg-callout" style="--tg-accent:{accent};">'
        f'<div class="tg-callout-body"><span class="tg-callout-title">{esc(title)}</span>'
        f"{body_html}</div></div>"
    )


def render_callout(title: str, body_html: str, tone: str = "info") -> None:
    st.markdown(callout_html(title, body_html, tone), unsafe_allow_html=True)


def panel_html(content_html: str, extra_class: str = "") -> str:
    classes = "tg-panel" + (f" {extra_class}" if extra_class else "")
    return f'<div class="{classes}">{content_html}</div>'


def render_panel(content_html: str, extra_class: str = "") -> None:
    st.markdown(panel_html(content_html, extra_class), unsafe_allow_html=True)


def pipeline_steps(
    steps: Sequence[Tuple[str, str, str]], columns: int = 5
) -> None:
    """Render compact numbered/tagged pipeline step cards.

    Markup is emitted on a single line with no indentation so Streamlit's
    Markdown parser never mistakes inserted cards for indented code blocks.
    """
    grid_class = "tg-step-grid" if columns == 5 else f"tg-step-grid g{columns}"
    cards = "".join(
        f'<div class="tg-step">'
        f'<div class="tg-step-tag">{esc(tag)}</div>'
        f'<div class="tg-step-title">{esc(title)}</div>'
        f'<div class="tg-step-body">{esc(body)}</div>'
        f"</div>"
        for tag, title, body in steps
    )
    st.markdown(f'<div class="{grid_class}">{cards}</div>', unsafe_allow_html=True)


def stage_cards(stages: Sequence[Dict[str, Any]]) -> None:
    """Render seven methodology stage cards with consistent fields."""
    cards = []
    for stage in stages:
        rows = "".join(
            f'<div class="tg-stage-row"><div class="tg-stage-key">{esc(key)}</div>'
            f'<div class="tg-stage-val">{esc(stage.get(key, ""))}</div></div>'
            for key in ("input", "processing", "output", "why")
        )
        cards.append(
            '<div class="tg-stage-card">'
            '<div class="tg-stage-head">'
            f'<span class="tg-stage-num">{esc(stage.get("number", ""))}</span>'
            f'<span class="tg-stage-title">{esc(stage.get("title", ""))}</span>'
            "</div>"
            f'<div class="tg-stage-purpose">{esc(stage.get("purpose", ""))}</div>'
            f"{rows}"
            "</div>"
        )
    st.markdown(
        '<div class="tg-stage-grid">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    numeric_columns: Sequence[int] | None = None,
    monospace_columns: Sequence[int] | None = None,
) -> str:
    """Return a compact styled HTML table with escaped cell content.

    Cells may be pre-escaped HTML snippets only when explicitly passed as
    ``RawHtml``-like dictionaries ``{"html": "..."}``; ordinary values are
    escaped for safety.
    """
    numeric = set(numeric_columns or [])
    monospace = set(monospace_columns or [])
    head = "".join(f"<th>{esc(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            classes = []
            if index in numeric:
                classes.append("num")
            if index in monospace:
                classes.append("mono")
            if isinstance(value, dict) and "html" in value:
                content = str(value["html"])
            else:
                content = esc(value)
            class_attr = f' class="{" ".join(classes)}"' if classes else ""
            cells.append(f"<td{class_attr}>{content}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="tg-table-wrap"><table class="tg-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def render_html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    numeric_columns: Sequence[int] | None = None,
    monospace_columns: Sequence[int] | None = None,
) -> None:
    st.markdown(
        html_table(
            headers,
            rows,
            numeric_columns=numeric_columns,
            monospace_columns=monospace_columns,
        ),
        unsafe_allow_html=True,
    )


def dataframe(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    rename: Dict[str, str] | None = None,
    height: int | None = None,
    caption: str | None = None,
) -> None:
    """Render a dark-themed dataframe with optional column selection."""
    display = frame.copy()
    if columns is not None:
        keep = [column for column in columns if column in display.columns]
        display = display.loc[:, keep]
    if rename:
        display = display.rename(columns=rename)
    kwargs: Dict[str, Any] = {
        "hide_index": True,
        "width": "stretch",
    }
    if height is not None:
        kwargs["height"] = height
    st.dataframe(display, **kwargs)
    if caption:
        st.caption(caption)
