"""Formatting helpers shared by UI components and analytics views."""
from __future__ import annotations

import html
from typing import Any

import pandas as pd


def esc(value: Any) -> str:
    """HTML-escape any value before interpolation into a trusted template."""
    return html.escape(str(value))


def pct(value: float, digits: int = 1) -> str:
    """Format a fraction as a percentage string."""
    return f"{float(value) * 100:.{digits}f}%"


def num(value: Any, digits: int = 4) -> str:
    """Format a numeric value, displaying an em dash for missing values."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_feature(value: Any) -> str:
    """Format one feature value compactly while preserving missingness."""
    if value is None:
        return "NaN"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if pd.isna(value):
            return "NaN"
        if value.is_integer() and abs(value) < 1e12:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


def format_count(value: Any) -> str:
    """Format an integer count with thousands separators."""
    if value is None:
        return "—"
    return f"{int(value):,}"
