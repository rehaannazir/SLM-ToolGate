"""Cached figure rendering for frozen research figures."""
from __future__ import annotations

import streamlit as st

from ..cache import cached_figure_bytes, cached_figure_catalog


def render_figure(key: str) -> None:
    """Render one existing frozen figure with its evidence scope caption."""
    item = cached_figure_catalog().get(key)
    if not item or not item.get("available"):
        st.caption(f"Figure `{key}` is not available in this workspace.")
        return
    data = cached_figure_bytes(key)
    if data is None:
        st.caption(f"Figure `{key}` could not be read from local disk.")
        return
    st.image(
        data,
        caption=f"{item['title']} — {item['scope']}. Existing frozen project figure (not recreated).",
        width="stretch",
    )
