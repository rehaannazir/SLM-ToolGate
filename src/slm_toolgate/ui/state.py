"""Explicit session-state transitions for navigation and label-safe inference.

Ground truth is never requested or stored during inference. It is fetched only
by :func:`reveal_current_outcome`, which requires a completed inference bundle
for the same record and an explicit user reveal action.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from ..data.data_repository import reveal_ground_truth

DEFAULT_PAGE = "Overview"
KEY_PAGE = "current_page"
KEY_SELECTED_RECORD = "selected_record_id"
KEY_INFERENCE_BUNDLE = "inference_bundle"
KEY_REVEALED_OUTCOME = "revealed_outcome"
KEY_ALL_VERIFICATION = "all_608_verification"


def ensure_session_state() -> None:
    """Initialize minimal navigation state without touching inference results."""
    if KEY_PAGE not in st.session_state:
        st.session_state[KEY_PAGE] = DEFAULT_PAGE


def current_page() -> str:
    ensure_session_state()
    return str(st.session_state[KEY_PAGE])


def set_page(page_name: str) -> None:
    """Set the active destination (used as a Streamlit button callback)."""
    st.session_state[KEY_PAGE] = page_name


def clear_inference_state() -> None:
    """Remove any completed inference and any revealed ground truth."""
    st.session_state.pop(KEY_INFERENCE_BUNDLE, None)
    st.session_state.pop(KEY_REVEALED_OUTCOME, None)


def select_preset(record_id: str) -> None:
    """Select a verified preset and discard previous inference/reveal state."""
    st.session_state[KEY_SELECTED_RECORD] = str(record_id)
    clear_inference_state()


def record_inference(outcome: Any) -> None:
    """Store a fresh inference outcome only; ground truth is not fetched."""
    st.session_state[KEY_INFERENCE_BUNDLE] = {
        "record_id": str(outcome.record_id),
        "outcome": outcome,
    }
    # A new inference always invalidates any previously revealed outcome.
    st.session_state.pop(KEY_REVEALED_OUTCOME, None)


def current_inference_bundle(record_id: str) -> Optional[Dict[str, Any]]:
    """Return the inference bundle only when it belongs to ``record_id``."""
    bundle = st.session_state.get(KEY_INFERENCE_BUNDLE)
    if not bundle or bundle.get("record_id") != str(record_id):
        return None
    return bundle


def reveal_current_outcome(record_id: str) -> Optional[Dict[str, Any]]:
    """Fetch and store ground truth only after inference for this record."""
    bundle = current_inference_bundle(record_id)
    if bundle is None:
        return None
    truth = reveal_ground_truth(str(record_id))
    st.session_state[KEY_REVEALED_OUTCOME] = {
        "record_id": str(record_id),
        "truth": truth,
    }
    return truth


def current_revealed_outcome(record_id: str) -> Optional[Dict[str, Any]]:
    """Return revealed truth only when it matches both record and inference."""
    if current_inference_bundle(record_id) is None:
        return None
    revealed = st.session_state.get(KEY_REVEALED_OUTCOME)
    if not revealed or revealed.get("record_id") != str(record_id):
        return None
    return revealed.get("truth")
