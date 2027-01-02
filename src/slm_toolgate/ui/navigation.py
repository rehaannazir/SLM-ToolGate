"""Custom navigation shell and destination metadata for ToolGuard."""
from __future__ import annotations

from typing import Dict, List, Tuple

import streamlit as st

from .cache import cached_config_consistency, cached_project_config
from .state import (
    KEY_PAGE,
    ensure_session_state,
    set_page,
)

PAGE_OVERVIEW = "Overview"
PAGE_LIVE_PLAYGROUND = "Live Playground"
PAGE_RISK_ASSESSMENT = "Risk Assessment"
PAGE_MODEL_PERFORMANCE = "Model Performance"
PAGE_DATASET_EXPLORER = "Dataset Explorer"
PAGE_METHODOLOGY = "Methodology"
PAGE_RESEARCH_EXPERIMENTS = "Research Experiments"
PAGE_SYSTEM_DIAGNOSTICS = "System Diagnostics"

PAGES: List[str] = [
    PAGE_OVERVIEW,
    PAGE_LIVE_PLAYGROUND,
    PAGE_RISK_ASSESSMENT,
    PAGE_MODEL_PERFORMANCE,
    PAGE_DATASET_EXPLORER,
    PAGE_METHODOLOGY,
    PAGE_RESEARCH_EXPERIMENTS,
    PAGE_SYSTEM_DIAGNOSTICS,
]

NAV_GROUPS: List[Tuple[str, List[str]]] = [
    (
        "Workspace",
        [
            PAGE_OVERVIEW,
            PAGE_LIVE_PLAYGROUND,
            PAGE_RISK_ASSESSMENT,
            PAGE_MODEL_PERFORMANCE,
            PAGE_DATASET_EXPLORER,
        ],
    ),
    (
        "Research",
        [
            PAGE_METHODOLOGY,
            PAGE_RESEARCH_EXPERIMENTS,
        ],
    ),
    (
        "System",
        [PAGE_SYSTEM_DIAGNOSTICS],
    ),
]

PAGE_KEYS: Dict[str, str] = {
    PAGE_OVERVIEW: "overview",
    PAGE_LIVE_PLAYGROUND: "live_playground",
    PAGE_RISK_ASSESSMENT: "risk_assessment",
    PAGE_MODEL_PERFORMANCE: "model_performance",
    PAGE_DATASET_EXPLORER: "dataset_explorer",
    PAGE_METHODOLOGY: "methodology",
    PAGE_RESEARCH_EXPERIMENTS: "research_experiments",
    PAGE_SYSTEM_DIAGNOSTICS: "system_diagnostics",
}


def render_sidebar() -> str:
    """Render the ToolGuard sidebar shell and return the active page name."""
    ensure_session_state()
    active = str(st.session_state[KEY_PAGE])
    if active not in PAGES:
        active = PAGE_OVERVIEW
        st.session_state[KEY_PAGE] = active

    project = cached_project_config()["project"]
    with st.sidebar:
        st.markdown(
            f"""
            <div class="tg-sidebar-brand">
              <div class="tg-brand-wrap">
                <div class="tg-brand-mark">TG</div>
                <div>
                  <div class="tg-brand-name">{project['app_name']}</div>
                  <div class="tg-brand-sub">SLM-ToolGate · {project['version']}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for section, pages in NAV_GROUPS:
            st.markdown(
                f'<div class="tg-nav-section">{section}</div>', unsafe_allow_html=True
            )
            for page_name in pages:
                st.button(
                    page_name,
                    key=f"nav_{PAGE_KEYS[page_name]}",
                    type="primary" if page_name == active else "secondary",
                    width="stretch",
                    on_click=set_page,
                    args=(page_name,),
                )

        try:
            cached_config_consistency()
            config_ok = True
        except Exception:
            config_ok = False
        dot_class = "tg-status-dot" if config_ok else "tg-status-dot warn"
        status_text = (
            "Presentation config mirrors frozen gate"
            if config_ok
            else "Configuration consistency check failed"
        )
        st.markdown(
            f"""
            <div class="tg-sidebar-policy">
              <strong>FROZEN PRIMARY POLICY</strong>
              <code>group_crc_alpha_0.05</code><br/>
              α = 0.05 &nbsp;·&nbsp; λ = 0.175017<br/>
              Execute iff calibrated p<sub>fail</sub> ≤ λ
            </div>
            <div class="tg-sidebar-status">
              <span class="{dot_class}"></span><span>{status_text}</span>
            </div>
            <div class="tg-sidebar-footer">
              Offline research pages are read-only and never generate Qwen
              responses or execute tools.<br/>
              Live Playground is the explicit opt-in live route: pinned FP16
              CUDA Qwen, frozen RiskGate, allowlisted process-isolated tools.
              It fails closed without a compatible GPU and requires an explicit
              model-load action.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return active
