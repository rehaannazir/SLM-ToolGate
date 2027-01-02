"""ToolGuard: ML-powered risk assessment for small language model tool calls.

Run with:
    streamlit run app.py

Thin application router. All ML policy behavior lives in the frozen
``src/gate`` package; ToolGuard only presents frozen evidence and delegates
fresh inference to ``RiskGate.from_artifacts()`` / ``RiskGate.evaluate()``.
The seven research destinations are local and read-only over frozen evidence.
The separate **Live Playground** destination is the explicit live route: it
loads the pinned Qwen adapter on CUDA via the cached production service and
may execute allowlisted tools only through the controlled executor. It fails
closed when CUDA or pinned weights are unavailable and never accesses the
network or credentials.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.ui.navigation import (  # noqa: E402
    PAGE_DATASET_EXPLORER,
    PAGE_LIVE_PLAYGROUND,
    PAGE_METHODOLOGY,
    PAGE_MODEL_PERFORMANCE,
    PAGE_OVERVIEW,
    PAGE_RESEARCH_EXPERIMENTS,
    PAGE_RISK_ASSESSMENT,
    PAGE_SYSTEM_DIAGNOSTICS,
    render_sidebar,
)
from slm_toolgate.ui.pages import (  # noqa: E402
    dataset_explorer,
    live_playground,
    methodology,
    model_performance,
    overview,
    research_experiments,
    risk_assessment,
    system_diagnostics,
)
from slm_toolgate.ui.state import ensure_session_state  # noqa: E402
from slm_toolgate.ui.theme import inject_theme  # noqa: E402

st.set_page_config(
    page_title="ToolGuard | SLM-ToolGate",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_RENDERERS = {
    PAGE_OVERVIEW: overview.render,
    PAGE_LIVE_PLAYGROUND: live_playground.render,
    PAGE_RISK_ASSESSMENT: risk_assessment.render,
    PAGE_MODEL_PERFORMANCE: model_performance.render,
    PAGE_DATASET_EXPLORER: dataset_explorer.render,
    PAGE_METHODOLOGY: methodology.render,
    PAGE_RESEARCH_EXPERIMENTS: research_experiments.render,
    PAGE_SYSTEM_DIAGNOSTICS: system_diagnostics.render,
}


def main() -> None:
    ensure_session_state()
    inject_theme()
    active = render_sidebar()
    renderer = PAGE_RENDERERS.get(active, overview.render)
    renderer()


if __name__ == "__main__":
    main()
