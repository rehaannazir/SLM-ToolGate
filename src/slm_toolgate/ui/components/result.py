"""Decision and probability presentation components for Risk Assessment."""
from __future__ import annotations

from typing import Any

import streamlit as st

from ...utils.formatting import esc, pct
from .layout import badge


def decision_tone(decision: str) -> str:
    return "execute" if str(decision).upper() == "EXECUTE" else "abstain"


def decision_panel_html(outcome: Any) -> str:
    """Build the focused decision panel for one fresh inference outcome."""
    tone = decision_tone(outcome.decision)
    accent = "#65D6A5" if tone == "execute" else "#F0BC72"
    relation = "≤" if outcome.calibrated_probability <= outcome.lambda_value else ">"
    integrity_badge = badge(
        "Integrity verified" if outcome.integrity_ok else "Integrity check failed",
        "pass" if outcome.integrity_ok else "fail",
    )
    timing_badge = badge(f"{outcome.inference_duration_ms:.2f} ms inference", "info")
    match_badge = badge(
        "Matches frozen Phase 4"
        if outcome.probabilities_match and outcome.decision_matches
        else "Phase 4 mismatch",
        "pass" if outcome.probabilities_match and outcome.decision_matches else "fail",
    )
    return f"""
    <div class="tg-decision-panel" style="--tg-accent:{accent};">
      <div class="tg-decision-top">
        <div>
          <div class="tg-decision-eyebrow">Fresh RiskGate decision · {esc(outcome.record_id)}</div>
          <div class="tg-decision-value">{esc(outcome.decision)}</div>
          <div class="tg-decision-rule">
            Calibrated p<sub>fail</sub> = <strong>{outcome.calibrated_probability:.6f}</strong>
            {relation} frozen λ = <strong>{outcome.lambda_value:.6f}</strong>
          </div>
        </div>
        <div class="tg-decision-meta">
          {integrity_badge} {timing_badge} {match_badge}
        </div>
      </div>
    </div>
    """


def probability_gauge_html(outcome: Any) -> str:
    """Build a calibrated-probability gauge with the frozen λ marker."""
    tone = decision_tone(outcome.decision)
    fill = "#67E3D0" if tone == "execute" else "#F0BC72"
    fill_gradient = (
        "linear-gradient(90deg, #65D6A5, #67E3D0)"
        if tone == "execute"
        else "linear-gradient(90deg, #D99A54, #F0BC72)"
    )
    value_pct = max(0.0, min(100.0, float(outcome.calibrated_probability) * 100.0))
    lambda_pct = max(0.0, min(100.0, float(outcome.lambda_value) * 100.0))
    lambda_color = "#F07D85"
    return f"""
    <div class="tg-gauge" aria-label="Calibrated failure probability {pct(outcome.calibrated_probability, 2)} versus frozen lambda {outcome.lambda_value:.4f}">
      <div class="tg-gauge-track">
        <div class="tg-gauge-fill" style="width:{value_pct:.2f}%;background:{fill_gradient};"></div>
        <div class="tg-gauge-lambda" style="left:{lambda_pct:.2f}%;background:{lambda_color};">
          <div class="tg-gauge-label" style="left:{lambda_pct:.2f}%;color:{lambda_color};">frozen λ = {outcome.lambda_value:.4f}</div>
        </div>
      </div>
      <div class="tg-gauge-axis">
        <span>0.000</span>
        <span style="color:{fill};font-weight:650;">calibrated p_fail = {outcome.calibrated_probability:.6f}</span>
        <span>1.000</span>
      </div>
    </div>
    """


def render_decision_panel(outcome: Any) -> None:
    st.markdown(decision_panel_html(outcome), unsafe_allow_html=True)
    st.markdown(probability_gauge_html(outcome), unsafe_allow_html=True)
