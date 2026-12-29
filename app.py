"""ToolGuard: ML-powered risk assessment for small language model tool calls.

Run with:
    streamlit run app.py

The application is a local, read-only demonstration layer over the frozen
SLM-ToolGate research artifacts. It performs fresh inference on recorded
benchmark feature vectors through the existing RiskGate implementation; it
does not call Qwen, generate new model responses, or execute external tools.
"""
from __future__ import annotations

import html
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.config import (  # noqa: E402
    load_crc_config,
    load_features_config,
    load_model_config,
    load_project_config,
    validate_config_consistency,
)
from slm_toolgate.data import (  # noqa: E402
    category_summary,
    dataset_overview,
    feature_missingness_table,
    get_presets,
    get_public_record,
    load_cohort,
    locked_test_ids,
    reveal_ground_truth,
    split_summary_table,
)
from slm_toolgate.integrity import (  # noqa: E402
    collect_integrity_checks,
    verify_artifact_manifest,
)
from slm_toolgate.metrics import (  # noqa: E402
    all_execute_metrics,
    calibration_comparison,
    category_diagnostics,
    crc_comparison,
    cross_model_feasibility,
    figure_catalog,
    key_findings,
    model_comparison,
    offline_replay_summary,
    phase5_comparison,
    primary_policy_metrics,
    schema_drift_metrics,
    split_distribution_audit,
    split_metadata,
    test_calibration_metrics,
    test_confusion_matrix,
    test_model_metrics,
    window_recalibration_summary,
    window_threshold_stability,
)
from slm_toolgate.model import (  # noqa: E402
    model_information,
    run_fresh_inference,
    verify_all_locked_test_predictions,
)

PAGE_SYSTEM_OVERVIEW = "System Overview"
PAGE_LIVE_RISK = "Live Risk Assessment"
PAGE_MODEL_PERFORMANCE = "Model Performance"
PAGE_DATASET_EXPLORER = "Dataset Explorer"
PAGE_HOW_IT_WORKS = "How the System Works"
PAGE_RESEARCH_EXPERIMENTS = "Research Experiments"
PAGE_SYSTEM_INFO = "System Information"
PAGES = [
    PAGE_SYSTEM_OVERVIEW,
    PAGE_LIVE_RISK,
    PAGE_MODEL_PERFORMANCE,
    PAGE_DATASET_EXPLORER,
    PAGE_HOW_IT_WORKS,
    PAGE_RESEARCH_EXPERIMENTS,
    PAGE_SYSTEM_INFO,
]

st.set_page_config(
    page_title="ToolGuard | SLM-ToolGate",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Formatting and UI helpers
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    return html.escape(str(value))


def _pct(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_feature(value: Any) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e12:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


def badge(text: str, tone: str = "neutral") -> str:
    tones = {
        "execute": "background:#dcfce7;color:#166534;border:1px solid #86efac;",
        "abstain": "background:#ffedd5;color:#9a3412;border:1px solid #fdba74;",
        "pass": "background:#dcfce7;color:#166534;border:1px solid #86efac;",
        "fail": "background:#fee2e2;color:#991b1b;border:1px solid #fca5a5;",
        "info": "background:#e0f2fe;color:#075985;border:1px solid #7dd3fc;",
        "neutral": "background:#f1f5f9;color:#334155;border:1px solid #cbd5e1;",
        "warn": "background:#fef3c7;color:#92400e;border:1px solid #fcd34d;",
    }
    return (
        f'<span style="display:inline-block;padding:0.2rem 0.65rem;'
        f'border-radius:999px;font-size:0.78rem;font-weight:650;'
        f'letter-spacing:0.01em;{tones.get(tone, tones["neutral"])}">'
        f"{_esc(text)}</span>"
    )


def metric_card(
    label: str,
    value: str,
    helper: str = "",
    tone: str = "neutral",
) -> None:
    accents = {
        "execute": "#16a34a",
        "abstain": "#ea580c",
        "info": "#0284c7",
        "neutral": "#475569",
        "warn": "#d97706",
        "fail": "#dc2626",
    }
    accent = accents.get(tone, accents["neutral"])
    st.markdown(
        f"""
        <div style="border:1px solid #e2e8f0;border-left:5px solid {accent};
        border-radius:12px;padding:0.85rem 1rem;background:#ffffff;
        box-shadow:0 1px 2px rgba(15,23,42,0.04);min-height:96px;">
          <div style="font-size:0.78rem;color:#64748b;text-transform:uppercase;
          letter-spacing:0.05em;font-weight:700;">{_esc(label)}</div>
          <div style="font-size:1.65rem;line-height:1.25;font-weight:730;
          color:#0f172a;margin-top:0.2rem;">{_esc(value)}</div>
          <div style="font-size:0.78rem;color:#64748b;margin-top:0.25rem;">{_esc(helper)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_intro(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom:0.9rem;">
          <div style="font-size:0.78rem;font-weight:700;color:#0284c7;
          letter-spacing:0.08em;text-transform:uppercase;">ToolGuard</div>
          <h2 style="margin:0.1rem 0 0.25rem 0;color:#0f172a;">{_esc(title)}</h2>
          <div style="color:#475569;max-width:980px;line-height:1.5;">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def scope_callout(title: str, body: str, tone: str = "info") -> None:
    colors = {
        "info": ("#f0f9ff", "#bae6fd", "#0c4a6e"),
        "warn": ("#fffbeb", "#fde68a", "#78350f"),
        "neutral": ("#f8fafc", "#e2e8f0", "#334155"),
    }
    bg, border, fg = colors.get(tone, colors["info"])
    st.markdown(
        f"""
        <div style="background:{bg};border:1px solid {border};border-radius:10px;
        padding:0.8rem 1rem;color:{fg};font-size:0.9rem;line-height:1.45;">
          <strong>{_esc(title)}</strong> {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


def go_to_page(page_name: str) -> None:
    st.session_state["navigation"] = page_name
    st.rerun()


def _clear_inference() -> None:
    st.session_state.pop("inference_bundle", None)


def _select_preset(record_id: str) -> None:
    st.session_state["selected_record_id"] = record_id
    st.session_state.pop("inference_bundle", None)


def _percentage_bar(value: float, threshold: float) -> str:
    value_pct = max(0.0, min(100.0, float(value) * 100.0))
    threshold_pct = max(0.0, min(100.0, float(threshold) * 100.0))
    return f"""
    <div style="position:relative;height:18px;background:#e2e8f0;border-radius:999px;
    margin:0.45rem 0 0.9rem 0;overflow:visible;">
      <div style="height:18px;width:{value_pct:.2f}%;background:linear-gradient(90deg,#0ea5e9,#0284c7);
      border-radius:999px;"></div>
      <div style="position:absolute;left:{threshold_pct:.2f}%;top:-7px;height:32px;width:2px;
      background:#dc2626;"></div>
      <div style="position:absolute;left:{threshold_pct:.2f}%;top:24px;transform:translateX(-50%);
      font-size:0.7rem;color:#b91c1c;white-space:nowrap;">frozen λ = {threshold:.4f}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# Global styling and sidebar
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1420px;}
      div[data-testid="stMetricValue"] {font-size: 1.45rem;}
      .stTabs [data-baseweb="tab-list"] {gap: 0.35rem;}
      .stTabs [data-baseweb="tab"] {border-radius: 8px 8px 0 0;}
      .tg-brand {font-size: 1.35rem;font-weight: 800;color:#0f172a;letter-spacing:-0.02em;}
      .tg-sub {font-size:0.78rem;color:#64748b;margin-top:-0.2rem;}
      .tg-side-card {background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
      padding:0.7rem 0.8rem;font-size:0.78rem;color:#334155;line-height:1.45;}
}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="tg-brand">🛡️ ToolGuard</div>'
        '<div class="tg-sub">SLM-ToolGate selective execution</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if "navigation" not in st.session_state:
        st.session_state["navigation"] = PAGE_SYSTEM_OVERVIEW
    page = st.radio(
        "Navigate",
        PAGES,
        key="navigation",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        """
        <div class="tg-side-card">
          <strong>Frozen primary policy</strong><br/>
          <code>group_crc_alpha_0.05</code><br/>
          α = 0.05 &nbsp;·&nbsp; λ = 0.175017<br/>
          Execute iff calibrated p<sub>fail</sub> ≤ λ
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Local research demo. Fresh inference runs on recorded benchmark "
        "feature vectors only; no external tool execution and no new Qwen "
        "response generation."
    )

# Fail fast if YAML presentation configs drift from frozen gate constants.
try:
    CONFIG_STATUS = validate_config_consistency()
except Exception as exc:  # pragma: no cover - configuration corruption path
    st.error(f"Configuration integrity error: {exc}")
    st.stop()


# ===========================================================================
# PAGE 1: SYSTEM OVERVIEW
# ===========================================================================
def render_system_overview() -> None:
    project = load_project_config()
    findings = key_findings()
    st.markdown(
        f"""
        <div style="background:linear-gradient(120deg,#0f172a 0%,#0c4a6e 65%,#0369a1 100%);
        border-radius:18px;padding:1.65rem 1.8rem;color:white;margin-bottom:1.1rem;">
          <div style="font-size:0.78rem;letter-spacing:0.12em;text-transform:uppercase;
          color:#bae6fd;font-weight:700;">{_esc(project['project']['title'])}</div>
          <div style="font-size:2.35rem;font-weight:800;letter-spacing:-0.03em;
          margin:0.25rem 0 0.35rem 0;">ToolGuard</div>
          <div style="font-size:1.02rem;color:#e0f2fe;max-width:900px;line-height:1.5;">
            {_esc(project['project']['subtitle'])}. Predict tool-call failure risk,
            calibrate the probability, and apply a frozen conformal risk control
            threshold to decide <strong>EXECUTE</strong> or <strong>ABSTAIN</strong>.
          </div>
          <div style="margin-top:0.85rem;">
            {badge('Frozen LightGBM C', 'info')}
            {badge('Frozen Platt calibrator', 'info')}
            {badge('Group CRC α = 0.05 · λ = 0.175017', 'warn')}
            {badge('Offline research demo', 'neutral')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    with cols[0]:
        metric_card(
            "Locked-test coverage",
            _pct(findings["coverage"]),
            f"{findings['executed']} executed / {findings['n_test']} test records",
            "info",
        )
    with cols[1]:
        metric_card(
            "Empirical joint risk",
            _num(findings["joint_risk"]),
            f"{findings['executed_failures']} executed failures; α = 0.05",
            "execute",
        )
    with cols[2]:
        metric_card(
            "Failures avoided vs all-execute",
            f"{findings['all_execute_failures'] - findings['executed_failures']}",
            f"All-execute baseline: {findings['all_execute_failures']} failures ({_pct(findings['all_execute_risk'])})",
            "execute",
        )
    with cols[3]:
        metric_card(
            "Calibrated test ECE",
            _num(findings["calibrated_ece"]),
            f"Brier {_num(findings['calibrated_brier'])} · AP {_num(findings['calibrated_ap'])}",
            "neutral",
        )

    st.write("")
    left, right = st.columns([1.35, 1.0])
    with left:
        st.subheader("What this system does")
        st.markdown(
            """
            A small language model can propose tool calls that are syntactically
            plausible but wrong: a missing required argument, an invented parameter,
            or an ungrounded value. ToolGuard estimates the probability that a
            recorded call is a failure and then applies a **frozen selective-execution
            policy**:

            1. Read the exact **18 Configuration C features** for a recorded tool call.
            2. Score it with the frozen **LightGBM Configuration C** model.
            3. Map the raw score to a calibrated failure probability with the frozen
               **Platt calibrator**.
            4. Apply the frozen **group-level conformal risk control (CRC)** rule:
               `EXECUTE` if `calibrated p_fail <= λ`, otherwise `ABSTAIN / escalate`.
            5. Log probabilities, threshold, decision, timing, and artifact integrity.

            **Important scope.** ToolGuard performs *fresh inference on recorded
            benchmark feature vectors*. It does **not** generate new Qwen responses
            for arbitrary prompts and does **not** execute external tools.
            """
        )
        st.subheader("Pipeline at a glance")
        steps = [
            ("1", "Recorded feature vector", "Exact 18-feature schema; only 3 approved structural-missing fields."),
            ("2", "LightGBM C", "Frozen Phase 2 pipeline computes raw failure probability."),
            ("3", "Platt calibration", "Frozen Phase 3 calibrator maps score to calibrated p_fail."),
            ("4", "CRC threshold", "Execute iff calibrated p_fail <= 0.175017 at alpha 0.05."),
            ("5", "Decision + audit", "EXECUTE / ABSTAIN, reason, timing, and hash verification."),
        ]
        step_cols = st.columns(5)
        for col, (number, heading, text) in zip(step_cols, steps):
            with col:
                st.markdown(
                    f"""
                    <div style="border:1px solid #e2e8f0;border-radius:12px;padding:0.75rem;
                    background:#ffffff;height:150px;">
                      <div style="color:#0284c7;font-weight:800;font-size:0.8rem;">STEP {number}</div>
                      <div style="font-weight:700;color:#0f172a;font-size:0.88rem;margin:0.2rem 0;">{_esc(heading)}</div>
                      <div style="font-size:0.75rem;color:#64748b;line-height:1.38;">{_esc(text)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right:
        st.subheader("Evaluation at a glance")
        st.dataframe(
            pd.DataFrame(
                [
                    ["Frozen cohort", "2,431 rows · 2,296 groups · 10 categories"],
                    ["Split protocol", "1,215 train / 608 calibration / 608 locked test; 0 group overlap"],
                    ["Model selection", f"Grouped-CV LightGBM C · mean AP {_num(findings['cv_lightgbm_ap'])}"],
                    ["Calibration selection", f"Grouped-CV Platt · Brier {_num(findings['cv_platt_brier'])} · ECE {_num(findings['cv_platt_ece'])}"],
                    ["Locked test (descriptive)", f"Coverage {_pct(findings['coverage'])} · joint risk {_num(findings['joint_risk'])}"],
                    ["Offline replay", f"{findings['replay_records']} records · {findings['replay_decision_mismatches']} decision mismatches"],
                ],
                columns=["Item", "Frozen evidence"],
            ),
            hide_index=True,
            width="stretch",
        )
        scope_callout(
            "Evidence-scope reminder:",
            "Grouped CV, calibration-partition CRC, locked-test evaluation, and "
            "Phase 5 diagnostics are separate evidence scopes. A single frozen "
            "test split does not prove a distribution-free deployment guarantee, "
            "and CRC does not control the conditional failure rate among executed calls.",
            "warn",
        )
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            st.button(
                "Open Live Risk Assessment →",
                width="stretch",
                type="primary",
                on_click=go_to_page,
                args=(PAGE_LIVE_RISK,),
            )
        with c2:
            st.button(
                "Explore Model Performance →",
                width="stretch",
                on_click=go_to_page,
                args=(PAGE_MODEL_PERFORMANCE,),
            )

    st.divider()
    st.subheader("Trust and transparency")
    t1, t2, t3 = st.columns(3)
    with t1:
        metric_card(
            "Frozen artifacts verified",
            "119 files",
            "SHA-256 snapshot checks protect Phase 1-4 outputs",
            "execute",
        )
    with t2:
        metric_card(
            "Fresh inference vs Phase 4",
            "0 mismatches",
            "All 608 locked-test decisions and probabilities reproduced",
            "execute",
        )
    with t3:
        metric_card(
            "Real model + calibrator",
            "No mock logic",
            "ToolGuard calls the existing RiskGate implementation directly",
            "info",
        )


# ===========================================================================
# PAGE 2: LIVE RISK ASSESSMENT
# ===========================================================================
def _render_question(question: Any) -> None:
    if isinstance(question, list):
        found = False
        for turn in question:
            messages = turn if isinstance(turn, list) else [turn]
            for message in messages:
                if isinstance(message, dict) and message.get("role") == "user":
                    st.markdown("**User request**")
                    st.write(message.get("content", ""))
                    found = True
        if found:
            return
    st.json(question)


def render_live_risk_assessment() -> None:
    section_intro(
        "Live Risk Assessment",
        "Select one real locked-test record, inspect its schema and exact feature "
        "vector, then run fresh inference through the frozen LightGBM → Platt → CRC "
        "policy. The recorded ground-truth label is hidden until inference completes.",
    )
    presets = get_presets()
    st.markdown("**Verified demonstration presets**")
    preset_cols = st.columns(3)
    for column, preset in zip(preset_cols, presets):
        with column:
            st.button(
                preset["label"],
                key=f"preset_{preset['id']}",
                width="stretch",
                on_click=_select_preset,
                args=(preset["id"],),
            )
            st.caption(
                f"Frozen policy: **{preset['expected_decision']}** · "
                f"p_fail = {preset['frozen_calibrated_probability']:.6f}"
            )

    ids = locked_test_ids()
    if "selected_record_id" not in st.session_state:
        st.session_state["selected_record_id"] = ids[0]
    if st.session_state["selected_record_id"] not in ids:
        st.session_state["selected_record_id"] = ids[0]

    categories = {
        record_id: str(
            load_cohort().set_index("id").loc[record_id, "category_short"]
        )
        for record_id in ids
    }

    def _format_choice(record_id: str) -> str:
        return f"{record_id}  ·  {categories.get(record_id, 'unknown category')}"

    selected_id = st.selectbox(
        "Select a locked-test record (608 available)",
        options=ids,
        format_func=_format_choice,
        key="selected_record_id",
        on_change=_clear_inference,
    )
    record = get_public_record(selected_id)

    meta_cols = st.columns(4)
    with meta_cols[0]:
        metric_card("Record ID", record["id"], "Locked test split", "info")
    with meta_cols[1]:
        metric_card("Category", record["category_short"], "Benchmark category", "neutral")
    with meta_cols[2]:
        metric_card(
            "Near-duplicate group",
            record["group_id"],
            "Group is never split across partitions",
            "neutral",
        )
    with meta_cols[3]:
        metric_card(
            "Raw fields available",
            str(len(record["field_inventory"])),
            "Ground-truth fields redacted pre-inference",
            "warn",
        )

    if record.get("model_id"):
        st.caption(
            f"Recorded source: {record.get('model_id')} · evaluation "
            f"{record.get('evaluation_type')} · task {record.get('task_type')} · "
            f"benchmark {record.get('benchmark_category')}"
        )

    left, right = st.columns([1.05, 1.0])
    with left:
        st.subheader("Record inspection (label hidden)")
        st.markdown(
            badge("Ground truth hidden until inference", "warn")
            + " "
            + badge(f"Category: {record['category_short']}", "info"),
            unsafe_allow_html=True,
        )
        st.write("")
        if record.get("question") is not None:
            _render_question(record["question"])
        if record.get("tools"):
            tools = record["tools"] if isinstance(record["tools"], list) else [record["tools"]]
            tool_names = []
            for tool in tools:
                if isinstance(tool, dict):
                    tool_names.append(tool.get("name", "unnamed tool"))
            st.markdown(f"**Offered tools ({len(tools)})**")
            if tool_names:
                st.write(", ".join(f"`{name}`" for name in tool_names[:12]))
            with st.expander("Inspect full offered tool schema JSON"):
                st.json(record["tools"])
        if record.get("parsed_calls") is not None:
            st.markdown("**Recorded candidate call(s) from the SLM run**")
            calls = record["parsed_calls"]
            if isinstance(calls, list) and calls:
                rows = []
                for call in calls:
                    if isinstance(call, dict):
                        rows.append(
                            {
                                "name": call.get("name"),
                                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
                            }
                        )
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            with st.expander("Inspect candidate calls JSON and recorded raw response"):
                st.json(record["parsed_calls"])
                if record.get("raw_response"):
                    st.code(str(record["raw_response"]), language="text")

    with right:
        st.subheader("Exact 18-feature input vector")
        features_meta = {item["name"]: item for item in load_features_config()["features"]}
        feature_rows = []
        for name, value in record["feature_vector"].items():
            meta = features_meta.get(name, {})
            is_missing = value is None
            feature_rows.append(
                {
                    "feature": name,
                    "family": meta.get("family", ""),
                    "value": _fmt_feature(value),
                    "status": (
                        "approved structural missing (median imputation)"
                        if is_missing
                        else "supplied"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(feature_rows),
            hide_index=True,
            width="stretch",
            height=394,
        )
        st.caption(
            "Configuration C order is fixed; only schema_complexity, "
            "argument_count_ratio, and query_tool_cosine may be missing."
        )
        with st.expander("Raw record field inventory (label fields protected)"):
            inventory = pd.DataFrame(record["field_inventory"])
            if not inventory.empty:
                inventory["non_null"] = inventory["non_null"].map(
                    {True: "present", False: "missing"}
                )
                st.dataframe(inventory, hide_index=True, width="stretch")
            st.caption(
                "Ground-truth and label fields are intentionally excluded from the "
                "public pre-inference record."
            )

    st.divider()
    infer_left, infer_right = st.columns([1.0, 2.0])
    with infer_left:
        run_clicked = st.button(
            "▶ Run fresh inference",
            type="primary",
            width="stretch",
            help="Runs the actual frozen LightGBM C model, Platt calibrator, and CRC decision.",
        )
    with infer_right:
        st.caption(
            "On click, ToolGuard re-verifies frozen inputs, validates all 18 features "
            "through the existing RiskGate, runs a fresh prediction, applies calibration "
            "and CRC, measures latency, and compares the result with the frozen Phase 4 row."
        )

    if run_clicked:
        with st.spinner("Verifying frozen artifacts and running fresh inference…"):
            try:
                outcome = run_fresh_inference(selected_id)
                truth = reveal_ground_truth(selected_id)
                st.session_state["inference_bundle"] = {
                    "record_id": selected_id,
                    "outcome": outcome,
                    "truth": truth,
                }
            except Exception as exc:
                st.session_state.pop("inference_bundle", None)
                st.error(f"Fresh inference failed: {type(exc).__name__}: {exc}")

    bundle = st.session_state.get("inference_bundle")
    if bundle and bundle.get("record_id") == selected_id:
        outcome = bundle["outcome"]
        truth = bundle["truth"]
        tone = "execute" if outcome.decision == "EXECUTE" else "abstain"
        banner_color = "#15803d" if outcome.decision == "EXECUTE" else "#c2410c"
        banner_bg = "#f0fdf4" if outcome.decision == "EXECUTE" else "#fff7ed"
        banner_border = "#86efac" if outcome.decision == "EXECUTE" else "#fdba74"
        threshold_relation = "≤" if outcome.calibrated_probability <= outcome.lambda_value else ">"
        st.markdown(
            f"""
            <div style="background:{banner_bg};border:2px solid {banner_border};
            border-radius:14px;padding:1.05rem 1.2rem;margin-top:0.4rem;">
              <div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;align-items:center;">
                <div>
                  <div style="font-size:0.75rem;color:#475569;font-weight:700;
                  text-transform:uppercase;letter-spacing:0.08em;">Fresh inference decision</div>
                  <div style="font-size:1.85rem;font-weight:800;color:{banner_color};">
                    {_esc(outcome.decision)}
                  </div>
                  <div style="color:#334155;font-size:0.9rem;">
                    Calibrated p<sub>fail</sub> = <strong>{outcome.calibrated_probability:.6f}</strong>
                    {threshold_relation} frozen λ = <strong>{outcome.lambda_value:.6f}</strong>
                  </div>
                </div>
                <div style="text-align:right;">
                  {badge("Integrity verified" if outcome.integrity_ok else "Integrity check failed", "pass" if outcome.integrity_ok else "fail")}
                  {badge(f"{outcome.inference_duration_ms:.2f} ms inference", "info")}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        res_cols = st.columns(5)
        with res_cols[0]:
            metric_card(
                "Raw LightGBM probability",
                f"{outcome.raw_probability:.6f}",
                "Frozen Phase 2 model output",
                "neutral",
            )
        with res_cols[1]:
            metric_card(
                "Calibrated p_fail",
                f"{outcome.calibrated_probability:.6f}",
                "Frozen Platt output used by CRC",
                tone,
            )
        with res_cols[2]:
            metric_card(
                "Frozen threshold λ",
                f"{outcome.lambda_value:.6f}",
                f"α = {outcome.alpha:g} · {outcome.policy}",
                "info",
            )
        with res_cols[3]:
            metric_card(
                "Decision",
                outcome.decision,
                "Execute iff p_fail ≤ λ",
                tone,
            )
        with res_cols[4]:
            metric_card(
                "Inference duration",
                f"{outcome.inference_duration_ms:.2f} ms",
                "Validation + prediction + calibration + decision",
                "neutral",
            )

        st.markdown(
            _percentage_bar(outcome.calibrated_probability, outcome.lambda_value),
            unsafe_allow_html=True,
        )
        st.markdown(f"**Policy reason:** `{outcome.reason}`")
        if outcome.missing_imputed_features:
            st.info(
                "Approved structural missing value(s) handled by the frozen fitted "
                "median imputer: "
                + ", ".join(outcome.missing_imputed_features)
            )
        else:
            st.caption("All 18 feature values were supplied; no imputation was needed.")

        st.subheader("Fresh inference vs frozen Phase 4 prediction")
        comparison_df = pd.DataFrame(
            [
                {
                    "Quantity": "Raw probability",
                    "Fresh inference": f"{outcome.raw_probability:.9f}",
                    "Frozen Phase 4": f"{outcome.frozen_raw_probability:.9f}",
                    "Absolute diff": f"{outcome.raw_abs_diff:.3e}",
                },
                {
                    "Quantity": "Calibrated probability",
                    "Fresh inference": f"{outcome.calibrated_probability:.9f}",
                    "Frozen Phase 4": f"{outcome.frozen_calibrated_probability:.9f}",
                    "Absolute diff": f"{outcome.calibrated_abs_diff:.3e}",
                },
                {
                    "Quantity": "Decision",
                    "Fresh inference": outcome.decision,
                    "Frozen Phase 4": outcome.frozen_decision,
                    "Absolute diff": "match" if outcome.decision_matches else "MISMATCH",
                },
            ]
        )
        st.dataframe(comparison_df, hide_index=True, width="stretch")
        if outcome.probabilities_match and outcome.decision_matches:
            st.success("Verified: fresh inference reproduces the frozen Phase 4 prediction for this record.")
        else:
            st.error("Fresh inference does not match the frozen Phase 4 prediction. Investigate immediately.")

        st.divider()
        st.subheader("Recorded outcome — revealed after inference")
        st.warning(
            "Ground truth is shown only after the fresh inference step. "
            "This is a descriptive evaluation on a frozen benchmark record, not a live tool execution."
        )
        truth_cols = st.columns(3)
        with truth_cols[0]:
            metric_card(
                "Recorded label",
                truth["ground_truth_label"],
                "y_loss = 1 means the original call failed official AST evaluation",
                "fail" if truth["y_loss"] == 1 else "execute",
            )
        with truth_cols[1]:
            if outcome.decision == "EXECUTE":
                result_text = "Executed failure" if truth["y_loss"] == 1 else "Correctly executed success"
                helper = "Abstention would have avoided this failure" if truth["y_loss"] == 1 else "Execution was appropriate on this record"
                outcome_tone = "fail" if truth["y_loss"] == 1 else "execute"
            else:
                result_text = "Failure avoided by abstention" if truth["y_loss"] == 1 else "Over-abstention on a successful call"
                helper = "Escalation prevented a likely failure" if truth["y_loss"] == 1 else "Coverage cost of abstaining"
                outcome_tone = "execute" if truth["y_loss"] == 1 else "abstain"
            metric_card("Policy outcome", result_text, helper, outcome_tone)
        with truth_cols[2]:
            metric_card(
                "AST error type",
                truth.get("ast_error_type") or "—",
                "Null/— when no AST error category is recorded",
                "neutral",
            )
        with st.expander("Inspect revealed ground truth JSON and original raw response"):
            st.markdown("**Ground truth JSON**")
            st.json(truth.get("ground_truth"))
            if truth.get("raw_response"):
                st.markdown("**Original raw response**")
                st.code(str(truth["raw_response"]), language="text")
        st.caption(
            "Decision boundary note: the category-specific results are descriptive only; "
            "CRC controls expected bounded joint/group loss under exchangeability, not "
            "the conditional failure rate among executed calls."
        )
    else:
        st.info(
            "Ground truth is hidden. Click **Run fresh inference** to run the real "
            "RiskGate and reveal the recorded outcome afterwards."
        )


# ===========================================================================
# PAGE 3: MODEL PERFORMANCE
# ===========================================================================
def _render_figure(key: str, width: str = "stretch") -> None:
    item = figure_catalog().get(key)
    if item and item.get("available"):
        st.image(str(item["path"]), caption=f"{item['title']} — {item['scope']}", width="stretch")
    else:
        st.caption(f"Figure `{key}` is not available in this workspace.")


def render_model_performance() -> None:
    section_intro(
        "Model Performance",
        "Frozen evidence from training grouped cross-validation, calibration-partition "
        "CRC, and the descriptive single-split locked-test evaluation. No metric on "
        "this page was recomputed from scratch; values are read from frozen result files.",
    )
    tabs = st.tabs(
        [
            "Locked-test evaluation",
            "Model & calibration selection",
            "Category diagnostics",
            "Evidence figures",
        ]
    )
    with tabs[0]:
        findings = key_findings()
        primary = primary_policy_metrics()
        cols = st.columns(5)
        with cols[0]:
            metric_card("Executed", f"{findings['executed']} / {findings['n_test']}", f"Coverage {_pct(findings['coverage'])}", "info")
        with cols[1]:
            metric_card("Executed failures", str(findings["executed_failures"]), f"All-execute baseline: {findings['all_execute_failures']}", "execute")
        with cols[2]:
            metric_card("Empirical joint risk", _num(findings["joint_risk"]), "α = 0.05", "execute")
        with cols[3]:
            metric_card("Group bounded loss", _num(findings["group_loss"]), "Mean across 578 groups", "neutral")
        with cols[4]:
            metric_card("Conditional failure rate", _num(findings["conditional_failure_rate"]), "Not controlled by CRC", "warn")
        st.caption(
            "Evidence scope: locked test, single frozen split, 608 rows / 578 groups. "
            "These are descriptive results, not a deployment guarantee."
        )
        st.subheader("Probability model metrics (locked test)")
        model_df = test_model_metrics()[
            [
                "probability_source",
                "n",
                "average_precision",
                "roc_auc",
                "brier_score",
                "log_loss",
                "ece_10_bin",
                "precision_at_threshold",
                "recall_at_threshold",
                "f1_at_threshold",
                "accuracy_at_threshold",
            ]
        ].rename(
            {
                "probability_source": "Probability source",
                "n": "N",
                "average_precision": "AP",
                "roc_auc": "ROC-AUC",
                "brier_score": "Brier",
                "log_loss": "Log loss",
                "ece_10_bin": "ECE (10 bins)",
                "precision_at_threshold": "Precision @0.5",
                "recall_at_threshold": "Recall @0.5",
                "f1_at_threshold": "F1 @0.5",
                "accuracy_at_threshold": "Accuracy @0.5",
            }
        )
        st.dataframe(model_df, hide_index=True, width="stretch")
        st.caption(
            "At fixed 0.5 probability threshold only. The deployed selective-execution "
            "decision instead uses the frozen CRC threshold λ = 0.175017 on calibrated p_fail."
        )
        st.subheader("Selective-execution policies (locked test)")
        policy_df = pd.DataFrame(
            [
                {
                    "Policy": "Frozen group CRC α=0.05",
                    "λ": f"{primary['lambda_selected']:.6f}",
                    "Executed": int(primary["executed_calls"]),
                    "Abstained": int(primary["abstained_calls"]),
                    "Coverage": _pct(primary["execution_coverage"]),
                    "Executed failures": int(primary["executed_failures"]),
                    "Joint risk": _num(primary["empirical_joint_risk"]),
                    "Group loss": _num(primary["group_level_mean_bounded_loss"]),
                    "Conditional rate": _num(primary["conditional_failure_rate"]),
                },
                {
                    "Policy": "All-execute baseline",
                    "λ": "1.000000",
                    "Executed": int(primary["n_test_observations"]),
                    "Abstained": 0,
                    "Coverage": "100.0%",
                    "Executed failures": int(all_execute_metrics()["executed_failures"]),
                    "Joint risk": _num(all_execute_metrics()["empirical_joint_risk"]),
                    "Group loss": _num(all_execute_metrics()["group_level_mean_bounded_loss"]),
                    "Conditional rate": _num(all_execute_metrics()["conditional_failure_rate"]),
                },
            ]
        )
        st.dataframe(policy_df, hide_index=True, width="stretch")
        st.subheader("Calibration metrics at fixed 0.5 decision threshold")
        st.dataframe(
            test_calibration_metrics()[
                [
                    "probability_source",
                    "brier_score",
                    "log_loss",
                    "ece_10_bin",
                    "mean_predicted_probability",
                    "observed_failure_rate",
                ]
            ].rename(
                {
                    "probability_source": "Probability source",
                    "brier_score": "Brier score",
                    "log_loss": "Log loss",
                    "ece_10_bin": "ECE (10 bins)",
                    "mean_predicted_probability": "Mean predicted p",
                    "observed_failure_rate": "Observed failure rate",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.subheader("Confusion matrices at 0.5 (secondary fixed-threshold view)")
        st.dataframe(test_confusion_matrix(), hide_index=True, width="stretch")

    with tabs[1]:
        st.subheader("Training grouped 5-fold CV: model comparison")
        st.caption("Evidence scope: training partition only. Used to select the frozen model before test lock.")
        model_cmp = model_comparison()
        display_cols = [
            "algorithm",
            "config",
            "n_features",
            "selected_frozen_model",
            "mean_average_precision",
            "std_average_precision",
            "mean_roc_auc",
            "std_roc_auc",
            "mean_f1",
            "mean_log_loss",
            "mean_brier_score",
        ]
        st.dataframe(model_cmp[display_cols], hide_index=True, width="stretch")
        _render_figure("model_comparison")
        st.subheader("Calibration method comparison")
        cal = calibration_comparison()
        st.dataframe(
            cal[
                [
                    "method",
                    "selected_frozen_calibrator",
                    "cv_pooled_brier_score",
                    "cv_pooled_log_loss",
                    "cv_pooled_ece",
                    "locked_test_brier_score",
                    "locked_test_log_loss",
                    "locked_test_ece",
                    "locked_test_average_precision",
                    "locked_test_roc_auc",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Selection uses training grouped-CV metrics only. Locked-test columns are "
            "descriptive retrospective views and did not drive selection."
        )
        _render_figure("calibration_comparison")
        st.subheader("Frozen CRC thresholds in the Phase 4 comparison")
        crc_df = crc_comparison()
        show_cols = [
            col
            for col in [
                "policy_id",
                "alpha",
                "lambda_selected",
                "execution_coverage",
                "executed_failures",
                "empirical_joint_risk",
                "group_level_mean_bounded_loss",
            ]
            if col in crc_df.columns
        ]
        st.dataframe(crc_df[show_cols], hide_index=True, width="stretch")

    with tabs[2]:
        st.subheader("Category diagnostics (locked test, descriptive)")
        diag = category_diagnostics()
        diag_cols = [
            "category",
            "n",
            "y_loss_1",
            "failure_rate",
            "executed_calls",
            "abstained_calls",
            "execution_coverage",
            "executed_failures",
            "joint_risk",
            "conditional_failure_rate",
            "sparse_category_flag",
            "few_executed_observations_flag",
            "diagnostic_suppression_reason",
        ]
        st.dataframe(diag[diag_cols], hide_index=True, width="stretch")
        st.caption(
            "Small or sparse categories suppress unstable metrics instead of fabricating "
            "precision. `live_simple` was flagged for category composition shift in the "
            "split audit; no category-specific CRC guarantee is claimed."
        )
        fg1, fg2 = st.columns(2)
        with fg1:
            _render_figure("category_failure_rates")
        with fg2:
            _render_figure("category_execution_coverage")

    with tabs[3]:
        st.subheader("Existing frozen figures")
        st.caption(
            "Every figure below is an existing project output. Captions state its "
            "evidence scope to avoid mixing training CV, calibration, locked-test, "
            "and exploratory Phase 5 views."
        )
        keys = [
            "risk_coverage_curves",
            "calibrated_reliability",
            "raw_reliability",
            "precision_recall",
            "roc_curve",
            "probability_distributions",
        ]
        for index in range(0, len(keys), 2):
            pair = st.columns(2)
            for col, key in zip(pair, keys[index : index + 2]):
                with col:
                    _render_figure(key)


# ===========================================================================
# PAGE 4: DATASET EXPLORER
# ===========================================================================
def render_dataset_explorer() -> None:
    section_intro(
        "Dataset Explorer",
        "Explore the frozen official-AST cohort, group-disjoint split, category "
        "composition, missingness, and feature distributions. This page reads the "
        "frozen processed cohort only; it never modifies data or re-splits records.",
    )
    overview = dataset_overview()
    cols = st.columns(5)
    with cols[0]:
        metric_card("Cohort rows", f"{overview['rows']:,}", f"{overview['columns']} columns · 0 duplicate rows", "info")
    with cols[1]:
        metric_card("Failure rate", _pct(overview["failure_rate"]), f"{overview['failures']} failures / {overview['non_failures']} passes", "warn")
    with cols[2]:
        metric_card("Near-duplicate groups", f"{overview['groups']:,}", f"{overview['split_group_overlap']} groups cross splits", "execute")
    with cols[3]:
        metric_card("Categories", str(overview["categories"]), "10 BFCL-derived AST task categories", "neutral")
    with cols[4]:
        metric_card("Split rows", f"{overview['split_rows']:,}", "1,215 / 608 / 608 across partitions", "neutral")
    scope_callout(
        "Data provenance & licensing:",
        "Derived from Qwen2.5-3B-Instruct outputs on BFCL V5.2 tasks. Raw and processed "
        "benchmark-derived records are treated as potentially restricted third-party "
        "material; do not redistribute them publicly without confirming upstream terms.",
        "warn",
    )
    st.write("")
    tabs = st.tabs(["Cohort & split overview", "Category explorer", "Feature & missingness explorer", "EDA figures"])
    with tabs[0]:
        st.subheader("Frozen grouped split")
        st.dataframe(split_summary_table(), hide_index=True, width="stretch")
        meta = split_metadata()
        audit = split_distribution_audit()
        info_rows = []
        if meta:
            info_rows.extend(
                [
                    ("Split random state", meta.get("random_state", "—")),
                    ("Target split ratios", str(meta.get("target_ratios", "—"))),
                    ("Groups crossing splits", meta.get("groups_crossing_splits", "—")),
                    ("Pairwise group overlap", str(meta.get("pairwise_group_overlap", "—"))),
                ]
            )
        if audit:
            info_rows.extend(
                [
                    ("Category chi-square p", str(audit.get("chi_square_p_value", audit.get("category_chi_square_p_value", "—")))),
                    ("Cramer's V", str(audit.get("cramers_v", "—"))),
                ]
            )
        if info_rows:
            st.dataframe(pd.DataFrame(info_rows, columns=["Split audit field", "Value"]), hide_index=True, width="stretch")
        st.caption(
            "Frozen split hash: 787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1 · "
            "Frozen cohort hash: 8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
        )
        st.subheader("Cohort structure")
        st.markdown(
            """
            - **Primary target:** `y_loss = 1` means the recorded call failed official AST evaluation.
            - **Excluded from primary cohort:** 33 research-defined integrity-guard rows and the unresolved `simple_363` row.
            - **Grouping key:** `group_id_near_0.9` (near-duplicate normalized questions); every group lives wholly in one split.
            - **Known provenance gap:** upstream BFCL source JSON was not supplied; prepared source files and pinned revision metadata are present.
            """
        )

    with tabs[1]:
        st.subheader("Category composition and failure rate")
        cat = category_summary()
        st.dataframe(cat, hide_index=True, width="stretch")
        selected_categories = st.multiselect(
            "Filter categories",
            options=cat["category_short"].tolist(),
            default=cat["category_short"].tolist(),
            key="explorer_categories",
        )
        filtered_cat = cat.loc[cat["category_short"].isin(selected_categories)].copy()
        if filtered_cat.empty:
            st.info("Select at least one category to view the chart.")
        else:
            chart_df = filtered_cat.set_index("category_short")[["failure_rate"]].rename(
                columns={"failure_rate": "Failure rate"}
            )
            st.bar_chart(chart_df)
        st.caption(
            "`java` and `javascript` have the highest historical failure rates; `simple` "
            "is the largest low-failure category. Small categories have wide uncertainty."
        )
        fg1, fg2 = st.columns(2)
        with fg1:
            _render_figure("category_failure_rates")
        with fg2:
            _render_figure("category_execution_coverage")

    with tabs[2]:
        st.subheader("Approved structural missingness")
        missing = feature_missingness_table()
        st.dataframe(missing, hide_index=True, width="stretch")
        st.caption(
            "Only these three features may be missing. The 6 missing cohort rows had a "
            "wrong function name in the original AST evaluation and all failed. Any other "
            "missing feature is rejected by RiskGate."
        )
        st.subheader("Interactive feature summary")
        cohort = load_cohort()
        feature_options = [
            "prompt_token_len",
            "gen_token_len",
            "num_available_tools",
            "num_pred_calls",
            "mean_log_prob",
            "min_token_prob",
            "mean_entropy",
            "max_entropy",
            "mean_margin",
            "name_mean_log_prob",
            "args_mean_log_prob",
            "name_in_schema_frac",
            "required_coverage",
            "unknown_param_frac",
            "arg_grounding_frac",
            "schema_complexity",
            "argument_count_ratio",
            "query_tool_cosine",
        ]
        feature = st.selectbox("Feature", feature_options, key="explorer_feature")
        summary = (
            cohort.groupby("y_loss")[feature]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .reset_index()
            .rename(columns={"y_loss": "y_loss (0=pass, 1=fail)"})
        )
        st.dataframe(summary, hide_index=True, width="stretch")
        valid = cohort[["y_loss", feature]].dropna()
        if not valid.empty:
            bins = pd.qcut(valid[feature].rank(method="first"), q=min(10, len(valid)), duplicates="drop")
            binned = (
                valid.groupby(bins, observed=True)
                .agg(rows=("y_loss", "size"), failure_rate=("y_loss", "mean"))
                .reset_index(drop=True)
            )
            st.markdown("**Failure rate across approximate feature deciles**")
            st.bar_chart(binned.set_index("rows")["failure_rate"])
        fg1, fg2 = st.columns(2)
        with fg1:
            _render_figure("feature_correlation")
        with fg2:
            _render_figure("feature_missingness")

    with tabs[3]:
        for key in ["duplicate_group_sizes", "leakage_gate_rules", "feature_target_correlation", "feature_missingness"]:
            _render_figure(key)


# ===========================================================================
# PAGE 5: HOW THE SYSTEM WORKS
# ===========================================================================
def render_how_it_works() -> None:
    section_intro(
        "How the System Works",
        "A plain-language and technical tour of ToolGuard: what enters, what the "
        "frozen model and calibrator do, how CRC makes the final decision, and which "
        "claims the evidence does and does not support.",
    )
    st.subheader("1. Problem framing")
    st.markdown(
        """
        A small language model can emit a tool call that looks valid but fails when
        checked against the tool schema or user request. Executing every predicted
        call risks propagating those failures. Abstaining avoids some failures but
        reduces coverage. Selective execution uses a risk score to decide which calls
        are safe enough to execute and which should be escalated for review.
        """
    )
    st.subheader("2. End-to-end decision pipeline")
    pipeline_cols = st.columns(5)
    pipeline = [
        ("INPUT", "Recorded feature vector", "The 18 frozen Configuration C features extracted from one locked-test call."),
        ("MODEL", "LightGBM C", "Frozen Phase 2 classifier returns a raw failure probability."),
        ("CALIBRATE", "Platt scaling", "Frozen Phase 3 calibrator maps the raw score to calibrated p_fail."),
        ("POLICY", "Group CRC", "Frozen threshold λ=0.175017 at α=0.05; execute iff p_fail ≤ λ."),
        ("OUTPUT", "Decision", "EXECUTE or ABSTAIN/escalate, with reason, timing, and integrity check."),
    ]
    for col, (tag, title, body) in zip(pipeline_cols, pipeline):
        with col:
            st.markdown(
                f"""
                <div style="border:1px solid #cbd5e1;border-top:4px solid #0284c7;
                border-radius:10px;padding:0.8rem;background:#ffffff;min-height:145px;">
                  <div style="font-size:0.68rem;color:#0284c7;font-weight:800;letter-spacing:0.08em;">{tag}</div>
                  <div style="font-weight:750;color:#0f172a;margin:0.25rem 0;font-size:0.92rem;">{_esc(title)}</div>
                  <div style="font-size:0.76rem;color:#64748b;line-height:1.4;">{_esc(body)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption(
        "ToolGuard executes this pipeline in-process with the existing `src/gate/risk_gate.py` "
        "`RiskGate.evaluate()` implementation. It does not reimplement prediction logic."
    )

    st.subheader("3. Exact 18-feature input schema")
    features = load_features_config()["features"]
    feature_table = pd.DataFrame(features).rename(
        columns={"name": "Feature", "family": "Family", "description": "Description"}
    )
    feature_table["Approved missing"] = feature_table.get("approved_structural_missing", False).map(
        {True: "Yes — structural only", False: "No"}
    )
    st.dataframe(
        feature_table[["Feature", "Family", "Description", "Approved missing"]],
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        """
        **Validation contract enforced by RiskGate**

        - Input must contain **exactly** the 18 Configuration C names, with none missing and none extra.
        - Numeric values must be finite and within configured bounds; count fields must be integral.
        - Only `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine` may be missing/NaN.
        - Any other missing value, booleans, strings, infinities, or out-of-bounds values are rejected.
        - IDs, labels, group IDs, raw questions/responses, and benchmark metadata are prohibited predictors.
        """
    )

    st.subheader("4. Calibration and the frozen decision rule")
    info = model_information()
    params = info.get("platt_fitted_parameters", {})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            **Frozen model:** {info['model_name']}  
            **Artifact:** `{info['model_path']}`  
            **SHA-256:** `{info['model_sha256']}`  
            **Feature configuration:** {info['feature_configuration']} ({info['feature_count']} features)
            """
        )
    with c2:
        st.markdown(
            f"""
            **Frozen calibrator:** {info['calibrator_method']}  
            **Artifact:** `{info['calibrator_path']}`  
            **SHA-256:** `{info['calibrator_sha256']}`  
            **Fitted on:** training OOF predictions only  
            **Fitted coefficient:** {params.get('coefficient', '—')}  
            **Fitted intercept:** {params.get('intercept', '—')}
            """
        )
    st.markdown(
        """
        Let `p_raw` be the LightGBM failure probability and `p_cal` the Platt-calibrated
        failure probability. The frozen primary policy is:

        ```text
        EXECUTE  if p_cal <= lambda
        ABSTAIN  if p_cal >  lambda
        where lambda = 0.17501723653727247, alpha = 0.05, loss unit = near_duplicate_groups
        ```

        **What CRC controls:** expected bounded joint/group-level execution-failure loss
        under the stated exchangeability assumptions for the frozen model and calibrator.

        **What CRC does not control:** the conditional failure rate among executed calls,
        deployment safety when exchangeability fails, or correctness of arbitrary tool
        execution beyond the labeled AST loss.
        """
    )

    st.subheader("5. Evidence scopes")
    st.dataframe(
        pd.DataFrame(
            [
                ["Training grouped CV", "Model and calibrator selection", "Training partition only", "AP, ROC-AUC, Brier, ECE on out-of-fold predictions"],
                ["Calibration-partition CRC", "Threshold selection and corrected bound", "608 calibration rows / 573 groups", "λ = 0.175017 at α = 0.05; corrected bound ≈ 0.0497"],
                ["Locked-test evaluation", "Descriptive single-split evaluation", "608 test rows / 578 groups", "Coverage 0.5757; joint risk 0.0395; not a guarantee"],
                ["Weeks 7-8 replay", "Exact decision reproduction", "608 locked-test rows", "0 decision mismatches with Phase 4"],
                ["Phase 5 diagnostics", "Exploratory stress checks", "Synthetic drift and 1,000 windows", "No new distribution-free or conditional-rate guarantee"],
            ],
            columns=["Evidence scope", "Purpose", "Data used", "Interpretation"],
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("6. Explicit limitations")
    st.markdown(
        """
        - **Recorded vectors only:** ToolGuard does not run Qwen2.5, does not generate new
          responses for arbitrary prompts, and does not execute tools.
        - **Single test split:** Locked-test numbers are descriptive and do not prove a
          distribution-free deployment guarantee.
        - **No conditional-rate control:** CRC bounds joint/group loss, not the failure
          rate conditioned on execution; on the frozen test split that rate is 0.0686 > α.
        - **Synthetic Phase 5A drift:** The schema-drift diagnostic reuses frozen text and
          uncertainty features and changes only schema-matching features. It is not actual
          Qwen re-inference and does not fabricate token/log-probability features.
        - **No Llama result:** Phase 5C is blocked locally (no weights/runtime/GPU/Ollama);
          zero Llama predictions were generated.
        - **Deferred evidence gap:** The Phase 3 repeated-split realized-risk audit was not
          completed; Phase 5B window diagnostics are a separate experiment and do not replace it.
        - **Data governance:** Benchmark provenance and human label adjudication remain
          outstanding; see `DATA_CARD.md`.
        """
    )


# ===========================================================================
# PAGE 6: RESEARCH EXPERIMENTS
# ===========================================================================
def render_research_experiments() -> None:
    section_intro(
        "Research Experiments",
        "Frozen Phase 5 exploratory diagnostics and Weeks 7-8 replay verification. "
        "These experiments are read-only consumers of the frozen model, calibrator, "
        "split, and test probabilities; they do not retrain or refit anything.",
    )
    replay = offline_replay_summary()
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        metric_card("Replay records", str(replay["metrics"]["n_test_observations"]), "Locked-test rows", "info")
    with r2:
        metric_card("Replay decision mismatches", str(replay["decision_mismatch_count"]), "Exact reproduction of Phase 4", "execute")
    with r3:
        metric_card("Frozen files checked", str(replay["frozen_verification"]["frozen_files_snapshot_count"]), "Unchanged before/after", "execute")
    with r4:
        metric_card("Phase 5C cross-model", "BLOCKED", "No Llama predictions generated", "warn")
    st.caption(
        "Weeks 7-8 offline replay verified all 608 locked-test decisions and outcomes with "
        "zero mismatches. Phase 5 outputs are exploratory and do not alter the frozen policy."
    )
    tabs = st.tabs(
        [
            "Phase 5A · Schema drift",
            "Phase 5B · Window recalibration",
            "Phase 5C · Cross-model check",
            "Consolidated comparison",
        ]
    )
    with tabs[0]:
        st.subheader("Synthetic feature-level schema-drift stress test")
        scope_callout(
            "What this experiment is:",
            "A deterministic synthetic diagnostic on the 608 frozen locked-test rows. "
            "199/997 eligible parameter identifiers (target 20%) were renamed in the tool "
            "schema; schema-matching features were recomputed and mapped labels applied. "
            "Token/log-probability/uncertainty features were held unchanged and never fabricated. "
            "This is <strong>not actual Qwen re-inference</strong>.",
            "warn",
        )
        drift = schema_drift_metrics()
        show = drift[
            [
                "scenario",
                "feature_source",
                "label_source",
                "executed_calls",
                "execution_coverage",
                "executed_failures",
                "empirical_joint_risk",
                "conditional_failure_rate",
                "group_mean_bounded_loss",
                "average_precision",
                "roc_auc",
                "brier_score",
                "ece_10bin",
            ]
        ]
        st.dataframe(show, hide_index=True, width="stretch")
        baseline = drift.loc[drift["scenario"].eq("frozen_gate_baseline")].iloc[0]
        drifted = drift.loc[drift["scenario"].eq("frozen_gate_schema_drift")].iloc[0]
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card(
                "Coverage change",
                f"{_pct(baseline['execution_coverage'])} → {_pct(drifted['execution_coverage'])}",
                "Frozen gate under synthetic drift",
                "warn",
            )
        with c2:
            metric_card(
                "Joint risk change",
                f"{_num(baseline['empirical_joint_risk'])} → {_num(drifted['empirical_joint_risk'])}",
                "α = 0.05 reference",
                "warn",
            )
        with c3:
            metric_card(
                "Executed failures",
                f"{int(baseline['executed_failures'])} → {int(drifted['executed_failures'])}",
                "Shifted labels increase failures",
                "fail",
            )
        _render_figure("schema_drift")
        st.caption(
            "Details: `reports/phase5/SCHEMA_DRIFT_REPORT.md`. This diagnostic shows that "
            "schema drift can degrade frozen-policy risk; it does not establish deployment behavior."
        )

    with tabs[1]:
        st.subheader("Window recalibration diagnostic")
        st.markdown(
            """
            Deterministic group-disjoint windows at **k = 50, 100, 200, 400 groups**,
            **250 windows per k** (1,000 total). Each window selects a calibration sample
            and a disjoint evaluation sample, selects a fresh CRC threshold on calibration
            labels only, and applies both the frozen and window-recalibrated policy to the
            same evaluation rows. Evaluation labels are used only for paired scoring.
            """
        )
        summary = window_recalibration_summary()
        display_cols = [
            "k",
            "policy",
            "n_windows",
            "execution_coverage_mean",
            "execution_coverage_std",
            "empirical_joint_risk_mean",
            "empirical_joint_risk_std",
            "conditional_failure_rate_mean",
            "group_mean_bounded_loss_mean",
            "realized_group_risk_violation_rate",
            "evaluation_bound_violation_rate",
            "lambda_mean",
            "lambda_std",
            "zero_fallback_rate",
        ]
        st.dataframe(summary[display_cols], hide_index=True, width="stretch")
        st.subheader("Threshold stability")
        stability = window_threshold_stability()
        st.dataframe(
            stability[
                [
                    "k",
                    "n_windows",
                    "alpha",
                    "min_achievable_positive_coverage_bound_floor_1_over_k_plus_1",
                    "lambda_mean",
                    "lambda_std",
                    "lambda_min",
                    "lambda_median",
                    "lambda_max",
                    "zero_fallback_rate",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        scope_callout(
            "Finite-sample warning:",
            "Small windows are unstable and sacrifice coverage; at k=400 the window policy "
            "approaches the frozen policy. Conditional-rate exceedance remains high and is "
            "not controlled by CRC. No new distribution-free or deployment guarantee is claimed, "
            "and this is not the deferred Phase 3 repeated-split experiment.",
            "warn",
        )
        _render_figure("window_recalibration")
        _render_figure("coverage_risk_comparison")

    with tabs[2]:
        st.subheader("Optional Llama cross-model diagnostic")
        feasibility = cross_model_feasibility()
        st.markdown(
            badge("BLOCKED", "warn") + " " + badge("0 predictions generated", "neutral"),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(f"**Decision:** {feasibility.get('decision', 'blocked')}")
        st.markdown("**Recorded blockers**")
        for blocker in feasibility.get("blockers", []):
            st.markdown(f"- {blocker}")
        st.markdown(
            """
            **Why this is an honest blocker:** the local environment has CPU-only torch,
            no cached Llama weights, no optimized Llama runtime, and no reachable local
            Ollama service exposing Llama. No Llama features or predictions were generated
            or simulated. The experiment requires external compute/weights and is outside
            the local-only scope of this deliverable.
            """
        )
        _render_figure("coverage_risk_comparison")
        _render_figure("calibration_drift_comparison")
        st.caption("Detailed blocker log: `reports/phase5/CROSS_MODEL_REPORT.md`.")

    with tabs[3]:
        st.subheader("Consolidated Phase 5 comparison table")
        comparison = phase5_comparison()
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption(
            "13 rows: 4 Phase 5A schema-drift scenarios, 8 Phase 5B window-recalibration "
            "comparators, and 1 blocked Phase 5C cross-model row. See "
            "`reports/phase5/PHASE5_EXECUTION_SUMMARY.md` for the full audit."
        )


# ===========================================================================
# PAGE 7: SYSTEM INFORMATION
# ===========================================================================
def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def render_system_information() -> None:
    section_intro(
        "System Information",
        "Runtime environment, frozen policy constants, artifact integrity checks, "
        "artifact manifest verification, and documentation map. All checks are read-only.",
    )
    info = model_information()
    project = load_project_config()
    tabs = st.tabs(
        [
            "Integrity & artifacts",
            "Environment & policy",
            "Full 608-row verification",
            "Documentation map",
        ]
    )
    with tabs[0]:
        st.subheader("Frozen artifact integrity checks")
        with st.spinner("Checking frozen Phase 1-4 artifacts…"):
            checks = collect_integrity_checks()
        for check in checks:
            tone = "pass" if check.status == "passed" else "fail"
            st.markdown(
                f"{badge(check.status.upper(), tone)} &nbsp; **{_esc(check.label)}** "
                f"<span style='color:#64748b;font-size:0.82rem;'>({check.duration_ms:.1f} ms)</span>",
                unsafe_allow_html=True,
            )
            with st.expander(f"Details · {check.name}"):
                st.json(json.loads(check.detail)) if check.detail.startswith("{") else st.code(check.detail)
        st.subheader("Artifact manifest verification")
        manifest_report = verify_artifact_manifest()
        if manifest_report["ok"]:
            st.success(
                f"Manifest verified: {manifest_report['entries_verified']} / "
                f"{manifest_report['entries_total']} tracked artifacts match SHA-256 and size."
            )
        else:
            st.error(
                f"Manifest verification failed: {manifest_report['entries_verified']} / "
                f"{manifest_report['entries_total']} entries verified. Missing: "
                f"{len(manifest_report.get('missing', []))}; mismatched: "
                f"{len(manifest_report.get('mismatched', []))}."
            )
        with st.expander("Manifest details"):
            st.json(manifest_report)
        st.subheader("Key frozen artifact hashes")
        st.dataframe(
            pd.DataFrame(
                [
                    ["Official AST cohort", "data/processed/phase2_official_ast_v1.csv", "8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"],
                    ["Frozen split", "data/processed/phase2_official_ast_split_v1.csv", "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"],
                    ["LightGBM C model", info["model_path"], info["model_sha256"]],
                    ["Platt calibrator", info["calibrator_path"], info["calibrator_sha256"]],
                    ["Phase 3 CRC results", "results/phase3/crc_threshold_results.csv", "5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426"],
                    ["Phase 3 manifest", "results/phase3/manifest.json", "22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb"],
                    ["Phase 4 manifest", "results/phase4/test_manifest.json", "bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876"],
                ],
                columns=["Artifact", "Path", "SHA-256"],
            ),
            hide_index=True,
            width="stretch",
        )

    with tabs[1]:
        st.subheader("Runtime environment")
        env_rows = [
            ["Python", sys.version.split()[0]],
            ["Platform", platform.platform()],
            ["Streamlit", _package_version("streamlit")],
            ["NumPy", _package_version("numpy")],
            ["pandas", _package_version("pandas")],
            ["scikit-learn", _package_version("scikit-learn")],
            ["LightGBM", _package_version("lightgbm")],
            ["joblib", _package_version("joblib")],
            ["Matplotlib", _package_version("matplotlib")],
            ["PyYAML", _package_version("pyyaml")],
            ["pytest", _package_version("pytest")],
        ]
        st.dataframe(pd.DataFrame(env_rows, columns=["Component", "Version"]), hide_index=True, width="stretch")
        st.subheader("Frozen policy constants")
        crc = load_crc_config()["policy"]
        policy_rows = [
            ["Policy ID", str(crc["id"])],
            ["Policy type", str(crc["policy_type"])],
            ["Alpha", str(crc["alpha"])],
            ["Lambda", str(crc["lambda"])],
            ["Loss unit", str(crc["loss_unit"])],
            ["Rule", str(crc["rule"])],
            ["Calibration corrected bound", str(crc["calibration_corrected_bound"])],
            ["Feature configuration", str(info["feature_configuration"])],
            ["Feature count", str(info["feature_count"])],
            ["Model", str(info["model_name"])],
            ["Calibrator", str(info["calibrator_method"])],
        ]
        st.dataframe(pd.DataFrame(policy_rows, columns=["Field", "Value"]), hide_index=True, width="stretch")
        st.subheader("Artifact paths")
        st.dataframe(
            pd.DataFrame(
                [[key, value] for key, value in project["paths"].items()],
                columns=["Config key", "Repository path"],
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Project version {project['project']['version']} · status: "
            f"{project['project']['status']} · documentation updated "
            f"{project['project']['documentation_updated']}."
        )

    with tabs[2]:
        st.subheader("Verify all 608 locked-test fresh predictions")
        st.markdown(
            "Run fresh inference through RiskGate for every locked-test record and "
            "compare raw probability, calibrated probability, and decision with the "
            "frozen Phase 4 outputs. This is a real verification, not a precomputed claim."
        )
        if st.button("Run 608-row fresh inference verification", key="verify_all_button"):
            with st.spinner("Running fresh inference on all 608 locked-test records…"):
                try:
                    verification = verify_all_locked_test_predictions()
                    st.session_state["all_608_verification"] = verification
                except Exception as exc:
                    st.session_state.pop("all_608_verification", None)
                    st.error(f"Verification failed: {type(exc).__name__}: {exc}")
        verification = st.session_state.get("all_608_verification")
        if verification:
            if verification["ok"]:
                st.success(
                    f"Verified {verification['n_records']} records: "
                    f"{verification['n_decision_mismatches']} decision mismatches, "
                    f"{verification['n_probability_mismatches']} probability mismatches."
                )
            else:
                st.error("Full verification detected mismatches. See details below.")
            st.json(verification)
        else:
            st.info("Click the button to run the full 608-record verification now.")

    with tabs[3]:
        st.subheader("Documentation map")
        docs = [
            ["`README.md`", "Project home, quick start, architecture, results, and limitations"],
            ["`docs/01_INSTALLATION_GUIDE.md`", "Beginner-friendly installation and environment setup"],
            ["`docs/02_TOOLGUARD_USER_GUIDE.md`", "How to use every ToolGuard page"],
            ["`docs/03_SYSTEM_GUIDE.md`", "System architecture, inference flow, and policy details"],
            ["`docs/04_DATA_AND_FEATURES.md`", "Dataset, split, feature schema, missingness, and governance"],
            ["`docs/05_REPRODUCIBILITY_AND_TESTING.md`", "Reproduction commands, verification scripts, and test coverage"],
            ["`docs/06_PRESENTATION_GUIDE.md`", "12-section presentation and demo script"],
            ["`docs/07_TROUBLESHOOTING_AND_FAQ.md`", "Common issues and honest answers about scope"],
            ["`reports/00_REPOSITORY_AUDIT.md`", "Pre-restructuring repository audit"],
            ["`reports/05_EDA_REPORT.md`", "EDA report based on the supplied EDA PDF and frozen cohort"],
            ["`reports/FINAL_PROJECT_REPORT.md`", "Frozen 18-section research report (Phase 1-5)"],
            ["`reports/FINAL_EXECUTION_REPORT.md`", "Final validation and execution report"],
            ["`reports/RESTRUCTURING_CHANGELOG.md`", "What changed and what stayed frozen"],
        ]
        st.dataframe(pd.DataFrame(docs, columns=["Document", "Purpose"]), hide_index=True, width="stretch")
        st.subheader("Honest limitations")
        st.markdown(
            """
            - The app performs fresh inference only on recorded benchmark feature vectors.
            - It does not generate new Qwen responses for arbitrary prompts or execute external tools.
            - Actual Qwen schema-drift re-inference and Llama cross-model inference were not performed.
            - Synthetic schema perturbation is feature-level only; no token/log-probability features were fabricated.
            - Phase 3 repeated-split analysis remains deferred, and benchmark licensing/provenance and human label adjudication remain unresolved.
            """
        )
        st.caption(
            "No credentials, API keys, or external network calls are required by ToolGuard. "
            "All model and data artifacts are local."
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == PAGE_SYSTEM_OVERVIEW:
    render_system_overview()
elif page == PAGE_LIVE_RISK:
    render_live_risk_assessment()
elif page == PAGE_MODEL_PERFORMANCE:
    render_model_performance()
elif page == PAGE_DATASET_EXPLORER:
    render_dataset_explorer()
elif page == PAGE_HOW_IT_WORKS:
    render_how_it_works()
elif page == PAGE_RESEARCH_EXPERIMENTS:
    render_research_experiments()
elif page == PAGE_SYSTEM_INFO:
    render_system_information()
