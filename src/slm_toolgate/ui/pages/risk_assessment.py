"""Risk Assessment destination: label-safe real fresh RiskGate inference."""
from __future__ import annotations

from typing import Any

import json

import pandas as pd
import streamlit as st

from ...data.data_repository import get_public_record
from ...services.inference_service import run_fresh_inference
from ..cache import (
    cached_features_config,
    cached_locked_test_categories,
    cached_locked_test_ids,
    cached_presets,
)
from ..components.features import render_feature_inspector
from ..components.layout import (
    badge,
    html_table,
    render_callout,
    render_metric_grid,
    section_header,
    page_header,
)
from ..components.result import decision_tone, render_decision_panel
from ..state import (
    clear_inference_state,
    current_inference_bundle,
    current_revealed_outcome,
    ensure_session_state,
    record_inference,
    reveal_current_outcome,
    select_preset,
)

KEY_SELECTED_RECORD = "selected_record_id"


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


def _render_record_inspection(record: dict[str, Any]) -> None:
    section_header("Record inspection · label hidden")
    st.markdown(
        badge("Ground truth hidden until inference", "warn")
        + " "
        + badge(f"Category: {record['category_short']}", "info"),
        unsafe_allow_html=True,
    )
    if record.get("question") is not None:
        _render_question(record["question"])
    if record.get("tools"):
        tools = record["tools"] if isinstance(record["tools"], list) else [record["tools"]]
        tool_names = [
            str(tool.get("name", "unnamed tool"))
            for tool in tools
            if isinstance(tool, dict)
        ]
        st.markdown(f"**Offered tools ({len(tools)})**")
        if tool_names:
            st.markdown(", ".join(f"`{name}`" for name in tool_names[:12]))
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
                            "arguments": json.dumps(
                                call.get("arguments", {}), ensure_ascii=False
                            ),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("Inspect candidate calls JSON and recorded raw response"):
            st.json(record["parsed_calls"])
            if record.get("raw_response"):
                st.code(str(record["raw_response"]), language="text")


def _render_outcome_reveal(selected_id: str, record: dict[str, Any]) -> None:
    revealed = current_revealed_outcome(selected_id)
    if revealed is None:
        render_callout(
            "Recorded outcome remains hidden:",
            "The ground-truth label and raw evaluation fields were not fetched during inference. "
            "Use the explicit reveal action below when you want to inspect the recorded outcome.",
            "warn",
        )
        clicked = st.button(
            "REVEAL RECORDED OUTCOME",
            key="reveal_recorded_outcome_button",
            width="stretch",
            help="Fetches the recorded locked-test label after inference and displays it.",
        )
        if clicked:
            reveal_current_outcome(selected_id)
            st.rerun()
        return
    section_header("Recorded outcome — revealed after inference")
    render_callout(
        "Descriptive evaluation only:",
        "Ground truth is shown only after fresh inference and an explicit reveal. "
        "This is a recorded benchmark outcome, not a live tool execution.",
        "warn",
    )
    truth = revealed
    outcome_bundle = current_inference_bundle(selected_id)
    outcome = outcome_bundle["outcome"] if outcome_bundle else None
    if outcome is not None:
        if outcome.decision == "EXECUTE":
            result_text = (
                "Executed failure"
                if truth["y_loss"] == 1
                else "Correctly executed success"
            )
            helper = (
                "Abstention would have avoided this failure"
                if truth["y_loss"] == 1
                else "Execution was appropriate on this record"
            )
            outcome_tone = "fail" if truth["y_loss"] == 1 else "execute"
        else:
            result_text = (
                "Failure avoided by abstention"
                if truth["y_loss"] == 1
                else "Over-abstention on a successful call"
            )
            helper = (
                "Escalation prevented a likely failure"
                if truth["y_loss"] == 1
                else "Coverage cost of abstaining"
            )
            outcome_tone = "execute" if truth["y_loss"] == 1 else "abstain"
        render_metric_grid(
            [
                (
                    "Recorded label",
                    truth["ground_truth_label"],
                    "y_loss = 1 means the original call failed official AST evaluation",
                    "fail" if truth["y_loss"] == 1 else "execute",
                ),
                ("Policy outcome", result_text, helper, outcome_tone),
                (
                    "AST error type",
                    truth.get("ast_error_type") or "—",
                    "Null/— when no AST error category is recorded",
                    "neutral",
                ),
            ]
        )
    with st.expander("Inspect revealed ground truth JSON and original raw response"):
        st.markdown("**Ground truth JSON**")
        st.json(truth.get("ground_truth"))
        if truth.get("raw_response"):
            st.markdown("**Original raw response**")
            st.code(str(truth["raw_response"]), language="text")
    st.caption(
        "Decision boundary note: category-specific results are descriptive only; CRC controls "
        "expected bounded joint/group loss under exchangeability, not the conditional failure "
        "rate among executed calls."
    )


def render() -> None:
    ensure_session_state()
    page_header(
        "WORKSPACE / LIVE INFERENCE",
        "Risk Assessment",
        (
            "Select one real locked-test record, inspect its label-safe context and exact "
            "18-feature Configuration C vector, run fresh inference through the frozen "
            "LightGBM → Platt → group-CRC path, then reveal the recorded outcome explicitly."
        ),
        chips=[
            ("608 locked-test records", "info"),
            ("18-feature schema", "neutral"),
            ("Labels hidden until explicit reveal", "warn"),
        ],
    )

    presets = cached_presets()
    section_header(
        "Verified demonstration presets",
        "Each preset decision is checked against frozen Phase 4 predictions before it can be used.",
    )
    preset_cols = st.columns(3, gap="small")
    for column, preset in zip(preset_cols, presets):
        with column:
            st.button(
                f"Load {preset['expected_decision']} · {preset['id']}",
                key=f"preset_{preset['id']}",
                width="stretch",
                on_click=select_preset,
                args=(preset["id"],),
            )
            st.caption(
                f"{preset['category_short']} · frozen policy **{preset['expected_decision']}** · "
                f"p_fail ≈ {preset['frozen_calibrated_probability']:.6f}"
            )

    ids = cached_locked_test_ids()
    categories = cached_locked_test_categories()
    if (
        KEY_SELECTED_RECORD not in st.session_state
        or st.session_state[KEY_SELECTED_RECORD] not in ids
    ):
        st.session_state[KEY_SELECTED_RECORD] = ids[0]

    def _format_choice(record_id: str) -> str:
        return f"{record_id}  ·  {categories.get(record_id, 'unknown category')}"

    selected_id = st.selectbox(
        "Select a locked-test record (608 available)",
        options=ids,
        format_func=_format_choice,
        key=KEY_SELECTED_RECORD,
        on_change=clear_inference_state,
    )
    record = get_public_record(selected_id)

    public_field_count = len(record.get("available_raw_fields", []))
    render_metric_grid(
        [
            ("Record ID", record["id"], "Locked test split", "info"),
            ("Category", record["category_short"], "Benchmark category", "neutral"),
            (
                "Near-duplicate group",
                record["group_id"],
                "Groups are never split across partitions",
                "neutral",
            ),
            (
                "Public fields available",
                str(public_field_count),
                "Ground-truth and label fields redacted pre-inference",
                "warn",
            ),
        ]
    )
    if record.get("model_id"):
        st.caption(
            f"Recorded source: {record.get('model_id')} · evaluation {record.get('evaluation_type')} · "
            f"task {record.get('task_type')} · benchmark {record.get('benchmark_category')}"
        )

    left, right = st.columns([1.05, 1.0], gap="medium")
    with left:
        _render_record_inspection(record)
    with right:
        section_header(
            "Exact 18-feature input vector",
            "Grouped for inspection; Configuration C order and bounds remain fixed by the frozen gate.",
        )
        st.markdown(
            badge("Configuration C · 18 features", "info")
            + " "
            + badge("Only 3 approved structural-missing fields", "warn"),
            unsafe_allow_html=True,
        )
        render_feature_inspector(record["feature_vector"], cached_features_config())
        st.caption(
            "Approved structural missingness is limited to schema_complexity, "
            "argument_count_ratio, and query_tool_cosine; any other missing or invalid value "
            "is rejected by RiskGate."
        )
        public_inventory = pd.DataFrame(
            [
                item
                for item in record.get("field_inventory", [])
                if item.get("type") != "protected_label"
            ]
        )
        with st.expander("Public raw field inventory (label fields excluded)"):
            if public_inventory.empty:
                st.caption("No public raw field inventory is available for this record.")
            else:
                public_inventory["non_null"] = public_inventory["non_null"].map(
                    {True: "present", False: "missing"}
                )
                st.dataframe(public_inventory, hide_index=True, width="stretch")
            st.caption(
                "Protected ground-truth and label fields are excluded from the public pre-inference record."
            )

    st.divider()
    run_left, run_right = st.columns([1.0, 2.1], gap="medium")
    with run_left:
        run_clicked = st.button(
            "RUN RISK ASSESSMENT",
            key="run_risk_assessment_button",
            type="primary",
            width="stretch",
            help=(
                "Re-verifies frozen inputs and runs the actual LightGBM C model, "
                "Platt calibrator, and frozen group-CRC decision through RiskGate.evaluate()."
            ),
        )
    with run_right:
        st.caption(
            "On click, ToolGuard re-verifies frozen inputs, validates all 18 features through the "
            "existing RiskGate, runs a fresh prediction, applies Platt calibration and CRC, measures "
            "latency, and compares the result with the frozen Phase 4 row. Ground truth is not fetched."
        )

    if run_clicked:
        with st.spinner("Verifying frozen artifacts and running fresh inference…"):
            try:
                outcome = run_fresh_inference(selected_id)
                record_inference(outcome)
            except Exception as exc:
                clear_inference_state()
                st.error(f"Risk assessment failed: {type(exc).__name__}: {exc}")

    bundle = current_inference_bundle(selected_id)
    if bundle is not None:
        outcome = bundle["outcome"]
        tone = decision_tone(outcome.decision)
        section_header(
            "Fresh inference result",
            "Decision-focused output from the frozen RiskGate with raw/calibrated probabilities, threshold, timing, and integrity status.",
        )
        render_decision_panel(outcome)
        render_metric_grid(
            [
                (
                    "Raw LightGBM probability",
                    f"{outcome.raw_probability:.6f}",
                    "Frozen Phase 2 model output",
                    "neutral",
                ),
                (
                    "Calibrated p_fail",
                    f"{outcome.calibrated_probability:.6f}",
                    "Frozen Platt output used by CRC",
                    tone,
                ),
                (
                    "Frozen threshold λ",
                    f"{outcome.lambda_value:.6f}",
                    f"α = {outcome.alpha:g} · {outcome.policy}",
                    "info",
                ),
                (
                    "Decision",
                    outcome.decision,
                    "Execute iff calibrated p_fail ≤ λ",
                    tone,
                ),
                (
                    "Inference duration",
                    f"{outcome.inference_duration_ms:.2f} ms",
                    "Validation + prediction + calibration + decision",
                    "neutral",
                ),
                (
                    "Integrity status",
                    "Verified" if outcome.integrity_ok else "FAILED",
                    "Frozen inputs re-checked at click time",
                    "pass" if outcome.integrity_ok else "fail",
                ),
            ]
        )
        render_callout(
            "Policy reason:",
            f"<code>{outcome.reason}</code>",
            "info",
        )
        if outcome.missing_imputed_features:
            render_callout(
                "Approved structural missingness handled:",
                "Frozen fitted median imputer applied to: "
                + ", ".join(f"<code>{name}</code>" for name in outcome.missing_imputed_features),
                "warn",
            )
        else:
            st.caption("All 18 feature values were supplied; no imputation was needed.")

        section_header("Fresh inference vs frozen Phase 4 prediction")
        comparison_rows = [
            [
                "Raw probability",
                f"{outcome.raw_probability:.9f}",
                f"{outcome.frozen_raw_probability:.9f}",
                f"{outcome.raw_abs_diff:.3e}",
            ],
            [
                "Calibrated probability",
                f"{outcome.calibrated_probability:.9f}",
                f"{outcome.frozen_calibrated_probability:.9f}",
                f"{outcome.calibrated_abs_diff:.3e}",
            ],
            [
                "Decision",
                outcome.decision,
                outcome.frozen_decision,
                "match" if outcome.decision_matches else "MISMATCH",
            ],
        ]
        st.markdown(
            html_table(
                ["Quantity", "Fresh inference", "Frozen Phase 4", "Absolute diff / status"],
                comparison_rows,
                numeric_columns=[1, 2, 3],
                monospace_columns=[1, 2, 3],
            ),
            unsafe_allow_html=True,
        )
        if outcome.probabilities_match and outcome.decision_matches:
            render_callout(
                "Verified:",
                "Fresh inference reproduces the frozen Phase 4 prediction for this record within 1e-6 probability tolerance.",
                "execute",
            )
        else:
            render_callout(
                "Mismatch detected:",
                "Fresh inference does not match the frozen Phase 4 prediction. Investigate immediately.",
                "fail",
            )
        with st.expander("Inference integrity detail summary"):
            st.write(
                {
                    "integrity_checked": outcome.integrity_checked,
                    "integrity_ok": outcome.integrity_ok,
                    "probability_tolerance": outcome.probability_tolerance,
                    "all_18_features_supplied_or_approved_missing": True,
                }
            )
        st.divider()
        _render_outcome_reveal(selected_id, record)
    else:
        render_callout(
            "Ground truth is hidden.",
            "Click <strong>RUN RISK ASSESSMENT</strong> to run the real frozen RiskGate on the "
            "selected record. Ground truth remains hidden until you explicitly reveal the recorded outcome.",
            "warn",
        )
