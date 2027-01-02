"""Live Playground destination: real pinned Qwen -> frozen RiskGate -> ToolGuard.

The page is a presentation shell only. It never imports the frozen gate or
artifact loaders directly and performs no policy/ML logic: every prediction,
calibration, CRC decision, ToolGuard policy check, worker subprocess, audit
event, and monitoring event comes from the existing production services. The
single Playground runtime is cached once per Streamlit server process.
"""
from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

import streamlit as st

from ...utils.formatting import esc
from ..cache import (
    cached_live_playground_metadata,
    cached_live_playground_probe,
    cached_live_playground_runtime,
)
from ..components.layout import (
    badge,
    html_table,
    page_header,
    render_callout,
    render_metric_grid,
    section_header,
)
from ..components.result import probability_gauge_html
from ...services.live_playground import (
    CUDA_BLOCKED_HEADLINE,
    STATUS_EXECUTION_DISABLED,
    STATUS_GPU_UNAVAILABLE,
    STATUS_MODEL_LOADING,
    STATUS_MODEL_NOT_LOADED,
    STATUS_SYSTEM_ERROR,
    STATUS_SYSTEM_READY,
    TEST_ADAPTER_NOTE,
    build_final_report,
    history_statistics,
    load_playground_runtime,
    playground_policy_summary,
    run_live_query,
    run_playground_scenario_b,
    run_playground_scenario_c,
    runtime_banner,
)

KEY_LAST_RUN = "live_playground_last_run"
KEY_HISTORY = "live_playground_history"
KEY_EXECUTION_ENABLED = "live_playground_execution_enabled"
KEY_QUERY = "live_playground_query"
KEY_SCENARIO_B = "live_playground_scenario_b_result"
KEY_SCENARIO_C = "live_playground_scenario_c_result"
KEY_LOAD_ERROR = "live_playground_load_error"

TAB_NAMES = [
    "Live Inference",
    "Pipeline Inspector",
    "Risk Analysis",
    "Execution & Security",
    "Audit & Monitoring",
    "Recorded Scenarios",
]

PLAYGROUND_CSS = """
<style>
.tg-lp-banner {
  border: 1px solid rgba(160,190,205,0.18);
  border-left: 4px solid #80A7FF;
  border-radius: 14px;
  background: linear-gradient(135deg, rgba(18,28,38,0.98), rgba(14,21,29,0.98));
  padding: 0.95rem 1.1rem;
  margin: 0.35rem 0 0.9rem 0;
}
.tg-lp-banner-ready { border-left-color: #65D6A5; }
.tg-lp-banner-warn { border-left-color: #F0BC72; }
.tg-lp-banner-fail { border-left-color: #F07D85; }
.tg-lp-banner-info { border-left-color: #80A7FF; }
.tg-lp-banner-top {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.65rem;
  justify-content: space-between;
}
.tg-lp-status {
  font-size: 0.78rem; font-weight: 760; letter-spacing: 0.12em;
  text-transform: uppercase; color: #EAF2F5;
}
.tg-lp-headline {
  font-size: 1.12rem; font-weight: 700; letter-spacing: -0.015em;
  color: #EAF2F5; margin-top: 0.2rem;
}
.tg-lp-detail {
  color: #99ABB6; font-size: 0.83rem; line-height: 1.55; margin-top: 0.35rem;
}
.tg-lp-checks {
  margin-top: 0.55rem; padding-top: 0.5rem;
  border-top: 1px solid rgba(160,190,205,0.12);
  color: #99ABB6; font-size: 0.76rem; line-height: 1.6;
  word-break: break-word;
}
.tg-lp-mono { font-family: "Cascadia Code", Consolas, ui-monospace, monospace; }
.tg-lp-panel {
  background: #121C26; border: 1px solid rgba(160,190,205,0.14);
  border-radius: 14px; padding: 0.85rem 1rem; margin: 0.45rem 0 0.8rem 0;
}
.tg-lp-panel-title {
  color: #EAF2F5; font-size: 0.86rem; font-weight: 650; margin-bottom: 0.3rem;
}
.tg-lp-panel-body { color: #99ABB6; font-size: 0.8rem; line-height: 1.55; }
.tg-lp-scenario-b {
  border-left: 4px solid #F0BC72; background: rgba(240,188,114,0.06);
  border-radius: 12px; padding: 0.8rem 0.95rem; margin: 0.5rem 0 0.9rem 0;
}
.tg-lp-scenario-c {
  border-left: 4px solid #80A7FF; background: rgba(128,167,255,0.06);
  border-radius: 12px; padding: 0.8rem 0.95rem; margin: 0.5rem 0 0.9rem 0;
}
.tg-lp-scenario-label {
  color: #EAF2F5; font-size: 0.82rem; font-weight: 720;
  letter-spacing: 0.045em; margin-bottom: 0.28rem;
}
</style>
"""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_number(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return "NaN/Inf"
        if value.is_integer() and abs(value) < 1e12:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.4f} ms"
    except (TypeError, ValueError):
        return str(value)


def _json_text(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _jsonl_text(events: List[Mapping[str, Any]]) -> str:
    return "\n".join(
        json.dumps(event, ensure_ascii=False, default=str) for event in events
    )


def _utc_from_unix(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return dt.datetime.fromtimestamp(float(value), tz=dt.timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return str(value)


_STATUS_TONES = {
    "PENDING": "neutral",
    "RUNNING": "info",
    "COMPLETED": "pass",
    "PASSED": "pass",
    "REJECTED": "fail",
    "ABSTAINED": "abstain",
    "SKIPPED": "neutral",
    "FAILED": "fail",
    "BLOCKED": "fail",
    "EXECUTE": "execute",
    "EXECUTED": "execute",
    "TIMEOUT": "fail",
    "ERROR": "fail",
    "NOT_RUN": "neutral",
    "NOT_ATTEMPTED": "neutral",
    "BLOCKED_BY_UPSTREAM": "fail",
    "PARTIAL": "warn",
    "COMPLETE": "pass",
}


def _tone_for(status: Any) -> str:
    return _STATUS_TONES.get(str(status or "").upper(), "neutral")


def _status_badge(status: Any, tone: Optional[str] = None) -> str:
    text = str(status) if status not in (None, "") else "UNKNOWN"
    return badge(text, tone or _tone_for(text))


def _bool_badge(value: Any, yes: str = "YES", no: str = "NO") -> str:
    return badge(yes if value else no, "pass" if value else "fail")


# ---------------------------------------------------------------------------
# Runtime / banner / controls
# ---------------------------------------------------------------------------
def _check_lines(checks: Mapping[str, Any]) -> List[str]:
    lines: List[str] = []
    torch_check = checks.get("torch") or {}
    if torch_check:
        if torch_check.get("ok"):
            lines.append(
                "PyTorch: "
                f"{torch_check.get('version', 'unknown')} · "
                f"CUDA build={torch_check.get('cuda_version')} · "
                f"CUDA available={torch_check.get('cuda_available')}"
            )
        else:
            lines.append(f"PyTorch check failed: {torch_check.get('detail')}")
    gpu_check = checks.get("gpu") or {}
    if gpu_check:
        if gpu_check.get("name"):
            lines.append(
                f"GPU: {gpu_check.get('name')} · "
                f"VRAM={gpu_check.get('total_vram_gb')} GB · "
                f"compute={gpu_check.get('compute_capability')} · "
                f"compatible={gpu_check.get('compatible')}"
            )
        elif gpu_check.get("detail"):
            lines.append(f"GPU: {gpu_check.get('detail')}")
    transformers_check = checks.get("transformers") or {}
    if transformers_check:
        if transformers_check.get("ok"):
            lines.append(
                f"transformers: {transformers_check.get('version', 'unknown')}"
            )
        else:
            lines.append(
                f"transformers check failed: {transformers_check.get('detail')}"
            )
    qwen_check = checks.get("qwen") or {}
    if qwen_check:
        availability = qwen_check.get("availability") or {}
        lines.append(
            "Pinned Qwen weights: "
            f"{qwen_check.get('model_id')}@{qwen_check.get('model_revision')} · "
            f"device={qwen_check.get('device')} · dtype={qwen_check.get('dtype')} · "
            f"available={bool(availability.get('available'))}"
            + (
                f" · source={availability.get('source')}"
                if availability.get("source")
                else ""
            )
            + (
                f" · detail={availability.get('reason')}"
                if availability.get("reason")
                else ""
            )
        )
    minilm_check = checks.get("minilm") or {}
    if minilm_check:
        lines.append(
            "Pinned MiniLM: "
            f"{minilm_check.get('model_id')}@{minilm_check.get('model_revision')} · "
            f"available={bool(minilm_check.get('ok'))}"
            + (
                f" · detail={minilm_check.get('detail')}"
                if minilm_check.get("detail")
                else ""
            )
        )
    gate_check = checks.get("frozen_gate") or {}
    if gate_check:
        lines.append(
            "Frozen gate: "
            f"ok={bool(gate_check.get('ok'))} · policy={gate_check.get('policy')} · "
            f"alpha={gate_check.get('alpha')} · lambda={gate_check.get('lambda_value')}"
            + (
                f" · detail={gate_check.get('error')}"
                if gate_check.get("error")
                else ""
            )
        )
    return lines


def _render_runtime_banner(banner: Mapping[str, Any]) -> None:
    status = str(banner.get("status") or STATUS_SYSTEM_ERROR)
    tone = str(banner.get("tone") or "info")
    class_tone = {
        "execute": "ready",
        "pass": "ready",
        "warn": "warn",
        "fail": "fail",
        "info": "info",
        "neutral": "info",
    }.get(tone, "info")
    headline = str(banner.get("headline") or status)
    detail = str(banner.get("detail") or "")
    lines = _check_lines(banner.get("checks") or {})
    blockers = [str(item) for item in (banner.get("blockers") or [])]
    meta_parts = [
        f"checked_at_utc={banner.get('checked_at_utc') or '—'}",
        f"execution_enabled={bool(banner.get('execution_enabled'))}",
        f"model_loaded={bool(banner.get('model_loaded'))}",
        f"test_adapter={bool(banner.get('test_adapter'))}",
    ]
    if banner.get("test_adapter"):
        meta_parts.append(TEST_ADAPTER_NOTE)
    checks_html = "<br/>".join(esc(line) for line in lines)
    blockers_html = (
        "<br/>".join(f"• {esc(item)}" for item in blockers) if blockers else ""
    )
    check_block = ""
    if checks_html or blockers_html:
        check_block = (
            '<div class="tg-lp-checks">'
            + (f"{checks_html}<br/>" if checks_html else "")
            + (f"<strong>Blockers:</strong><br/>{blockers_html}" if blockers_html else "")
            + "</div>"
        )
    st.markdown(
        f"""
        <div class="tg-lp-banner tg-lp-banner-{class_tone}">
          <div class="tg-lp-banner-top">
            <div>
              <div class="tg-lp-status">{esc(status)}</div>
              <div class="tg-lp-headline">{esc(headline)}</div>
            </div>
            <div class="tg-lp-panel-body">{esc(" · ".join(meta_parts))}</div>
          </div>
          <div class="tg-lp-detail">{esc(detail)}</div>
          {check_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_blocked_callout(banner: Mapping[str, Any]) -> None:
    status = str(banner.get("status") or "")
    headline = str(banner.get("headline") or status)
    detail = str(banner.get("detail") or "")
    if status == STATUS_GPU_UNAVAILABLE:
        title = CUDA_BLOCKED_HEADLINE
        tone = "fail"
    elif status == STATUS_SYSTEM_ERROR:
        title = "SYSTEM ERROR — live inference unavailable"
        tone = "fail"
    elif status == STATUS_MODEL_NOT_LOADED:
        title = headline
        tone = "warn"
    elif status == STATUS_MODEL_LOADING:
        title = "MODEL LOADING"
        tone = "info"
    else:
        title = headline
        tone = "warn"
    render_callout(
        f"{title}:",
        esc(detail or "Live inference is blocked in the current runtime state."),
        tone,
    )


def _load_runtime_safely(injected: Any) -> tuple[Any, Optional[str]]:
    if injected is not None:
        return injected, None
    try:
        return cached_live_playground_runtime(), None
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, f"{type(exc).__name__}: {exc}"


def _load_model_with_visible_status(loaded_runtime: Any) -> None:
    """Explicit load action with visible status and fail-closed error handling."""
    with st.status(
        "MODEL LOADING — pinned Qwen/Qwen2.5-3B-Instruct FP16 on CUDA",
        expanded=True,
    ) as status_box:
        st.write(
            "Loading the single server-cached pinned runtime. First load can "
            "take ~30-90 seconds while CUDA weights load. No CPU fallback is "
            "attempted; any initialization error is shown on this page."
        )
        try:
            load_playground_runtime(loaded_runtime)
        except Exception as exc:
            st.session_state[KEY_LOAD_ERROR] = f"{type(exc).__name__}: {exc}"
            status_box.update(
                label=(
                    "MODEL LOAD FAILED — see visible error below "
                    "(no CPU fallback attempted)"
                ),
                state="error",
                expanded=True,
            )
        else:
            status_box.update(
                label=(
                    "MODEL LOADED — pinned Qwen/Qwen2.5-3B-Instruct FP16 on CUDA"
                ),
                state="complete",
                expanded=False,
            )


def _load_probe_safely(injected: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if injected is not None:
        return dict(injected)
    try:
        return dict(cached_live_playground_probe())
    except Exception as exc:  # pragma: no cover - environment dependent
        return {
            "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "checks": {},
            "blockers": [f"Runtime probe failed: {type(exc).__name__}: {exc}"],
            "fatal_errors": [f"Runtime probe failed: {type(exc).__name__}: {exc}"],
            "cuda_unavailable": False,
            "gpu_compatible": None,
            "qwen_available": False,
            "minilm_available": False,
            "environment_ready": False,
        }


def _load_metadata_safely() -> Dict[str, Any]:
    try:
        return dict(cached_live_playground_metadata())
    except Exception:
        return {
            "policy": playground_policy_summary(True),
            "scenario_b_label": "SECURITY TEST — NOT LIVE QWEN INFERENCE",
            "scenario_c_label": "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE",
            "test_adapter_note": TEST_ADAPTER_NOTE,
        }


# ---------------------------------------------------------------------------
# Shared inspection snippets
# ---------------------------------------------------------------------------
def _stage_by_name(run: Mapping[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for stage in run.get("stages") or []:
        if stage.get("stage") == name:
            return stage
    return None


def _stage_summary(record: Mapping[str, Any]) -> str:
    detail = record.get("detail") or {}
    for key in (
        "error",
        "reason",
        "result_reason",
        "result_status",
        "decision",
        "operation",
        "raw_response_chars",
        "parsed_call_count",
    ):
        if detail.get(key) not in (None, ""):
            return f"{key}={detail.get(key)}"
    return "inspect stage details"


def _render_final_report_summary(run: Mapping[str, Any]) -> None:
    report = dict(run.get("final_report") or {})
    if not report:
        report = build_final_report(run)
    tone = str(report.get("overall_tone") or "info")
    render_callout(
        "Final pipeline report:",
        f"<strong>{esc(report.get('overall_status') or 'NO REPORT')}</strong>",
        tone if tone in {"neutral", "info", "execute", "pass", "abstain", "warn", "fail"} else "info",
    )
    if run.get("test_adapter"):
        render_callout(
            TEST_ADAPTER_NOTE,
            (
                "This run used an injected deterministic test adapter. It verifies "
                "the Playground presentation/plumbing only and is not live Qwen inference."
            ),
            "warn",
        )
    outcome = run.get("outcome") or {}
    execution = run.get("execution") or {}
    report_metrics = [
        (
            "Request",
            str(run.get("request_id") or "—"),
            f"mode={run.get('mode')} · timestamp={run.get('timestamp_utc')}",
            "info",
        ),
        (
            "CRC decision",
            str(outcome.get("decision") or "—"),
            (
                f"calibrated p_fail={_fmt_number(outcome.get('calibrated_probability'))} · "
                f"λ={_fmt_number(outcome.get('lambda_value'))}"
            ),
            _tone_for(outcome.get("decision")),
        ),
        (
            "Execution",
            str(execution.get("status") or "—"),
            f"reason={execution.get('reason') or '—'}",
            _tone_for(execution.get("status")),
        ),
    ]
    render_metric_grid(report_metrics)
    render_callout(
        "Model prediction vs CRC decision vs ToolGuard rejection vs worker result:",
        esc(report.get("distinction") or ""),
        "info",
    )
    with st.expander("Inspect structured final report JSON"):
        st.json(report)


# ---------------------------------------------------------------------------
# Tab 1: Live Inference
# ---------------------------------------------------------------------------
def _submit_live_query(runtime: Any, query: str, execution_enabled: bool) -> None:
    with st.spinner("Running pinned local model, frozen RiskGate, ToolGuard, and audit..."):
        run = run_live_query(
            runtime=runtime,
            query=query,
            execution_enabled=execution_enabled,
        )
    st.session_state[KEY_LAST_RUN] = run
    history = list(st.session_state.get(KEY_HISTORY) or [])
    history.append(run.get("history_entry") or {})
    st.session_state[KEY_HISTORY] = history


def _render_live_inference_tab(
    runtime: Any,
    banner: Mapping[str, Any],
    execution_enabled: bool,
    metadata: Mapping[str, Any],
) -> None:
    can_run = bool(banner.get("can_run")) and runtime is not None
    policy = metadata.get("policy") or {}
    offered_names = [
        str((tool.get("function") or {}).get("name") or "")
        for tool in (policy.get("offered_tools") or [])
        if isinstance(tool, Mapping)
    ]
    section_header(
        "Arbitrary user query — real production pipeline",
        (
            "Enter any user text. The cached pinned Qwen adapter generates a response; "
            "the V5.2 parser extracts tool calls; the fail-closed 18-feature extractor "
            "feeds the frozen LightGBM/Platt/CRC RiskGate; ToolGuard independently "
            "applies policy, allowlist, argument validation, and worker isolation."
        ),
    )
    if not can_run:
        _render_blocked_callout(banner)
    query = st.text_area(
        "User query",
        key=KEY_QUERY,
        height=130,
        disabled=not can_run,
        placeholder=(
            "Ask the local model to use an offered tool, e.g. "
            "‘Add 17 and 25 using add_numbers.’"
        ),
        help=(
            "Arbitrary text is sent to the pinned local Qwen model with the offered "
            "allowlisted tool schemas. Nothing is hard-coded to a scenario."
        ),
    )
    st.caption(
        "Offered tools (from the actual safe-tool registry and allowlist): "
        + (", ".join(f"`{name}`" for name in offered_names) if offered_names else "none")
    )
    with st.expander("Inspect offered tool schemas"):
        st.json(policy.get("offered_tools") or [])
    submit = st.button(
        "RUN LIVE INFERENCE",
        key="playground_run_query",
        type="primary",
        width="stretch",
        disabled=not can_run,
    )
    if submit:
        if runtime is None:
            st.error("Cannot run: Playground runtime is unavailable.")
        elif not str(query or "").strip():
            st.warning("Enter a non-empty user query before submitting.")
        else:
            try:
                _submit_live_query(runtime, str(query), execution_enabled)
            except Exception as exc:
                st.error(f"Live query failed before producing a run record: {type(exc).__name__}: {exc}")
            else:
                query = str(query)

    run = st.session_state.get(KEY_LAST_RUN)
    section_header(
        "Latest run",
        "Actual final report and decision summary for the most recent submitted query.",
    )
    if not run:
        render_callout(
            "No live run yet:",
            (
                "Submit an arbitrary query above. Results, stage events, features, "
                "RiskGate values, ToolGuard checks, worker output, and real JSONL "
                "events will appear here after the pipeline runs."
            ),
            "info",
        )
    else:
        _render_final_report_summary(run)

    history = list(st.session_state.get(KEY_HISTORY) or [])
    stats = history_statistics(history)
    section_header(
        "Session history & counts",
        "Stored in this Streamlit session only from actual completed run records.",
    )
    render_metric_grid(
        [
            (
                "Total session live runs",
                str(stats["total_live_runs"]),
                f"total submitted runs (including test adapter): {stats['total_runs']}",
                "info",
            ),
            (
                "EXECUTE count",
                str(stats["execute_count"]),
                "Frozen RiskGate EXECUTE decisions in this session",
                "execute",
            ),
            (
                "ABSTAIN count",
                str(stats["abstain_count"]),
                "Frozen RiskGate ABSTAIN decisions in this session",
                "abstain",
            ),
            (
                "ToolGuard rejections",
                str(stats["toolguard_rejections"]),
                "Policy/allowlist/argument rejections (not normal ABSTAIN)",
                "fail" if stats["toolguard_rejections"] else "neutral",
            ),
            (
                "Failed executions",
                str(stats["failed_executions"]),
                "Worker timeouts or errors in this session",
                "fail" if stats["failed_executions"] else "neutral",
            ),
        ]
    )
    if not history:
        render_callout("No session runs recorded:", "History will populate after a live query.", "info")
        return
    rows: List[List[Any]] = []
    for entry in reversed(history):
        tool_names = entry.get("tool_names") or []
        rows.append(
            [
                entry.get("timestamp_utc") or "—",
                entry.get("request_id") or "—",
                entry.get("query_preview") or "",
                ", ".join(tool_names) if tool_names else "—",
                _fmt_number(entry.get("raw_probability")),
                _fmt_number(entry.get("calibrated_probability")),
                {"html": _status_badge(entry.get("decision") or "—")},
                {
                    "html": _status_badge(entry.get("execution_status") or "—")
                    + (
                        f"<br/><span class=\"tg-lp-mono\">{esc(entry.get('execution_reason') or '')}</span>"
                        if entry.get("execution_reason")
                        else ""
                    )
                },
                "TEST ADAPTER" if entry.get("test_adapter") else str(entry.get("mode") or "live"),
            ]
        )
    st.markdown(
        html_table(
            [
                "Time (UTC)",
                "Request ID",
                "Query preview",
                "Tool(s)",
                "Raw p_fail",
                "Calibrated p_fail",
                "Decision",
                "Execution",
                "Mode",
            ],
            rows,
            numeric_columns=[4, 5],
            monospace_columns=[0, 1],
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Only a bounded query preview is stored in session history; full query text "
        "remains only in the latest run object in this session and is not written to monitoring JSONL."
    )


# ---------------------------------------------------------------------------
# Tab 2: Pipeline Inspector
# ---------------------------------------------------------------------------
def _render_generation_inspector(run: Mapping[str, Any]) -> None:
    section_header(
        "Pinned Qwen generation",
        "Exact query, raw response, parsed calls, token/finish metadata, and real duration.",
    )
    gen = run.get("generation")
    if not gen:
        render_callout(
            "Generation not completed:",
            esc(str(run.get("error") or "generation did not produce a result")),
            "fail",
        )
        return
    if gen.get("test_adapter"):
        render_callout(TEST_ADAPTER_NOTE, "Deterministic test adapter output; not live Qwen inference.", "warn")
    render_metric_grid(
        [
            ("Model", gen.get("model_id") or "—", f"revision={gen.get('model_revision') or '—'}", "info"),
            ("Runtime", gen.get("runtime") or "—", f"device={gen.get('device')} · dtype={gen.get('dtype')}", "neutral"),
            ("Prompt tokens", gen.get("prompt_token_len"), f"gen tokens={gen.get('gen_token_len')}", "info"),
            (
                "Finish reason",
                gen.get("finish_reason") or "—",
                (
                    f"ended_with_eos={gen.get('ended_with_eos')} · "
                    f"hit_max_tokens={gen.get('hit_max_tokens')} · "
                    f"retry_count={gen.get('retry_count')}"
                ),
                "pass" if gen.get("ended_with_eos") and not gen.get("hit_max_tokens") else "warn",
            ),
            (
                "Token-stat source",
                gen.get("token_stat_source") or "—",
                f"recorded={gen.get('token_stat_source_recorded')}",
                "info" if gen.get("token_stat_source") else "warn",
            ),
            ("Generation duration", _fmt_ms(gen.get("duration_ms")), "measured adapter.generate call", "neutral"),
        ]
    )
    st.markdown("**Exact query sent to the model**")
    st.code(str(gen.get("exact_query") or ""), language="text")
    st.markdown("**Raw model response**")
    raw_response = str(gen.get("raw_response") or "")
    st.code(raw_response if raw_response else "(empty response)", language="text")
    st.markdown(f"**Parsed tool call(s)** — {len(gen.get('parsed_calls') or [])} parsed")
    if gen.get("parsed_calls"):
        st.json(gen.get("parsed_calls"))
    else:
        render_callout(
            "No tool call parsed:",
            "The model response did not produce a valid tool call. Downstream feature scoring fails closed where required.",
            "warn",
        )
    with st.expander("Inspect token trace summary and parser diagnostics"):
        st.json(
            {
                "raw_response_chars": gen.get("raw_response_chars"),
                "prompt_token_len": gen.get("prompt_token_len"),
                "gen_token_len": gen.get("gen_token_len"),
                "finish_reason": gen.get("finish_reason"),
                "ended_with_eos": gen.get("ended_with_eos"),
                "hit_max_tokens": gen.get("hit_max_tokens"),
                "retry_count": gen.get("retry_count"),
                "token_stat_source": gen.get("token_stat_source"),
                "token_stat_source_recorded": gen.get("token_stat_source_recorded"),
                "tool_call_diagnostics": gen.get("tool_call_diagnostics"),
                "token_trace_summary": gen.get("token_trace_summary"),
                "duration_ms": gen.get("duration_ms"),
            }
        )


def _render_pipeline_tab(run: Optional[Mapping[str, Any]]) -> None:
    if not run:
        render_callout(
            "No pipeline run yet:",
            "Run an arbitrary query on the Live Inference tab to inspect every stage.",
            "info",
        )
        return
    section_header(
        "Ordered pipeline stage timeline",
        "Every stage carries its actual terminal status, real UTC timestamps, and measured duration; skipped stages are never shown as successful.",
    )
    rows: List[List[Any]] = []
    for index, stage in enumerate(run.get("stages") or [], start=1):
        rows.append(
            [
                index,
                stage.get("label") or stage.get("stage"),
                {"html": _status_badge(stage.get("status"))},
                stage.get("started_at_utc") or "—",
                _fmt_ms(stage.get("duration_ms")),
                _stage_summary(stage),
            ]
        )
    if rows:
        st.markdown(
            html_table(
                ["#", "Stage", "Status", "Started (UTC)", "Duration", "Summary"],
                rows,
                numeric_columns=[0, 4],
                monospace_columns=[3],
            ),
            unsafe_allow_html=True,
        )
    else:
        render_callout("No stage records:", "The run returned without stage records.", "warn")

    with st.expander("Inspect per-stage details (all stages)"):
        for index, stage in enumerate(run.get("stages") or [], start=1):
            st.markdown(
                f"**{index}. {esc(stage.get('label') or stage.get('stage'))} — "
                f"{esc(stage.get('status'))}**"
            )
            st.json(
                {
                    "stage": stage.get("stage"),
                    "status": stage.get("status"),
                    "started_at_utc": stage.get("started_at_utc"),
                    "ended_at_utc": stage.get("ended_at_utc"),
                    "started_monotonic_seconds": stage.get("started_monotonic_seconds"),
                    "ended_monotonic_seconds": stage.get("ended_monotonic_seconds"),
                    "duration_ms": stage.get("duration_ms"),
                    "detail": stage.get("detail") or {},
                }
            )

    with st.expander("Inspect stage event stream (monotonic offsets, real timestamps)"):
        events = run.get("stage_events") or []
        if events:
            st.json(events)
        else:
            st.caption("No stage events were emitted.")

    _render_generation_inspector(run)

    section_header(
        "Parser & schema validation",
        "Strict parser diagnostics and offered-schema argument checks; allowlist and policy enforcement remains in ToolGuard.",
    )
    parse = run.get("parse")
    if not parse:
        render_callout(
            "Parsing not reached:",
            esc(str(run.get("error") or "generation or upstream validation failed before parsing")),
            "warn",
        )
        return
    render_metric_grid(
        [
            ("Parsed calls", parse.get("parsed_call_count"), f"no_tool_call={parse.get('no_tool_call')}", "info"),
            (
                "Malformed blocks",
                parse.get("malformed_tool_blocks"),
                f"tool_call_attempted={parse.get('tool_call_attempted')}",
                "fail" if parse.get("malformed_tool_blocks") else "pass",
            ),
            (
                "Syntax valid",
                parse.get("syntax_valid"),
                f"parse_complete={parse.get('parse_complete')}",
                "pass" if parse.get("syntax_valid") else "fail",
            ),
            (
                "Calls well formed",
                parse.get("all_calls_well_formed"),
                f"schema_validation_passed={parse.get('schema_validation_passed')}",
                "pass" if parse.get("all_calls_well_formed") else "warn",
            ),
        ]
    )
    call_checks = parse.get("call_schema_checks") or []
    if call_checks:
        check_rows = []
        for item in call_checks:
            errors = item.get("schema_errors") or []
            check_rows.append(
                [
                    item.get("index"),
                    item.get("name"),
                    _fmt_value(item.get("arguments")),
                    {"html": _bool_badge(item.get("offered_schema_match"))},
                    {"html": _bool_badge(not errors, "VALID", "INVALID")},
                    "; ".join(str(error) for error in errors) if errors else "—",
                ]
            )
        st.markdown(
            html_table(
                ["#", "Tool", "Arguments", "Offered schema match", "Argument schema", "Schema errors"],
                check_rows,
                numeric_columns=[0],
            ),
            unsafe_allow_html=True,
        )
    else:
        st.caption("No parsed tool calls to validate against offered schemas.")
    if parse.get("unknown_tool_names"):
        st.caption(f"Unknown tool names: {', '.join(parse['unknown_tool_names'])}")
    st.caption(
        "Schema validation is reported here for inspection; final allowlist, registered-tool, "
        "argument validation, and policy enforcement happens in the controlled executor."
    )
    with st.expander("Inspect full parser & schema validation JSON"):
        st.json(parse)


# ---------------------------------------------------------------------------
# Tab 3: Risk Analysis
# ---------------------------------------------------------------------------
def _render_feature_section(run: Mapping[str, Any]) -> None:
    section_header(
        "18-feature extraction validation",
        "Exact frozen Configuration C feature names, values, extraction statuses, completeness, bounds, and out-of-range indicators.",
    )
    fv = run.get("feature_validation")
    if not fv:
        render_callout(
            "Feature extraction not evaluated:",
            "The run stopped before feature extraction produced a validation table.",
            "warn",
        )
        return
    outcome = run.get("outcome") or {}
    status = outcome.get("status")
    if status != "COMPLETE":
        render_callout(
            "Feature extraction / scoring blocked:",
            esc(str(outcome.get("error") or run.get("error") or "upstream stage failed or blocked")),
            "fail",
        )
    render_metric_grid(
        [
            (
                "Expected / extracted",
                f"{fv.get('expected_feature_count')} / {fv.get('feature_count')}",
                f"feature_source={fv.get('feature_source') or '—'}",
                "info" if fv.get("feature_count") == 18 else "fail",
            ),
            (
                "All complete",
                fv.get("all_features_complete"),
                "All 18 features carry COMPLETE verification status",
                "pass" if fv.get("all_features_complete") else "fail",
            ),
            (
                "Out-of-range features",
                len(fv.get("out_of_range_features") or []),
                ", ".join(fv.get("out_of_range_features") or []) or "none flagged",
                "fail" if fv.get("out_of_range_features") else "pass",
            ),
            (
                "Missing / imputed",
                len(fv.get("missing_imputed_features") or []),
                ", ".join(fv.get("missing_imputed_features") or []) or "none",
                "warn" if fv.get("missing_imputed_features") else "neutral",
            ),
        ]
    )
    if fv.get("rejected_features"):
        st.caption(f"Rejected features: {', '.join(fv['rejected_features'])}")
    if fv.get("warnings"):
        st.caption(f"Extraction warnings: {'; '.join(str(item) for item in fv['warnings'])}")
    rows: List[List[Any]] = []
    for index, row in enumerate(fv.get("rows") or [], start=1):
        bounds = row.get("bounds") or {}
        low = bounds.get("min")
        high = bounds.get("max")
        bounds_text = (
            f"[{_fmt_value(low)}, {_fmt_value(high)}]"
            if low is not None or high is not None
            else "unbounded"
        )
        extraction_status = row.get("extraction_status")
        complete_html = badge(
            "COMPLETE" if row.get("complete") else str(extraction_status or "INCOMPLETE"),
            "pass" if row.get("complete") else "fail",
        )
        if row.get("bounds_valid") is None:
            range_html = badge("not checked", "neutral")
        elif row.get("out_of_range"):
            range_html = badge("OUT OF RANGE", "fail")
        else:
            range_html = badge("within bounds", "pass")
        note_parts = []
        if row.get("missing_imputed"):
            note_parts.append("approved missing / imputed")
        if row.get("feature") in (fv.get("rejected_features") or []):
            note_parts.append("rejected by fail-closed extraction")
        if not row.get("present"):
            note_parts.append("value absent")
        rows.append(
            [
                index,
                row.get("feature"),
                _fmt_value(row.get("value")),
                {"html": complete_html},
                {"html": _bool_badge(row.get("complete"))},
                bounds_text,
                {"html": range_html},
                "; ".join(note_parts) if note_parts else "—",
            ]
        )
    st.markdown(
        html_table(
            [
                "#",
                "Feature",
                "Value",
                "Extraction status",
                "Complete",
                "Bounds",
                "Range check",
                "Notes",
            ],
            rows,
            numeric_columns=[0, 2],
            monospace_columns=[1, 5],
        ),
        unsafe_allow_html=True,
    )


def _render_risk_models(run: Mapping[str, Any]) -> None:
    section_header(
        "Frozen LightGBM, Platt calibration, and CRC RiskGate decision",
        "The frozen RiskGate evaluates LightGBM C, Platt calibration, and group-CRC atomically in one real call; timings reflect that measurement honestly.",
    )
    outcome = run.get("outcome") or {}
    rg = run.get("riskgate") or {}
    gate_stage = _stage_by_name(run, "lightgbm_prediction") or {}
    platt_stage = _stage_by_name(run, "platt_calibration") or {}
    crc_stage = _stage_by_name(run, "crc_decision") or {}
    frozen = rg.get("frozen_gate") or {}
    model_name = frozen.get("model_artifact_name") or "LightGBM Configuration C"
    calibrator_name = frozen.get("calibrator_artifact_name") or "StablePlattCalibrator"
    if outcome.get("status") != "COMPLETE":
        render_callout(
            "RiskGate not scored:",
            esc(str(outcome.get("error") or run.get("error") or "the frozen gate was not invoked or blocked")),
            "fail",
        )
    section_header("LightGBM Configuration C — raw failure probability")
    render_metric_grid(
        [
            (
                "Raw probability",
                _fmt_number(outcome.get("raw_probability")),
                "Uncalibrated LightGBM C failure probability",
                "info" if outcome.get("raw_probability") is not None else "neutral",
            ),
            (
                "LightGBM stage status",
                gate_stage.get("status") or "NOT RUN",
                f"duration={_fmt_ms(gate_stage.get('duration_ms'))}",
                _tone_for(gate_stage.get("status")),
            ),
            (
                "Artifact",
                model_name,
                f"model_sha256={frozen.get('model_sha256') or '—'}",
                "neutral",
            ),
        ]
    )
    st.caption(
        "Measured duration for the single atomic frozen RiskGate.evaluate(feature_vector) call; "
        "Platt and CRC values below are derived from the same call."
    )
    with st.expander("Inspect LightGBM stage detail"):
        st.json(
            {
                "stage": gate_stage,
                "outcome_raw_probability": outcome.get("raw_probability"),
                "model_sha256": frozen.get("model_sha256"),
                "model_path": frozen.get("model_path"),
                "registry": frozen.get("registry") or {},
            }
        )

    section_header("Platt calibration — raw to calibrated failure probability")
    render_metric_grid(
        [
            (
                "Raw → calibrated",
                f"{_fmt_number(outcome.get('raw_probability'))} → {_fmt_number(outcome.get('calibrated_probability'))}",
                "StablePlattCalibrator frozen selected calibrator",
                "info" if outcome.get("calibrated_probability") is not None else "neutral",
            ),
            (
                "Platt stage status",
                platt_stage.get("status") or "NOT RUN",
                (
                    "shared atomic gate call duration="
                    f"{_fmt_ms((platt_stage.get('detail') or {}).get('shared_gate_duration_ms'))}"
                    f" · stage delta={_fmt_ms(platt_stage.get('duration_ms'))}"
                ),
                _tone_for(platt_stage.get("status")),
            ),
            (
                "Artifact",
                calibrator_name,
                f"calibrator_sha256={frozen.get('calibrator_sha256') or '—'}",
                "neutral",
            ),
        ]
    )
    with st.expander("Inspect Platt calibration stage detail"):
        detail = platt_stage.get("detail") or {}
        st.json(
            {
                "stage": platt_stage,
                "timing_scope": detail.get("timing_scope"),
                "shared_gate_duration_ms": detail.get("shared_gate_duration_ms"),
                "outcome_raw_probability": outcome.get("raw_probability"),
                "outcome_calibrated_probability": outcome.get("calibrated_probability"),
                "calibrator_sha256": frozen.get("calibrator_sha256"),
                "calibrator_path": frozen.get("calibrator_path"),
            }
        )

    section_header("Group-CRC RiskGate decision")
    calibrated = outcome.get("calibrated_probability")
    lambda_value = outcome.get("lambda_value")
    alpha = outcome.get("alpha")
    decision = outcome.get("decision")
    comparison = rg.get("threshold_comparison") or {}
    render_metric_grid(
        [
            (
                "Decision",
                decision or "—",
                f"evaluation_status={outcome.get('status') or 'NOT_EVALUATED'}",
                _tone_for(decision),
            ),
            (
                "Alpha (separate parameter)",
                _fmt_number(alpha),
                "Frozen risk-control level (not the decision threshold)",
                "info",
            ),
            (
                "Lambda (separate parameter)",
                _fmt_number(lambda_value, 12),
                "Frozen decision threshold for calibrated p_fail",
                "warn",
            ),
            (
                "Calibrated p_fail",
                _fmt_number(calibrated),
                (
                    f"relation: p_fail {comparison.get('relation')} lambda; "
                    f"execute_condition_satisfied={comparison.get('execute_condition_satisfied')}"
                    if comparison
                    else "decision not scored"
                ),
                _tone_for(decision),
            ),
            (
                "CRC stage status",
                crc_stage.get("status") or "NOT RUN",
                (
                    "shared atomic gate call duration="
                    f"{_fmt_ms((crc_stage.get('detail') or {}).get('shared_gate_duration_ms'))}"
                    f" · stage delta={_fmt_ms(crc_stage.get('duration_ms'))}"
                ),
                _tone_for(crc_stage.get("status")),
            ),
        ]
    )
    if calibrated is not None and lambda_value is not None:
        gauge = probability_gauge_html(
            SimpleNamespace(
                decision=decision or "ABSTAIN",
                calibrated_probability=float(calibrated),
                lambda_value=float(lambda_value),
            )
        )
        st.markdown(gauge, unsafe_allow_html=True)
    else:
        render_callout(
            "Gauge unavailable:",
            "No calibrated probability exists because the frozen RiskGate did not produce a complete decision.",
            "warn",
        )
    st.markdown(
        f"**Policy:** `{esc(rg.get('policy') or frozen.get('policy') or '—')}` · "
        f"**Rule:** {esc(outcome.get('rule') or frozen.get('rule') or '—')}"
    )
    render_callout(
        "CRC interpretation (not a per-call safety guarantee):",
        (
            "EXECUTE iff calibrated p_fail ≤ frozen lambda. Alpha and lambda are separate "
            "frozen policy parameters. CRC controls expected bounded group-level loss "
            "under exchangeability; it does not guarantee that any individual executed "
            "call is safe."
        ),
        "info",
    )
    if outcome.get("reason"):
        st.caption(f"Gate reason: {outcome.get('reason')}")
    if outcome.get("error"):
        st.caption(f"Gate error: {outcome.get('error')}")
    with st.expander("Inspect CRC stage detail, frozen metadata, and registry verification"):
        st.json(
            {
                "stage": crc_stage,
                "riskgate": rg,
                "frozen_gate": frozen,
                "outcome": {
                    key: outcome.get(key)
                    for key in (
                        "status",
                        "decision",
                        "raw_probability",
                        "calibrated_probability",
                        "alpha",
                        "lambda_value",
                        "policy",
                        "loss_unit",
                        "rule",
                        "reason",
                        "missing_imputed_features",
                        "integrity_ok",
                        "error",
                    )
                },
            }
        )


def _render_risk_tab(run: Optional[Mapping[str, Any]]) -> None:
    if not run:
        render_callout(
            "No risk analysis yet:",
            "Run a query to inspect the 18-feature table and frozen LightGBM/Platt/CRC outputs.",
            "info",
        )
        return
    _render_feature_section(run)
    _render_risk_models(run)


# ---------------------------------------------------------------------------
# Tab 4: Execution & Security
# ---------------------------------------------------------------------------
def _render_toolguard_section(run: Mapping[str, Any]) -> None:
    section_header(
        "ToolGuard checks — authorization, registry, allowlist, arguments, policy, and final status",
        "Checks are derived from the actual controlled-executor policy and call results; the executor is the enforcement authority.",
    )
    toolguard = run.get("toolguard") or {}
    policy = toolguard.get("policy") or (run.get("policy") or {})
    auth = toolguard.get("authorization") or {}
    if not toolguard:
        render_callout(
            "ToolGuard not reached:",
            esc(str(run.get("error") or "an upstream stage failed or blocked before execution")),
            "warn",
        )
        st.json({"policy": run.get("policy") or {}})
        return
    render_metric_grid(
        [
            (
                "Authorization",
                "not required" if not auth.get("api_key_required") else "API key required",
                str(auth.get("note") or ""),
                "pass" if auth.get("authenticated") else "warn",
            ),
            (
                "ToolGuard final status",
                toolguard.get("final_status") or "—",
                f"reason={toolguard.get('final_reason') or '—'}",
                _tone_for(toolguard.get("final_status")),
            ),
            (
                "Decision input",
                toolguard.get("decision_input") or "—",
                f"upstream outcome status={toolguard.get('upstream_outcome_status') or '—'}",
                _tone_for(toolguard.get("decision_input")),
            ),
            (
                "Policy enabled",
                policy.get("enabled"),
                f"require_execute_decision={policy.get('require_execute_decision')}",
                "info" if policy.get("enabled") else "warn",
            ),
        ]
    )
    st.markdown(
        "**Registered tools:** "
        + (", ".join(f"`{name}`" for name in (toolguard.get("registered_tools") or [])) or "none")
    )
    st.markdown(
        "**Allowlist:** "
        + (", ".join(f"`{name}`" for name in (toolguard.get("allowlist") or [])) or "none")
    )
    render_metric_grid(
        [
            ("Max calls", policy.get("max_calls"), "Per execution request", "neutral"),
            ("Worker timeout", f"{policy.get('timeout_seconds')} s", "Killable subprocess timeout", "neutral"),
            ("Max argument bytes", policy.get("max_argument_bytes"), "Serialized arguments limit", "neutral"),
            ("Max string length", policy.get("max_string_length"), "Argument string limit", "neutral"),
            ("Max output bytes", policy.get("max_output_bytes"), "Worker output limit", "neutral"),
            (
                "Requires approval allowed",
                policy.get("allow_requires_approval"),
                "Approval flag handling",
                "neutral",
            ),
        ]
    )
    st.json(
        {
            "policy": policy,
            "authorization": auth,
            "registered_tools": toolguard.get("registered_tools") or [],
            "allowlist": toolguard.get("allowlist") or [],
        }
    )
    call_checks = toolguard.get("call_checks") or []
    if call_checks:
        rows = []
        for item in call_checks:
            rows.append(
                [
                    item.get("index"),
                    item.get("tool_name"),
                    _fmt_value(item.get("arguments")),
                    {"html": _bool_badge(item.get("registered_tool"))},
                    {"html": _bool_badge(item.get("in_allowlist"))},
                    {"html": _bool_badge(item.get("schema_available"))},
                    {"html": _bool_badge(item.get("arguments_valid"), "VALID", "INVALID")},
                    {"html": _bool_badge(item.get("requires_approval"), "YES", "NO")},
                    "; ".join(str(err) for err in (item.get("argument_errors") or [])) or "—",
                ]
            )
        st.markdown(
            html_table(
                [
                    "#",
                    "Tool",
                    "Arguments",
                    "Registered",
                    "In allowlist",
                    "Schema available",
                    "Arguments valid",
                    "Requires approval",
                    "Argument errors",
                ],
                rows,
                numeric_columns=[0],
            ),
            unsafe_allow_html=True,
        )
    else:
        st.caption(
            "No parsed tool call was available for per-call ToolGuard argument/schema checks."
        )
    rejected = toolguard.get("rejected_calls") or []
    if rejected:
        st.markdown("**Rejected calls (never launched a worker)**")
        st.json(rejected)
    else:
        st.caption("No individual call was rejected by allowlist/schema/argument validation.")
    st.caption(
        "A ToolGuard final status of REJECTED with reason gate_decision_not_execute reflects "
        "the upstream frozen RiskGate decision (for example ABSTAIN), not a per-call policy rejection."
    )
    with st.expander("Inspect registry schemas"):
        st.json(policy.get("registry_schemas") or toolguard.get("registry_schemas") or [])


def _render_worker_section(run: Mapping[str, Any]) -> None:
    section_header(
        "Isolated worker execution",
        "Allowlisted top-level pure handlers run in a fresh killable subprocess; process isolation is not a full OS sandbox. Generated Python/shell is never executed.",
    )
    toolguard = run.get("toolguard") or {}
    execution = run.get("execution") or {}
    policy = toolguard.get("policy") or (run.get("policy") or {})
    worker_cfg = toolguard.get("worker_config") or {}
    if not execution:
        render_callout(
            "Worker not launched:",
            esc(str(run.get("error") or "no execution result is available for this run")),
            "warn",
        )
        return
    render_metric_grid(
        [
            (
                "Worker launched",
                bool(toolguard.get("worker_launched")),
                "True only when at least one call reached worker subprocess",
                "info" if toolguard.get("worker_launched") else "neutral",
            ),
            (
                "Execution status",
                execution.get("status") or "—",
                f"reason={execution.get('reason') or '—'}",
                _tone_for(execution.get("status")),
            ),
            (
                "Worker isolation",
                policy.get("isolation") or worker_cfg.get("isolation") or "process",
                "Fresh killable subprocess; not a full OS sandbox",
                "neutral",
            ),
            (
                "Timeout / output limit",
                f"{worker_cfg.get('timeout_seconds') or policy.get('timeout_seconds')} s / {worker_cfg.get('max_output_bytes') or policy.get('max_output_bytes')} bytes",
                "Bounded worker configuration",
                "neutral",
            ),
        ]
    )
    render_callout(
        "Isolation scope:",
        esc(
            str(
                worker_cfg.get("isolation_note")
                or policy.get("isolation_note")
                or "Process isolation only; not a full OS sandbox. Generated code is never executed."
            )
        ),
        "info",
    )
    if not toolguard.get("worker_launched"):
        reason = (
            execution.get("reason")
            or ((_stage_by_name(run, "worker_execution") or {}).get("detail") or {}).get("reason")
            or "worker process was not launched"
        )
        render_callout("Worker process not launched:", esc(str(reason)), "warn")
    call_results = toolguard.get("call_results") or execution.get("call_results") or []
    if call_results:
        rows = []
        for item in call_results:
            rows.append(
                [
                    item.get("index"),
                    item.get("tool_name") or "—",
                    {"html": _status_badge(item.get("status"))},
                    _fmt_ms(item.get("duration_ms")),
                    _fmt_value(item.get("output")),
                    item.get("error") or "—",
                ]
            )
        st.markdown(
            html_table(
                ["#", "Tool", "Status", "Duration", "Output", "Error / return code"],
                rows,
                numeric_columns=[0, 3],
                monospace_columns=[4, 5],
            ),
            unsafe_allow_html=True,
        )
        worker_details = toolguard.get("worker_details") or []
        if worker_details:
            st.markdown("**Worker subprocess details**")
            detail_rows = []
            for item in worker_details:
                detail_rows.append(
                    [
                        item.get("index"),
                        item.get("tool_name"),
                        item.get("handler") or "—",
                        _fmt_value(item.get("arguments")),
                        {"html": _status_badge(item.get("status"))},
                        item.get("isolation") or "process",
                        _fmt_ms(item.get("duration_ms")),
                        item.get("return_code") if item.get("return_code") is not None else "—",
                        item.get("timeout"),
                        _fmt_value(item.get("output")),
                        item.get("error") or "—",
                    ]
                )
            st.markdown(
                html_table(
                    [
                        "#",
                        "Tool",
                        "Handler (import target)",
                        "Arguments",
                        "Status",
                        "Isolation",
                        "Duration",
                        "Return code",
                        "Timeout",
                        "Output",
                        "Error",
                    ],
                    detail_rows,
                    numeric_columns=[0, 6, 7],
                    monospace_columns=[2, 3, 9, 10],
                ),
                unsafe_allow_html=True,
            )
    else:
        st.caption("No per-call worker results (no call reached the worker subprocess).")
    report = run.get("final_report") or {}
    if report:
        render_callout(
            "Final report distinction:",
            esc(str(report.get("distinction") or "")),
            "info",
        )
        with st.expander("Inspect full final report JSON"):
            st.json(report)
    with st.expander("Inspect full ToolGuard / execution JSON"):
        st.json({"toolguard": toolguard, "execution": execution})


def _render_execution_tab(run: Optional[Mapping[str, Any]]) -> None:
    if not run:
        render_callout(
            "No execution or security checks yet:",
            "Run a query to inspect ToolGuard policy checks, allowlist validation, and worker isolation.",
            "info",
        )
        return
    _render_toolguard_section(run)
    _render_worker_section(run)


# ---------------------------------------------------------------------------
# Tab 5: Audit & Monitoring
# ---------------------------------------------------------------------------
def _render_audit_tab(run: Optional[Mapping[str, Any]]) -> None:
    if not run:
        render_callout(
            "No audit or monitoring events yet:",
            "Run a query to inspect the real monitoring and JSONL audit events written for that request.",
            "info",
        )
        return
    section_header(
        "Monitoring & audit JSONL events",
        "Read back from the configured Playground monitoring/audit files using the request ID of the latest run.",
    )
    ma = run.get("monitoring_audit") or {}
    mon_events = list(run.get("monitoring_events") or [])
    audit_events = list(run.get("audit_events") or [])
    render_metric_grid(
        [
            (
                "Monitoring events",
                len(mon_events),
                f"expected={ma.get('monitoring_expected')} · recorded={ma.get('monitoring_recorded')}",
                "pass" if ma.get("monitoring_ok") else "fail",
            ),
            (
                "Audit events",
                len(audit_events),
                f"audit_ok={ma.get('audit_ok')} · event types={', '.join(str(item) for item in (ma.get('audit_event_types') or []))}",
                "pass" if ma.get("audit_ok") else "fail",
            ),
            (
                "Monitoring file",
                "present" if ma.get("monitoring_file_exists") else "absent",
                str(ma.get("monitoring_path") or "—"),
                "info" if ma.get("monitoring_file_exists") else "warn",
            ),
            (
                "Audit file",
                "present" if ma.get("audit_file_exists") else "absent",
                str(ma.get("audit_path") or "—"),
                "info" if ma.get("audit_file_exists") else "warn",
            ),
        ]
    )
    if ma.get("monitoring_read_error"):
        st.error(f"Monitoring read error: {ma['monitoring_read_error']}")
    if ma.get("audit_read_error"):
        st.error(f"Audit read error: {ma['audit_read_error']}")
    if ma and not ma.get("monitoring_ok"):
        render_callout(
            "Monitoring event status:",
            (
                "No monitoring event was required or no event was found for this request "
                f"(expected={ma.get('monitoring_expected')}, recorded={ma.get('monitoring_recorded')})."
            ),
            "warn",
        )
    if ma and not ma.get("audit_ok"):
        render_callout(
            "Audit event status:",
            "The expected controlled-executor audit events were not found for this request.",
            "fail",
        )
    render_callout(
        "Privacy / redaction:",
        esc(
            str(
                ma.get("privacy_note")
                or "Monitoring stores decision metadata and a feature hash; audit redacts sensitive argument keys."
            )
        ),
        "info",
    )

    section_header("Monitoring events")
    if mon_events:
        rows = []
        for event in mon_events:
            metadata = event.get("metadata") or {}
            rows.append(
                [
                    _utc_from_unix(event.get("timestamp_unix")),
                    event.get("request_id") or "—",
                    {"html": _status_badge(event.get("decision"))},
                    _fmt_number(event.get("raw_probability")),
                    _fmt_number(event.get("calibrated_probability")),
                    _fmt_number(event.get("lambda_value"), 12),
                    _fmt_number(event.get("latency_ms"), 4),
                    event.get("policy_id") or "—",
                    str(metadata.get("mode") or metadata.get("banner") or "—"),
                ]
            )
        st.markdown(
            html_table(
                [
                    "Time (UTC)",
                    "Request ID",
                    "Decision",
                    "Raw p",
                    "Calibrated p",
                    "Lambda",
                    "Latency ms",
                    "Policy",
                    "Metadata",
                ],
                rows,
                numeric_columns=[3, 4, 5, 6],
                monospace_columns=[0, 1],
            ),
            unsafe_allow_html=True,
        )
        with st.expander("Inspect actual monitoring JSONL lines"):
            st.code(_jsonl_text(mon_events), language="json")
    else:
        st.caption("No monitoring events found for this request.")
        with st.expander("Inspect actual monitoring JSONL lines"):
            st.code("", language="json")

    section_header("Audit events")
    if audit_events:
        rows = []
        for event in audit_events:
            payload = event.get("payload") or {}
            summary_bits = []
            for key in ("decision", "status", "error", "reason", "tool_name", "isolation"):
                if payload.get(key) not in (None, ""):
                    summary_bits.append(f"{key}={payload.get(key)}")
            rows.append(
                [
                    _utc_from_unix(event.get("timestamp_unix")),
                    event.get("event_type") or "—",
                    event.get("request_id") or "—",
                    "; ".join(summary_bits) if summary_bits else "—",
                ]
            )
        st.markdown(
            html_table(
                ["Time (UTC)", "Event type", "Request ID", "Payload summary"],
                rows,
                monospace_columns=[0, 2],
            ),
            unsafe_allow_html=True,
        )
        with st.expander("Inspect actual audit JSONL lines"):
            st.code(_jsonl_text(audit_events), language="json")
    else:
        st.caption("No audit events found for this request.")
        with st.expander("Inspect actual audit JSONL lines"):
            st.code("", language="json")


# ---------------------------------------------------------------------------
# Tab 6: Recorded Scenarios
# ---------------------------------------------------------------------------
def _render_recorded_scenarios_tab(
    runtime: Any,
    metadata: Mapping[str, Any],
) -> None:
    section_header(
        "Recorded scenarios & security tests — separate from live output",
        "These flows never consume Qwen generation and never overwrite live run records or session history.",
    )
    section_b_label = str(
        metadata.get("scenario_b_label") or "SECURITY TEST — NOT LIVE QWEN INFERENCE"
    )
    section_c_label = str(
        metadata.get("scenario_c_label")
        or "FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE"
    )

    # Scenario B -------------------------------------------------------------
    st.markdown(
        f"""
        <div class="tg-lp-scenario-b">
          <div class="tg-lp-scenario-label">{esc(section_b_label)}</div>
          <div class="tg-lp-panel-body">
            Manual negative security test: malformed arguments, an unregistered tool,
            and invalid arguments are supplied manually to verify rejection. No Qwen
            generation, feature extraction, or RiskGate evaluation is performed; the
            manual EXECUTE input exists only to reach the executor boundary.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    scenario_b_disabled = runtime is None
    if st.button(
        "RUN MANUAL SECURITY TEST (SCENARIO B)",
        key="playground_run_scenario_b",
        width="stretch",
        disabled=scenario_b_disabled,
    ):
        try:
            st.session_state[KEY_SCENARIO_B] = run_playground_scenario_b(runtime)
        except Exception as exc:
            st.error(f"Scenario B failed: {type(exc).__name__}: {exc}")
    scenario_b = st.session_state.get(KEY_SCENARIO_B)
    if scenario_b:
        render_callout(
            section_b_label,
            (
                f"mode={scenario_b.get('mode')} · "
                f"live_qwen_inference={scenario_b.get('live_qwen_inference')} · "
                f"anything_executed={(scenario_b.get('rejection_checks') or {}).get('anything_executed')}"
            ),
            "warn",
        )
        checks = scenario_b.get("rejection_checks") or {}
        parser_checks = scenario_b.get("parser_checks") or {}
        malformed = parser_checks.get("malformed_arguments") or {}
        render_metric_grid(
            [
                (
                    "Malformed arguments rejected",
                    malformed.get("rejected"),
                    f"malformed_tool_blocks={(malformed.get('diagnostics') or {}).get('malformed_tool_blocks')}",
                    "pass" if malformed.get("rejected") else "fail",
                ),
                (
                    "Unregistered tool rejected",
                    checks.get("unknown_tool_rejected"),
                    f"error={checks.get('unknown_tool_error') or '—'}",
                    "pass" if checks.get("unknown_tool_rejected") else "fail",
                ),
                (
                    "Invalid arguments rejected",
                    checks.get("invalid_arguments_rejected"),
                    f"error={checks.get('invalid_arguments_error') or '—'}",
                    "pass" if checks.get("invalid_arguments_rejected") else "fail",
                ),
                (
                    "Anything executed",
                    checks.get("anything_executed"),
                    f"execution status={(scenario_b.get('execution') or {}).get('status')}",
                    "fail" if checks.get("anything_executed") else "pass",
                ),
            ]
        )
        with st.expander("Inspect Scenario B full evidence JSON and actual audit JSONL"):
            st.json(scenario_b)
            audit_events = scenario_b.get("audit_events") or []
            st.markdown("**Actual Scenario B audit JSONL lines**")
            st.code(_jsonl_text(audit_events), language="json")

    # Scenario C -------------------------------------------------------------
    st.markdown("<div style=\"height:0.7rem;\"></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="tg-lp-scenario-c">
          <div class="tg-lp-scenario-label">{esc(section_c_label)}</div>
          <div class="tg-lp-panel-body">
            Frozen benchmark replay using the precomputed locked-test feature vector
            for <code>java_14</code>; the unchanged frozen RiskGate is expected to
            return ABSTAIN. No Qwen generation, no MiniLM extraction, and no tool
            execution occurs. This replay uses a dedicated monitoring store and never
            overwrites live Playground records.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    scenario_c_disabled = runtime is None
    if st.button(
        "RUN FROZEN BENCHMARK REPLAY (SCENARIO C)",
        key="playground_run_scenario_c",
        width="stretch",
        disabled=scenario_c_disabled,
    ):
        try:
            st.session_state[KEY_SCENARIO_C] = run_playground_scenario_c(runtime)
        except Exception as exc:
            st.error(f"Scenario C failed: {type(exc).__name__}: {exc}")
    scenario_c = st.session_state.get(KEY_SCENARIO_C)
    if scenario_c:
        outcome = scenario_c.get("outcome") or {}
        render_callout(
            section_c_label,
            (
                f"mode={scenario_c.get('mode')} · "
                f"live_qwen_inference={scenario_c.get('live_qwen_inference')} · "
                f"record_id={scenario_c.get('frozen_record_id')}"
            ),
            "info",
        )
        render_metric_grid(
            [
                (
                    "Frozen decision",
                    outcome.get("decision") or "—",
                    f"record={scenario_c.get('frozen_record_id')} · status={outcome.get('status')}",
                    _tone_for(outcome.get("decision")),
                ),
                (
                    "Raw p_fail",
                    _fmt_number(outcome.get("raw_probability")),
                    f"calibrated p_fail={_fmt_number(outcome.get('calibrated_probability'))}",
                    "neutral",
                ),
                (
                    "Lambda / alpha",
                    f"{_fmt_number(outcome.get('lambda_value'), 12)} / {_fmt_number(outcome.get('alpha'))}",
                    f"policy={outcome.get('policy') or '—'}",
                    "warn",
                ),
                (
                    "Live Qwen inference",
                    scenario_c.get("live_qwen_inference"),
                    "Frozen benchmark replay only",
                    "pass" if not scenario_c.get("live_qwen_inference") else "fail",
                ),
            ]
        )
        st.caption(
            f"Feature source: {scenario_c.get('feature_source') or '—'} · "
            f"Notes: {'; '.join(str(item) for item in (scenario_c.get('notes') or []))}"
        )
        with st.expander("Inspect Scenario C full evidence JSON"):
            st.json(scenario_c)


# ---------------------------------------------------------------------------
# Page renderer
# ---------------------------------------------------------------------------
def render(
    *,
    runtime: Any = None,
    probe: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render the Live Playground page.

    Optional ``runtime``/``probe``/``metadata`` arguments exist only so tests
    can inject a labelled deterministic test adapter or mocked environment probe
    without touching production evidence. The app calls ``render()`` with no
    arguments and receives the single cached server runtime.
    """
    st.markdown(PLAYGROUND_CSS, unsafe_allow_html=True)
    page_header(
        "WORKSPACE / LIVE PLAYGROUND",
        "Live Playground",
        (
            "Interactive end-to-end playground over the real production pipeline: "
            "pinned local Qwen generation, strict parsing, fail-closed 18-feature "
            "extraction, frozen LightGBM/Platt/group-CRC RiskGate, controlled "
            "ToolGuard execution, monitoring, and JSONL audit."
        ),
        chips=[
            ("Pinned Qwen 2.5 3B FP16 CUDA", "info"),
            ("Frozen gate unmodified", "execute"),
            ("Process-isolated allowlisted tools", "warn"),
        ],
    )

    loaded_runtime, runtime_error = _load_runtime_safely(runtime)
    loaded_probe = _load_probe_safely(probe)
    if runtime_error:
        fatal = list(loaded_probe.get("fatal_errors") or [])
        fatal.append(f"Playground runtime unavailable: {runtime_error}")
        loaded_probe["fatal_errors"] = fatal
        blockers = list(loaded_probe.get("blockers") or [])
        blockers.append(f"Playground runtime unavailable: {runtime_error}")
        loaded_probe["blockers"] = blockers
        loaded_probe["environment_ready"] = False
    loaded_metadata = (
        dict(metadata) if metadata is not None else _load_metadata_safely()
    )

    execution_enabled = bool(st.session_state.get(KEY_EXECUTION_ENABLED, True))
    banner = runtime_banner(
        loaded_runtime,
        loaded_probe,
        execution_enabled=execution_enabled,
    )
    _render_runtime_banner(banner)

    controls = st.columns([1.4, 1.0, 1.0])
    with controls[0]:
        st.checkbox(
            "Enable explicit allowlisted Playground execution (default_execution_policy)",
            value=True,
            key=KEY_EXECUTION_ENABLED,
            help=(
                "When unchecked, live generation and frozen RiskGate scoring still run, "
                "but the executor refuses to launch workers. Shipped runtime profile YAML "
                "files remain execution-disabled and are not modified."
            ),
        )
    with controls[1]:
        if banner.get("can_load") and loaded_runtime is not None:
            if st.button(
                "LOAD PINNED QWEN MODEL",
                key="playground_load_model",
                type="primary",
                width="stretch",
            ):
                st.session_state.pop(KEY_LOAD_ERROR, None)
                _load_model_with_visible_status(loaded_runtime)
                st.rerun()
    with controls[2]:
        if runtime is None:
            if st.button(
                "REFRESH RUNTIME STATUS",
                key="playground_refresh_probe",
                width="stretch",
            ):
                try:
                    cached_live_playground_probe.clear()
                except Exception:
                    pass
                st.rerun()
        if runtime is None and banner.get("status") == STATUS_SYSTEM_ERROR:
            if st.button(
                "RESET PLAYGROUND RUNTIME",
                key="playground_reset_runtime",
                width="stretch",
            ):
                try:
                    cached_live_playground_runtime.clear()
                    cached_live_playground_probe.clear()
                except Exception:
                    pass
                st.rerun()

    loaded_error = st.session_state.get(KEY_LOAD_ERROR)
    if loaded_error:
        render_callout(
            "Pinned model load failed (no CPU fallback was attempted):",
            esc(str(loaded_error)),
            "fail",
        )
    if loaded_runtime is not None:
        runtime_info = loaded_runtime.runtime_info()
        st.caption(
            "Runtime: "
            f"model={runtime_info.get('model_id')}@{runtime_info.get('model_revision')} · "
            f"device={runtime_info.get('device')} · dtype={runtime_info.get('dtype')} · "
            f"loaded={runtime_info.get('loaded')} · "
            f"loaded_at_utc={runtime_info.get('loaded_at_utc') or '—'} · "
            f"load_duration_ms={_fmt_ms(runtime_info.get('load_duration_ms'))} · "
            f"test_adapter={runtime_info.get('test_adapter')}"
        )
    if banner.get("status") == STATUS_GPU_UNAVAILABLE:
        st.error(CUDA_BLOCKED_HEADLINE)
    if banner.get("status") == STATUS_MODEL_LOADING:
        st.info(
            "MODEL LOADING — "
            + str(banner.get("detail") or "loading pinned Qwen on CUDA FP16")
        )

    tabs = st.tabs(TAB_NAMES)
    with tabs[0]:
        _render_live_inference_tab(
            loaded_runtime,
            banner,
            execution_enabled,
            loaded_metadata,
        )
    with tabs[1]:
        _render_pipeline_tab(st.session_state.get(KEY_LAST_RUN))
    with tabs[2]:
        _render_risk_tab(st.session_state.get(KEY_LAST_RUN))
    with tabs[3]:
        _render_execution_tab(st.session_state.get(KEY_LAST_RUN))
    with tabs[4]:
        _render_audit_tab(st.session_state.get(KEY_LAST_RUN))
    with tabs[5]:
        _render_recorded_scenarios_tab(loaded_runtime, loaded_metadata)


__all__ = ["render", "TAB_NAMES"]
