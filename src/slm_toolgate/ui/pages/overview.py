"""Overview destination: frozen headline evidence and system orientation."""
from __future__ import annotations

import streamlit as st

from ...analytics.metrics import risk_coverage_frame
from ...analytics.visualizations import (
    decision_distribution_figure,
    risk_coverage_figure,
)
from ...utils.formatting import num, pct
from ..cache import (
    cached_all_execute_metrics,
    cached_crc_comparison,
    cached_key_findings,
    cached_presets,
    cached_primary_policy_metrics,
    cached_project_config,
    cached_system_status,
)
from ..components.layout import (
    callout_html,
    html_table,
    pipeline_steps,
    render_callout,
    render_html_table,
    render_metric_grid,
    section_header,
    page_header,
)
from ..navigation import PAGE_MODEL_PERFORMANCE, PAGE_RISK_ASSESSMENT
from ..state import set_page

PLOTLY_CONFIG = {"displayModeBar": False}


def render() -> None:
    project = cached_project_config()["project"]
    findings = cached_key_findings()
    primary = cached_primary_policy_metrics()
    baseline = cached_all_execute_metrics()

    page_header(
        "SLM-TOOLGATE / TOOLGUARD",
        "ToolGuard",
        (
            f"{project['subtitle']}. Score recorded SLM tool-call feature vectors with a "
            "frozen LightGBM model, calibrate failure probability with Platt scaling, and "
            "apply a frozen group-level conformal risk control threshold to decide "
            "EXECUTE or ABSTAIN."
        ),
        chips=[
            ("Frozen LightGBM C", "info"),
            ("Frozen Platt calibrator", "info"),
            ("Group CRC α = 0.05 · λ = 0.175017", "abstain"),
            ("Offline · local artifacts", "neutral"),
        ],
    )

    render_metric_grid(
        [
            (
                "Locked-test coverage",
                pct(findings["coverage"]),
                f"{findings['executed']} executed / {findings['n_test']} locked-test records",
                "info",
            ),
            (
                "Executed failures",
                str(findings["executed_failures"]),
                f"{findings['all_execute_failures'] - findings['executed_failures']} failures avoided vs all-execute baseline",
                "execute",
            ),
            (
                "Empirical joint risk",
                num(findings["joint_risk"]),
                f"α = 0.05 · all-execute baseline {num(findings['all_execute_risk'])}",
                "abstain",
            ),
            (
                "Calibrated ROC-AUC",
                num(findings["calibrated_roc_auc"]),
                f"Brier {num(findings['calibrated_brier'])} · ECE {num(findings['calibrated_ece'])} · AP {num(findings['calibrated_ap'])}",
                "neutral",
            ),
        ]
    )

    left, right = st.columns([1.38, 1.0], gap="medium")
    with left:
        section_header(
            "Risk–coverage decision surface",
            "Frozen Phase 4 locked-test comparator across frozen group-CRC thresholds and the all-execute baseline.",
        )
        st.plotly_chart(
            risk_coverage_figure(risk_coverage_frame(cached_crc_comparison())),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with right:
        section_header(
            "Execution footprint",
            "How selective abstention changes the 608-record locked test relative to executing everything.",
        )
        st.plotly_chart(
            decision_distribution_figure(primary, baseline),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        render_callout(
            "Evidence-scope reminder:",
            "Grouped CV, calibration-partition CRC, locked-test evaluation, and Phase 5 diagnostics "
            "are separate evidence scopes. A single frozen test split does not prove a deployment "
            "guarantee, and CRC does not control the conditional failure rate among executed calls.",
            "warn",
        )

    action_left, action_right, _ = st.columns([1.0, 1.0, 2.2])
    with action_left:
        st.button(
            "Open Risk Assessment →",
            key="overview_open_risk",
            type="primary",
            width="stretch",
            on_click=set_page,
            args=(PAGE_RISK_ASSESSMENT,),
        )
    with action_right:
        st.button(
            "Explore Model Performance →",
            key="overview_open_model",
            width="stretch",
            on_click=set_page,
            args=(PAGE_MODEL_PERFORMANCE,),
        )

    section_header(
        "Decision flow",
        "Every live assessment follows the same frozen path and delegates prediction and policy logic to RiskGate.",
    )
    pipeline_steps(
        [
            (
                "01 · INPUT",
                "Recorded feature vector",
                "Exact 18-feature Configuration C schema; only 3 approved structural-missing fields.",
            ),
            (
                "02 · MODEL",
                "LightGBM C",
                "Frozen Phase 2 pipeline returns a raw failure probability.",
            ),
            (
                "03 · CALIBRATE",
                "Platt scaling",
                "Frozen Phase 3 calibrator maps the raw score to calibrated p_fail.",
            ),
            (
                "04 · POLICY",
                "Group CRC",
                "Execute iff calibrated p_fail ≤ 0.175017 at α = 0.05.",
            ),
            (
                "05 · AUDIT",
                "Decision + evidence",
                "EXECUTE/ABSTAIN, policy reason, timing, and hash verification.",
            ),
        ]
    )

    section_header("Frozen evidence snapshot")
    evidence_rows = [
        ["Frozen cohort", "2,431 rows · 2,296 near-duplicate groups · 10 categories"],
        [
            "Split protocol",
            "1,215 train / 608 calibration / 608 locked test · 0 groups crossing splits",
        ],
        [
            "Model selection",
            f"Training grouped-CV LightGBM C · mean AP {num(findings['cv_lightgbm_ap'])}",
        ],
        [
            "Calibration selection",
            f"Training grouped-CV Platt · Brier {num(findings['cv_platt_brier'])} · ECE {num(findings['cv_platt_ece'])}",
        ],
        [
            "Locked test (descriptive)",
            f"Coverage {pct(findings['coverage'])} · joint risk {num(findings['joint_risk'])} · conditional rate {num(findings['conditional_failure_rate'])}",
        ],
        [
            "Weeks 7–8 offline replay",
            f"{findings['replay_records']} records · {findings['replay_decision_mismatches']} decision mismatches",
        ],
    ]
    st.markdown(
        html_table(["Evidence item", "Frozen result"], evidence_rows),
        unsafe_allow_html=True,
    )

    status = cached_system_status()
    render_metric_grid(
        [
            (
                "Frozen artifacts verified",
                f"{status['frozen_files_verified']} files",
                "SHA-256 snapshot checks protect Phase 1–4 outputs",
                "execute" if status["frozen_integrity_ok"] else "fail",
            ),
            (
                "Artifact manifest",
                f"{status['manifest_entries_verified']} / {status['manifest_entries_total']}",
                "Current files match recorded SHA-256 and byte size"
                if status["manifest_ok"]
                else "Manifest mismatch — inspect System Diagnostics",
                "execute" if status["manifest_ok"] else "fail",
            ),
            (
                "Fresh inference vs Phase 4",
                f"{findings['replay_decision_mismatches']} mismatches",
                "Frozen replay verifies all 608 locked-test decisions",
                "execute" if findings["replay_decision_mismatches"] == 0 else "fail",
            ),
            (
                "Inference implementation",
                "Real RiskGate",
                "No mock logic; fresh inference calls RiskGate.evaluate()",
                "info",
            ),
        ]
    )

    section_header(
        "Verified demonstration presets",
        "Preset decisions are checked against frozen Phase 4 predictions at load time. Ground-truth outcomes are not shown here.",
    )
    preset_rows = [
        [
            preset["id"],
            preset["category_short"],
            {"html": _decision_pill(preset["expected_decision"])},
            f"{preset['frozen_calibrated_probability']:.6f}",
        ]
        for preset in cached_presets()
    ]
    st.markdown(
        html_table(
            ["Preset record", "Category", "Frozen policy decision", "Frozen calibrated p_fail"],
            preset_rows,
            numeric_columns=[3],
            monospace_columns=[0],
        ),
        unsafe_allow_html=True,
    )


def _decision_pill(decision: str) -> str:
    from ..components.layout import badge

    return badge(decision, "execute" if decision == "EXECUTE" else "abstain")
