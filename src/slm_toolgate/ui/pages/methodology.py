"""Methodology destination: pipeline, schema, policy, evidence scopes, limitations."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ..cache import (
    cached_crc_config,
    cached_features_config,
    cached_model_information,
)
from ..components.features import feature_schema_table
from ..components.layout import (
    callout_html,
    dataframe,
    html_table,
    page_header,
    pipeline_steps,
    render_callout,
    section_header,
    stage_cards,
)

FEATURE_STAGES = [
    {
        "number": "01",
        "title": "Problem framing",
        "purpose": "Decide whether a predicted tool call is safe enough to execute or should be escalated.",
        "input": "A recorded SLM tool-call attempt and frozen feature vector",
        "processing": "Selective execution: execute if risk is low, abstain otherwise",
        "output": "EXECUTE or ABSTAIN decision with a recorded reason",
        "why": "Executing every predicted call risks propagating failures; abstaining always loses coverage",
    },
    {
        "number": "02",
        "title": "Frozen feature contract",
        "purpose": "Fix the exact 18 Configuration C inputs before any model fitting.",
        "input": "Official-AST cohort rows with recorded Qwen2.5-3B-Instruct features",
        "processing": "Schema validation: exact names, finite numeric bounds, optional structural missingness",
        "output": "A validated 18-value vector in frozen order",
        "why": "Prevents leakage, label use, benchmark metadata, or schema drift at inference time",
    },
    {
        "number": "03",
        "title": "Phase 1 audit & grouped split",
        "purpose": "Establish a reproducible, leak-resistant evaluation protocol.",
        "input": "2,431 cohort rows with near-duplicate group identifiers",
        "processing": "Group-disjoint split: 1,215 train / 608 calibration / 608 locked test",
        "output": "Frozen cohort and split files with SHA-256 hashes",
        "why": "Keeps near-duplicate questions from crossing partitions and preserves an untouched test lock",
    },
    {
        "number": "04",
        "title": "Phase 2 grouped-CV model selection",
        "purpose": "Select the frozen risk model on training data only.",
        "input": "Training partition only (1,215 rows)",
        "processing": "Grouped 5-fold CV across Logistic Regression, LightGBM, Random Forest, and HistGradientBoosting configurations A–D",
        "output": "Frozen LightGBM Configuration C selected before test lock",
        "why": "Avoids test leakage and establishes a defensible model family",
    },
    {
        "number": "05",
        "title": "Phase 3 probability calibration",
        "purpose": "Map raw model scores to calibrated failure probabilities.",
        "input": "Training out-of-fold raw probabilities only",
        "processing": "Grouped-CV comparison of raw, Platt, and isotonic calibration",
        "output": "Frozen Platt calibrator (coefficient and intercept) saved with hash",
        "why": "CRC takes a calibrated failure probability as its score input",
    },
    {
        "number": "06",
        "title": "Phase 3 conformal risk control",
        "purpose": "Select a frozen decision threshold under a bounded-loss guarantee.",
        "input": "608 calibration rows / 573 near-duplicate groups of calibrated p_fail",
        "processing": "Group-level CRC at α = 0.05 with bounded loss over near_duplicate_groups",
        "output": "λ = 0.17501723653727247; execute iff calibrated p_fail ≤ λ",
        "why": "Controls expected bounded joint/group loss, not the conditional failure rate",
    },
    {
        "number": "07",
        "title": "Phase 4 lock & Phase 5 diagnostics",
        "purpose": "Evaluate once on the locked test and stress-test descriptively without changing the policy.",
        "input": "608 locked-test rows; frozen model, calibrator, and threshold",
        "processing": "Single deterministic inference replay plus exploratory Phase 5 diagnostics",
        "output": "Descriptive locked-test evidence, replay parity, and documented limitations",
        "why": "Separates confirmatory holdout evidence from exploratory stress checks",
    },
]

EVIDENCE_SCOPES = [
    [
        "Training grouped CV",
        "Model and calibrator selection",
        "Training partition only",
        "AP, ROC-AUC, Brier, ECE on out-of-fold predictions",
    ],
    [
        "Calibration-partition CRC",
        "Threshold selection and corrected bound",
        "608 calibration rows / 573 groups",
        "λ = 0.175017 at α = 0.05; corrected bound ≈ 0.0497",
    ],
    [
        "Locked-test evaluation",
        "Descriptive single-split evaluation",
        "608 test rows / 578 groups",
        "Coverage 0.5757; joint risk 0.0395; not a guarantee",
    ],
    [
        "Weeks 7–8 replay",
        "Exact decision reproduction",
        "608 locked-test rows",
        "0 decision mismatches with Phase 4",
    ],
    [
        "Phase 5 diagnostics",
        "Exploratory stress checks",
        "Synthetic drift and 1,000 windows",
        "No new distribution-free or conditional-rate guarantee",
    ],
]


def render() -> None:
    page_header(
        "RESEARCH / HOW IT WORKS",
        "Methodology",
        (
            "A plain-language and technical tour of ToolGuard: what enters, what the frozen "
            "model and calibrator do, how group conformal risk control makes the final decision, "
            "and which claims the evidence does and does not support."
        ),
        chips=[
            ("LightGBM C → Platt → group CRC", "info"),
            ("α = 0.05 · λ = 0.175017", "abstain"),
            ("No retraining or refitting", "neutral"),
        ],
    )

    section_header(
        "Seven-stage evidence pipeline",
        "Each stage is frozen and independently hashed. Stages 1–2 are engineering framing; stages 3–7 map to the research phases.",
    )
    stage_cards(FEATURE_STAGES)

    section_header(
        "End-to-end decision path",
        "ToolGuard executes this path in-process with the existing src/gate/risk_gate.py RiskGate.evaluate() implementation. It never reimplements prediction logic.",
    )
    pipeline_steps(
        [
            (
                "01 · INPUT",
                "Recorded feature vector",
                "18 frozen Configuration C features extracted from one locked-test call.",
            ),
            (
                "02 · MODEL",
                "LightGBM C",
                "Frozen Phase 2 pipeline returns a raw failure probability.",
            ),
            (
                "03 · CALIBRATE",
                "Platt scaling",
                "Frozen Phase 3 calibrator maps raw score to calibrated p_fail.",
            ),
            (
                "04 · POLICY",
                "Group CRC",
                "Execute iff calibrated p_fail ≤ 0.175017 at α = 0.05.",
            ),
            (
                "05 · AUDIT",
                "Decision + evidence",
                "EXECUTE or ABSTAIN, policy reason, timing, and integrity verification.",
            ),
        ]
    )

    section_header(
        "Exact 18-feature input schema",
        "Presentation metadata from configs/features.yaml; bounds and order are enforced authoritatively by src/gate/gate_config.py.",
    )
    features_config = cached_features_config()
    schema_rows = [
        [
            row["Feature"],
            row["Family"],
            row["Description"],
            row["Approved missing"],
        ]
        for row in feature_schema_table(features_config)
    ]
    st.markdown(
        html_table(
            ["Feature", "Family", "Description", "Approved missing"],
            schema_rows,
            monospace_columns=[0],
        ),
        unsafe_allow_html=True,
    )
    render_callout(
        "Validation contract enforced by RiskGate:",
        (
            "<strong>Exactly</strong> the 18 Configuration C names are required, with none missing and "
            "none extra. Numeric values must be finite and within configured bounds; count fields must "
            "be integral. Only <code>schema_complexity</code>, <code>argument_count_ratio</code>, and "
            "<code>query_tool_cosine</code> may be missing/NaN. Any other missing value, booleans, "
            "strings, infinities, or out-of-bounds values are rejected. IDs, labels, group IDs, raw "
            "questions/responses, and benchmark metadata are prohibited predictors."
        ),
        "info",
    )

    section_header("Calibration and the frozen decision rule")
    info = cached_model_information()
    params = info.get("platt_fitted_parameters", {})
    crc = cached_crc_config()["policy"]
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            f"""
            **Frozen model:** {info['model_name']}  
            **Artifact:** `{info['model_path']}`  
            **SHA-256:** `{info['model_sha256']}`  
            **Feature configuration:** {info['feature_configuration']} ({info['feature_count']} features)
            """
        )
    with right:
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
        '<div class="tg-formula">'
        '<span class="hl">p_raw</span>  = LightGBM Configuration C failure probability<br/>'
        '<span class="hl">p_cal</span>  = Platt(p_raw) = 1 / (1 + exp(-(a · p_raw + b)))<br/>'
        f'<span class="hl">λ</span>      = {float(crc["lambda"]):.17g}'
        f'    α = {float(crc["alpha"]):g}    loss unit = {crc["loss_unit"]}<br/>'
        '<br/>'
        '<span class="hl">EXECUTE</span>  if p_cal ≤ λ<br/>'
        '<span class="hl">ABSTAIN</span>  if p_cal &gt;  λ'
        "</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    render_callout(
        "What CRC controls:",
        "Expected bounded joint/group-level execution-failure loss under the stated exchangeability "
        "assumptions for the frozen model and calibrator.",
        "execute",
    )
    render_callout(
        "What CRC does not control:",
        "The conditional failure rate among executed calls (on the frozen locked test it is "
        "0.0686, above α = 0.05), deployment safety when exchangeability fails, or correctness of "
        "arbitrary tool execution beyond the labeled AST loss.",
        "warn",
    )

    section_header(
        "Evidence scopes",
        "Never mix these scopes in a claim: each row comes from a different frozen evaluation stage.",
    )
    st.markdown(
        html_table(
            ["Evidence scope", "Purpose", "Data used", "Interpretation"],
            EVIDENCE_SCOPES,
        ),
        unsafe_allow_html=True,
    )

    section_header(
        "Explicit limitations",
        "Preserved verbatim in scientific spirit with the research reports; none are hidden by the interface.",
    )
    st.markdown(
        """
        - **Recorded vectors only:** ToolGuard does not run Qwen2.5, does not generate new responses for arbitrary prompts, and does not execute tools.
        - **Single test split:** Locked-test numbers are descriptive and do not prove a distribution-free deployment guarantee.
        - **No conditional-rate control:** CRC bounds joint/group loss, not the failure rate conditioned on execution; on the frozen test split that rate is 0.0686 > α.
        - **Synthetic Phase 5A drift:** The schema-drift diagnostic reuses frozen text and uncertainty features and changes only schema-matching features. It is not actual Qwen re-inference and does not fabricate token/log-probability features.
        - **No Llama result:** Phase 5C is historically blocked locally (no weights/runtime/GPU/Ollama), and V3 Llama cross-model work is deferred for this single-model Qwen/Qwen2.5-3B-Instruct release; zero Llama predictions were generated.
        - **Repeated-split audit (V3):** The Phase 3 repeated-split study is complete as an isolated 1,000-split group-disjoint audit (`results/v3/stage3_repeated_splits/`); it does not alter frozen Phase 3/4 evidence, and Phase 5B window diagnostics remain a separate experiment.
        - **Data governance:** Benchmark licensing/provenance and human label adjudication remain outstanding; see `DATA_CARD.md` and `adjudication/`.
        """
    )
