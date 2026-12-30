"""System Diagnostics destination: honest runtime, integrity, and full verification."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ...services.inference_service import verify_all_locked_test_predictions
from ..cache import (
    cached_artifact_availability,
    cached_config_consistency,
    cached_crc_config,
    cached_dependency_status,
    cached_documentation_catalog,
    cached_features_config,
    cached_frozen_hash_rows,
    cached_integrity_checks,
    cached_manifest_report,
    cached_model_information,
    cached_project_config,
    cached_runtime_environment_rows,
    cached_system_status,
    cached_v3_operational_status,
    cached_v3_research_status,
    clear_caches,
)
from ..components.layout import (
    badge,
    dataframe,
    html_table,
    page_header,
    render_callout,
    render_metric_grid,
    section_header,
)
from ..state import KEY_ALL_VERIFICATION


def _status_badge(ok: bool, good: str = "VERIFIED", bad: str = "FAILED") -> str:
    return badge(good if ok else bad, "pass" if ok else "fail")


def render() -> None:
    page_header(
        "SYSTEM / INTEGRITY & RUNTIME",
        "System Diagnostics",
        (
            "Actual runtime environment, dependency availability, configuration consistency, "
            "18-feature schema check, frozen artifact hashes, manifest verification, and on-demand "
            "fresh inference verification across all 608 locked-test records. All checks are read-only."
        ),
        chips=[
            ("Local-only · no network", "neutral"),
            ("SHA-256 artifact checks", "info"),
            ("Real RiskGate verification", "execute"),
        ],
    )

    status = cached_system_status()
    manifest = cached_manifest_report()
    checks = cached_integrity_checks()
    passed_checks = sum(1 for check in checks if check["status"] == "passed")

    render_metric_grid(
        [
            (
                "Frozen artifacts",
                "Verified" if status["frozen_integrity_ok"] else "FAILED",
                f"{status['frozen_files_verified']} frozen files checked · {status['frozen_duration_ms']:.0f} ms",
                "execute" if status["frozen_integrity_ok"] else "fail",
            ),
            (
                "Artifact manifest",
                f"{status['manifest_entries_verified']} / {status['manifest_entries_total']}",
                "Tracked artifacts match SHA-256 and byte size"
                if status["manifest_ok"]
                else "Mismatch or missing entries — inspect details",
                "execute" if status["manifest_ok"] else "fail",
            ),
            (
                "Config consistency",
                "Consistent" if status["config_ok"] else "FAILED",
                "Presentation YAML mirrors frozen gate constants"
                if status["config_ok"]
                else str(status.get("config_error") or "check failed"),
                "execute" if status["config_ok"] else "fail",
            ),
            (
                "Feature schema",
                f"{status['feature_count']} / 18",
                "Exact Configuration C names and order"
                if status["schema_ok"]
                else "Schema check failed",
                "execute" if status["schema_ok"] else "fail",
            ),
            (
                "Integrity checks",
                f"{passed_checks} / {len(checks)}",
                "Gate inputs, Phase 2, Phase 3, and Phase 4 verified"
                if passed_checks == len(checks)
                else "One or more frozen integrity checks failed",
                "execute" if passed_checks == len(checks) else "fail",
            ),
        ]
    )

    if st.button("REFRESH DIAGNOSTICS", key="refresh_diagnostics_button", width="stretch"):
        clear_caches()
        st.rerun()

    tabs = st.tabs(
        [
            "Integrity & artifacts",
            "Environment & policy",
            "Full 608-row verification",
            "Documentation map",
            "V3 operations",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Integrity & artifacts
    # ------------------------------------------------------------------
    with tabs[0]:
        section_header(
            "Frozen artifact integrity checks",
            "Each check runs the existing gate verification functions against frozen Phase 1–4 artifacts.",
        )
        check_rows = []
        for check in checks:
            ok = check["status"] == "passed"
            check_rows.append(
                [
                    {"html": _status_badge(ok, "PASSED", "FAILED")},
                    check["label"],
                    f"{check['duration_ms']:.1f} ms",
                ]
            )
        st.markdown(
            html_table(
                ["Status", "Check", "Duration"],
                check_rows,
                numeric_columns=[2],
            ),
            unsafe_allow_html=True,
        )
        for check in checks:
            with st.expander(f"Details · {check['name']}"):
                detail = check["detail"]
                try:
                    st.json(json.loads(detail))
                except (TypeError, ValueError):
                    st.code(str(detail))

        section_header(
            "Artifact manifest verification",
            "Independent verification of every tracked path, SHA-256 digest, and byte size.",
        )
        if manifest["ok"]:
            render_callout(
                "Manifest verified:",
                f"{manifest['entries_verified']} / {manifest['entries_total']} tracked artifacts match "
                "SHA-256 and byte size.",
                "execute",
            )
        else:
            render_callout(
                "Manifest verification failed:",
                f"{manifest['entries_verified']} / {manifest['entries_total']} entries verified. "
                f"Missing: {len(manifest.get('missing', []))}; mismatched: {len(manifest.get('mismatched', []))}.",
                "fail",
            )
        with st.expander("Manifest details"):
            st.json(manifest)

        section_header(
            "Core artifact availability",
            "Checked directly on local disk from configs/project.yaml paths.",
        )
        availability_rows = [
            [
                item["label"],
                f"`{item['path']}`",
                "available" if item["available"] else "MISSING",
                f"{item['size_bytes']:,} bytes" if item.get("size_bytes") else "—",
            ]
            for item in cached_artifact_availability()
        ]
        st.markdown(
            html_table(
                ["Artifact", "Repository path", "Status", "Size"],
                availability_rows,
                numeric_columns=[3],
            ),
            unsafe_allow_html=True,
        )

        section_header(
            "Key frozen artifact hashes",
            "Expected SHA-256 values from the frozen project manifest and gate configuration.",
        )
        hash_rows = cached_frozen_hash_rows()
        st.markdown(
            html_table(
                ["Artifact", "Path", "SHA-256"],
                hash_rows,
                monospace_columns=[1, 2],
            ),
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Tab 2: Environment & policy
    # ------------------------------------------------------------------
    with tabs[1]:
        section_header(
            "Dependency availability",
            "Installed distribution versions read from package metadata without importing heavy libraries.",
        )
        dependency_rows = [
            [
                item["name"],
                item["version"],
                {"html": _status_badge(item["available"], "AVAILABLE", "MISSING")},
            ]
            for item in cached_dependency_status()
        ]
        st.markdown(
            html_table(
                ["Dependency", "Version", "Status"],
                dependency_rows,
                monospace_columns=[1],
            ),
            unsafe_allow_html=True,
        )

        section_header("Runtime environment")
        env_rows = cached_runtime_environment_rows()
        st.markdown(
            html_table(
                ["Component", "Version / value"],
                env_rows,
                monospace_columns=[1],
            ),
            unsafe_allow_html=True,
        )

        section_header("Frozen policy constants")
        crc = cached_crc_config()["policy"]
        info = cached_model_information()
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
        st.markdown(
            html_table(
                ["Field", "Value"],
                policy_rows,
                monospace_columns=[1],
            ),
            unsafe_allow_html=True,
        )

        try:
            consistency = cached_config_consistency()
            consistency_html = (
                f"<code>consistent = {consistency['consistent']}</code> · "
                f"policy <code>{consistency['policy_id']}</code> · "
                f"α = {consistency['alpha']:g} · λ = {consistency['lambda']} · "
                f"{consistency['feature_count']} features"
            )
            consistency_ok = True
        except Exception as exc:  # pragma: no cover - corruption path
            consistency_html = f"{type(exc).__name__}: {exc}"
            consistency_ok = False
        render_callout(
            "Configuration consistency:",
            consistency_html,
            "execute" if consistency_ok else "fail",
        )

        project = cached_project_config()
        section_header("Artifact paths")
        path_rows = [
            [key, value] for key, value in project["paths"].items()
        ]
        st.markdown(
            html_table(
                ["Config key", "Repository path"],
                path_rows,
                monospace_columns=[1],
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Project version {project['project']['version']} · status: "
            f"{project['project']['status']} · documentation updated "
            f"{project['project']['documentation_updated']}."
        )

    # ------------------------------------------------------------------
    # Tab 3: Full 608-row verification
    # ------------------------------------------------------------------
    with tabs[2]:
        section_header(
            "Verify complete locked test",
            "Run fresh inference through the actual RiskGate for every one of the 608 locked-test records and compare raw probability, calibrated probability, and decision with frozen Phase 4 outputs. This is a real verification executed on demand, not a precomputed claim.",
        )
        if st.button(
            "VERIFY COMPLETE LOCKED TEST",
            key="verify_complete_locked_test_button",
            type="primary",
            width="stretch",
        ):
            with st.spinner("Running fresh RiskGate inference on all 608 locked-test records…"):
                try:
                    verification = verify_all_locked_test_predictions()
                    st.session_state[KEY_ALL_VERIFICATION] = verification
                except Exception as exc:
                    st.session_state.pop(KEY_ALL_VERIFICATION, None)
                    st.error(f"Verification failed: {type(exc).__name__}: {exc}")

        verification = st.session_state.get(KEY_ALL_VERIFICATION)
        if verification:
            ok = bool(verification.get("ok"))
            render_metric_grid(
                [
                    (
                        "Records verified",
                        str(verification["n_records"]),
                        f"Fresh inference duration {verification['total_inference_duration_ms']:.1f} ms",
                        "info",
                    ),
                    (
                        "Decision mismatches",
                        str(verification["n_decision_mismatches"]),
                        "Compared with frozen Phase 4 policy decision",
                        "execute" if verification["n_decision_mismatches"] == 0 else "fail",
                    ),
                    (
                        "Probability mismatches",
                        str(verification["n_probability_mismatches"]),
                        f"Tolerance {verification['tolerance']:g}",
                        "execute" if verification["n_probability_mismatches"] == 0 else "fail",
                    ),
                    (
                        "Max absolute diff",
                        f"{verification['max_calibrated_abs_diff']:.3e}",
                        f"Calibrated · raw {verification['max_raw_abs_diff']:.3e}",
                        "execute" if ok else "fail",
                    ),
                ]
            )
            if ok:
                render_callout(
                    "Verified:",
                    f"All {verification['n_records']} records reproduced frozen Phase 4 decisions and "
                    f"probabilities with zero mismatches; {verification.get('files_verified')} frozen files checked.",
                    "execute",
                )
            else:
                render_callout(
                    "Mismatches detected:",
                    "Full verification detected decision or probability mismatches. Investigate immediately.",
                    "fail",
                )
            with st.expander("Machine-readable verification result"):
                st.json(verification)
        else:
            render_callout(
                "Not yet executed in this session:",
                "Click <strong>VERIFY COMPLETE LOCKED TEST</strong> to run real fresh inference across all "
                "608 locked-test records now.",
                "info",
            )

    # ------------------------------------------------------------------
    # Tab 4: Documentation map
    # ------------------------------------------------------------------
    with tabs[3]:
        section_header(
            "Documentation map",
            "Canonical documents for setup, operation, architecture, data, methodology, reproducibility, and research evidence.",
        )
        docs = cached_documentation_catalog()
        st.markdown(
            html_table(
                ["Document", "Purpose"],
                docs,
            ),
            unsafe_allow_html=True,
        )
        section_header("Honest limitations")
        st.markdown(
            """
            - The app performs fresh inference only on recorded benchmark feature vectors.
            - It does not generate new Qwen responses for arbitrary prompts or execute external tools.
            - Actual Qwen schema-drift re-inference remains blocked locally (no local model weights, CPU-only host); zero live predictions were generated.
            - Llama cross-model inference is deferred for this single-model Qwen/Qwen2.5-3B-Instruct release; zero Llama predictions or features were generated.
            - Synthetic schema perturbation is feature-level only; no token/log-probability features were fabricated.
            - Phase 3 repeated-split analysis is complete in V3 and isolated under results/v3/stage3_repeated_splits/.
            - Benchmark licensing/provenance and human label adjudication results remain unresolved; adjudication infrastructure is ready but labels are not invented.
            """
        )
        st.caption(
            "No credentials, API keys, or external network calls are required by ToolGuard. "
            "All model and data artifacts are local."
        )

    # ------------------------------------------------------------------
    # Tab 5: V3 operations
    # ------------------------------------------------------------------
    with tabs[4]:
        section_header(
            "V3 production readiness components",
            "Local registry, runtime security profile, monitoring store, and controlled execution status.",
        )
        ops = cached_v3_operational_status()
        profile = ops["runtime_profile"]
        registry = ops["model_registry"]
        monitoring = ops["monitoring"]
        render_metric_grid(
            [
                (
                    "Runtime profile",
                    str(profile["name"]),
                    "Local-first; no network or silent model download",
                    "info",
                ),
                (
                    "Model registry",
                    f"{registry['entries_verified']} / {registry['entries_total']}",
                    "Immutable frozen release entries verified"
                    if registry["ok"]
                    else "Registry verification failed",
                    "execute" if registry["ok"] else "fail",
                ),
                (
                    "Monitoring events",
                    str(monitoring["summary"]["n_events"]),
                    "Local JSONL event log (privacy-preserving)",
                    "info",
                ),
                (
                    "Controlled execution",
                    "DISABLED"
                    if not profile["allow_tool_execution"]
                    else "ENABLED",
                    "Allowlist-only, gated by EXECUTE decision",
                    "neutral" if not profile["allow_tool_execution"] else "execute",
                ),
            ]
        )
        st.markdown(
            f"**Profile description:** {profile['description']}  \n"
            f"**API key required:** {profile['require_api_key']}  \n"
            f"**Feature logging:** {profile['log_features']}  \n"
            f"**Monitoring store:** `{monitoring['path']}`"
        )
        st.markdown("**Extraction verification status**")
        v3_research = cached_v3_research_status()
        st.markdown(
            html_table(
                ["Feature", "Verification status"],
                [
                    [name, status]
                    for name, status in sorted(
                        v3_research.get("feature_extraction_status", {}).items()
                    )
                ],
                monospace_columns=[0],
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "See reports/FINAL_COMPLETION_AUDIT.md, reports/FINAL_V3_EXECUTION_REPORT.md, "
            "and RESEARCH_COMPLETION_STATUS.md."
        )
