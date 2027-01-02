"""Streamlit cache wrappers around read-only ToolGuard services.

Cached values are configuration, frozen data, frozen evidence, figure bytes,
and the loaded RiskGate instance. No ground truth is cached; record reveal is
handled explicitly by session state after a user action.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from ..config.settings import (
    load_crc_config,
    load_features_config,
    load_model_config,
    load_project_config,
    validate_config_consistency,
)
from ..data.data_repository import load_cohort, locked_test_ids
from ..services import evaluation_service as ev
from ..services import inference_service as inf
from ..services import integrity_service as integ
from ..services import system_service as sysv
from ..services.dataset_service import (
    category_summary,
    dataset_overview,
    feature_missingness_table,
    get_presets,
    locked_test_categories,
    split_summary_table,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_project_config() -> Dict[str, Any]:
    return load_project_config()


@st.cache_data(show_spinner=False)
def cached_model_config() -> Dict[str, Any]:
    return load_model_config()


@st.cache_data(show_spinner=False)
def cached_features_config() -> Dict[str, Any]:
    return load_features_config()


@st.cache_data(show_spinner=False)
def cached_crc_config() -> Dict[str, Any]:
    return load_crc_config()


@st.cache_data(show_spinner=False)
def cached_config_consistency() -> Dict[str, Any]:
    return validate_config_consistency()


# ---------------------------------------------------------------------------
# Data and presets
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_locked_test_ids() -> List[str]:
    return locked_test_ids()


@st.cache_data(show_spinner=False)
def cached_locked_test_categories() -> Dict[str, str]:
    return locked_test_categories()


@st.cache_data(show_spinner=False)
def cached_presets() -> List[Dict[str, Any]]:
    """Return presets for the UI with ground-truth labels stripped.

    ``get_presets`` keeps ``y_loss`` internally for verification/tests, but the
    presentation cache must never carry the ground-truth outcome before the
    explicit post-inference reveal action.
    """
    return [
        {key: value for key, value in preset.items() if key != "y_loss"}
        for preset in get_presets()
    ]


@st.cache_data(show_spinner=False)
def cached_dataset_overview() -> Dict[str, Any]:
    return dataset_overview()


@st.cache_data(show_spinner=False)
def cached_split_summary() -> pd.DataFrame:
    return split_summary_table()


@st.cache_data(show_spinner=False)
def cached_category_summary() -> pd.DataFrame:
    return category_summary()


@st.cache_data(show_spinner=False)
def cached_feature_missingness() -> pd.DataFrame:
    return feature_missingness_table()


@st.cache_data(show_spinner=False)
def cached_cohort() -> pd.DataFrame:
    return load_cohort()


# ---------------------------------------------------------------------------
# Frozen evaluation evidence
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_key_findings() -> Dict[str, Any]:
    return ev.key_findings()


@st.cache_data(show_spinner=False)
def cached_primary_policy_metrics() -> Dict[str, Any]:
    return ev.primary_policy_metrics()


@st.cache_data(show_spinner=False)
def cached_all_execute_metrics() -> Dict[str, Any]:
    return ev.all_execute_metrics()


@st.cache_data(show_spinner=False)
def cached_test_model_metrics() -> pd.DataFrame:
    return ev.test_model_metrics()


@st.cache_data(show_spinner=False)
def cached_test_calibration_metrics() -> pd.DataFrame:
    return ev.test_calibration_metrics()


@st.cache_data(show_spinner=False)
def cached_category_diagnostics() -> pd.DataFrame:
    return ev.category_diagnostics()


@st.cache_data(show_spinner=False)
def cached_test_confusion_matrix() -> pd.DataFrame:
    return ev.test_confusion_matrix()


@st.cache_data(show_spinner=False)
def cached_model_comparison() -> pd.DataFrame:
    return ev.model_comparison()


@st.cache_data(show_spinner=False)
def cached_calibration_comparison() -> pd.DataFrame:
    return ev.calibration_comparison()


@st.cache_data(show_spinner=False)
def cached_crc_comparison() -> pd.DataFrame:
    return ev.crc_comparison()


@st.cache_data(show_spinner=False)
def cached_category_comparison() -> pd.DataFrame:
    return ev.category_comparison()


@st.cache_data(show_spinner=False)
def cached_phase5_comparison() -> pd.DataFrame:
    return ev.phase5_comparison()


@st.cache_data(show_spinner=False)
def cached_schema_drift_metrics() -> pd.DataFrame:
    return ev.schema_drift_metrics()


@st.cache_data(show_spinner=False)
def cached_window_recalibration_summary() -> pd.DataFrame:
    return ev.window_recalibration_summary()


@st.cache_data(show_spinner=False)
def cached_window_threshold_stability() -> pd.DataFrame:
    return ev.window_threshold_stability()


@st.cache_data(show_spinner=False)
def cached_cross_model_feasibility() -> Dict[str, Any]:
    return ev.cross_model_feasibility()


@st.cache_data(show_spinner=False)
def cached_offline_replay_summary() -> Dict[str, Any]:
    return ev.offline_replay_summary()


@st.cache_data(show_spinner=False)
def cached_split_metadata() -> Dict[str, Any]:
    return ev.split_metadata()


@st.cache_data(show_spinner=False)
def cached_split_distribution_audit() -> Dict[str, Any]:
    return ev.split_distribution_audit()


@st.cache_data(show_spinner=False)
def cached_figure_catalog() -> Dict[str, Dict[str, Any]]:
    return ev.figure_catalog()


@st.cache_data(show_spinner=False)
def cached_figure_bytes(key: str) -> Optional[bytes]:
    item = cached_figure_catalog().get(key)
    if not item or not item.get("available"):
        return None
    try:
        return item["path"].read_bytes()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Model, integrity, and diagnostics
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_model_information() -> Dict[str, Any]:
    return inf.model_information()


@st.cache_data(show_spinner=False)
def cached_integrity_checks() -> List[Dict[str, Any]]:
    return [check.as_dict() for check in integ.collect_integrity_checks()]


@st.cache_data(show_spinner=False)
def cached_manifest_report() -> Dict[str, Any]:
    return integ.verify_artifact_manifest()


@st.cache_data(show_spinner=False)
def cached_frozen_integrity() -> Dict[str, Any]:
    return integ.verify_frozen_integrity()


@st.cache_data(show_spinner=False)
def cached_system_status() -> Dict[str, Any]:
    return sysv.system_status_snapshot()


@st.cache_data(show_spinner=False)
def cached_runtime_environment_rows() -> List[List[str]]:
    return sysv.runtime_environment_rows()


@st.cache_data(show_spinner=False)
def cached_dependency_status() -> List[Dict[str, Any]]:
    return sysv.dependency_status()


@st.cache_data(show_spinner=False)
def cached_artifact_availability() -> List[Dict[str, Any]]:
    return sysv.artifact_availability()


@st.cache_data(show_spinner=False)
def cached_frozen_hash_rows() -> List[List[str]]:
    return sysv.frozen_artifact_hash_rows()


@st.cache_data(show_spinner=False)
def cached_documentation_catalog() -> List[List[str]]:
    return sysv.documentation_catalog()


@st.cache_data(show_spinner=False)
def cached_v3_research_status() -> Dict[str, Any]:
    from ..services import v3_service

    return v3_service.research_status_snapshot()


@st.cache_data(show_spinner=False)
def cached_v3_operational_status() -> Dict[str, Any]:
    from ..services import v3_service

    return v3_service.operational_status_snapshot()


@st.cache_data(show_spinner=False)
def cached_v3_adjudication_template() -> List[Dict[str, str]]:
    from ..services import v3_service

    return v3_service.adjudication_template_rows()


@st.cache_resource(show_spinner=False)
def cached_risk_gate():
    """Warm and return the process-cached frozen RiskGate instance."""
    return inf.get_risk_gate()


# ---------------------------------------------------------------------------
# Live Playground (one cached pinned Qwen runtime per Streamlit server)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def cached_live_playground_runtime():
    """Return the single process-wide Playground runtime.

    ``st.cache_resource`` keeps one local Qwen adapter + production service +
    MiniLM embedder per Streamlit server process so navigating between pages or
    rerunning the form never loads a duplicate model instance. The adapter is
    built lazily and only loads the pinned FP16 CUDA weights on explicit user
    action, with no CPU fallback.
    """
    from ..services import live_playground as lp

    return lp.build_playground_runtime()


@st.cache_resource(show_spinner=False)
def cached_live_playground_metadata() -> Dict[str, Any]:
    """Expose read-only frozen gate/registry/policy metadata to the UI."""
    from ..services import live_playground as lp

    return lp.playground_metadata()


@st.cache_data(ttl=10, show_spinner=False)
def cached_live_playground_probe() -> Dict[str, Any]:
    """Honest runtime probe (CUDA/GPU, pinned weights, MiniLM, frozen gate)."""
    from ..services import live_playground as lp

    return lp.probe_playground_environment()


def clear_caches() -> None:
    """Clear Streamlit and process caches (for explicit reload/testing)."""
    st.cache_data.clear()
    st.cache_resource.clear()
    inf.clear_cached_gate()
