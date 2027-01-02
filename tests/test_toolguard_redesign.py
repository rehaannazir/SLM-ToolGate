"""Tests for the redesigned ToolGuard architecture, components, and visual system."""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ARTIFACTS_PRESENT = all(
    (ROOT / relative).exists()
    for relative in [
        "data/processed/phase2_official_ast_v1.csv",
        "data/processed/phase2_official_ast_split_v1.csv",
        "data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv",
        "models/lightgbm/C_lightgbm.joblib",
        "models/phase3/selected_calibrator.joblib",
        "results/phase3/crc_threshold_results.csv",
        "results/phase4/test_evaluation_predictions.csv",
    ]
)
requires_artifacts = pytest.mark.skipif(
    not ARTIFACTS_PRESENT,
    reason="Authorized local frozen benchmark/model/result artifacts are not present.",
)


# ---------------------------------------------------------------------------
# Architecture, boundaries, and navigation
# ---------------------------------------------------------------------------
def test_01_target_architecture_and_reexport_shims_preserve_old_imports() -> None:
    import slm_toolgate.data as data_shim
    import slm_toolgate.integrity as integrity_shim
    import slm_toolgate.metrics as metrics_shim
    import slm_toolgate.model as model_shim
    import slm_toolgate.paths as paths_shim
    from slm_toolgate.config import settings as config_settings
    from slm_toolgate.data import data_repository
    from slm_toolgate.domain import schemas
    from slm_toolgate.services import (
        dataset_service,
        evaluation_service,
        inference_service,
        integrity_service,
        system_service,
    )
    from slm_toolgate.ui import cache, navigation, state, theme
    from slm_toolgate.ui.components import features, figures, layout, result
    from slm_toolgate.ui.pages import (
        dataset_explorer,
        live_playground,
        methodology,
        model_performance,
        overview,
        research_experiments,
        risk_assessment,
        system_diagnostics,
    )
    from slm_toolgate.utils import formatting, paths

    assert model_shim.run_fresh_inference is inference_service.run_fresh_inference
    assert model_shim.InferenceOutcome is schemas.InferenceOutcome
    assert data_shim.get_presets is dataset_service.get_presets
    assert data_shim.load_cohort is data_repository.load_cohort
    assert metrics_shim.key_findings is evaluation_service.key_findings
    assert integrity_shim.sha256_file is integrity_service.sha256_file
    assert paths_shim.ROOT == paths.ROOT
    for module in (
        config_settings,
        dataset_service,
        evaluation_service,
        inference_service,
        integrity_service,
        system_service,
        cache,
        navigation,
        state,
        theme,
        features,
        figures,
        layout,
        result,
        dataset_explorer,
        live_playground,
        methodology,
        model_performance,
        overview,
        research_experiments,
        risk_assessment,
        system_diagnostics,
        formatting,
        paths,
    ):
        assert module is not None
    from repo_checks import check_ui_architecture_boundary

    assert check_ui_architecture_boundary(ROOT)["ok"] is True


def test_02_navigation_has_exact_eight_destinations_in_order() -> None:
    from slm_toolgate.ui import navigation

    expected = [
        "Overview",
        "Live Playground",
        "Risk Assessment",
        "Model Performance",
        "Dataset Explorer",
        "Methodology",
        "Research Experiments",
        "System Diagnostics",
    ]
    assert navigation.PAGES == expected
    flattened = [page for _, pages in navigation.NAV_GROUPS for page in pages]
    assert flattened == expected
    assert set(navigation.PAGE_KEYS) == set(expected)
    assert len(set(navigation.PAGE_KEYS.values())) == 8


# ---------------------------------------------------------------------------
# Theme, config, dependency pins
# ---------------------------------------------------------------------------
def test_03_dark_theme_palette_and_streamlit_config() -> None:
    from slm_toolgate.ui import theme

    expected_palette = {
        "bg": "#0A0F14",
        "bg_secondary": "#0E151D",
        "panel": "#121C26",
        "raised": "#17232E",
        "border": "rgba(160,190,205,0.14)",
        "text": "#EAF2F5",
        "text_secondary": "#99ABB6",
        "text_muted": "#6F8290",
        "teal": "#67E3D0",
        "blue": "#80A7FF",
        "green": "#65D6A5",
        "amber": "#F0BC72",
        "rose": "#F07D85",
    }
    assert theme.PALETTE == expected_palette
    for value in expected_palette.values():
        assert value in theme.GLOBAL_CSS
    for tone in ("neutral", "info", "execute", "pass", "abstain", "warn", "fail"):
        assert tone in theme.TONE_STYLES

    config = tomllib.loads(
        (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    assert config["theme"]["base"] == "dark"
    assert config["theme"]["primaryColor"] == "#67E3D0"
    assert config["theme"]["backgroundColor"] == "#0A0F14"
    assert config["theme"]["secondaryBackgroundColor"] == "#0E151D"
    assert config["theme"]["textColor"] == "#EAF2F5"
    assert "enableCORS" not in config.get("server", {})


def test_04_plotly_dependency_pinned_consistently() -> None:
    import importlib.metadata

    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "plotly==6.5.0" in requirements
    assert '"plotly==6.5.0"' in pyproject
    assert '"slm_toolgate.ui.pages"' in pyproject
    assert importlib.metadata.version("plotly") == "6.5.0"


# ---------------------------------------------------------------------------
# Components and feature inspector
# ---------------------------------------------------------------------------
def test_05_layout_components_escape_untrusted_html() -> None:
    from slm_toolgate.ui.components import layout

    danger = '<script>alert("x")</script>'
    badge_html = layout.badge(danger, "fail")
    assert "<script>" not in badge_html
    assert "&lt;script&gt;" in badge_html
    assert "tg-pill" in badge_html

    chip_html = layout.chip("safe", "execute")
    assert "tg-chip-execute" in chip_html
    assert "tg-chip-neutral" in layout.chip("safe", "not-a-tone")

    card = layout.metric_card_html("Label", danger, "helper", "info")
    assert "<script>" not in card
    assert "tg-metric" in card and "--tg-accent:#80A7FF" in card
    grid = layout.metric_grid_html(
        [("A", "1", "h", "info"), ("B", "2", "h", "execute"), ("C", "3", "h", "warn")]
    )
    assert grid.count('class="tg-metric"') == 3

    table = layout.html_table(
        ["Name", "Value", "Code"],
        [[danger, "1", "x=y"]],
        numeric_columns=[1],
        monospace_columns=[2],
    )
    assert "<script>" not in table
    assert "&lt;script&gt;" in table
    assert 'class="num"' in table and 'class="mono"' in table

    trusted = layout.html_table(["Status"], [[{"html": layout.badge("OK", "pass")}]])
    assert "tg-pill" in trusted


def test_06_feature_inspector_groups_cover_exact_18_configured_features() -> None:
    from gate.gate_config import FEATURE_NAMES
    from slm_toolgate.config import load_features_config
    from slm_toolgate.ui.components import features

    features_config = load_features_config()
    names = [item["name"] for item in features_config["features"]]
    assert len(names) == 18
    assert tuple(names) == tuple(FEATURE_NAMES)
    features.validate_feature_groups(names)
    grouped_names = [name for group in features.FEATURE_GROUPS for name in group["features"]]
    assert len(grouped_names) == 18
    assert set(grouped_names) == set(names)
    assert all(group["features"] for group in features.FEATURE_GROUPS)

    vector = {name: 1.5 for name in names}
    vector["schema_complexity"] = None
    vector["argument_count_ratio"] = None
    vector["query_tool_cosine"] = None
    groups = features.grouped_feature_rows(features_config, vector)
    flat_rows = [row for group in groups for row in group["rows"]]
    assert len(flat_rows) == 18
    assert sum(row["is_missing"] for row in flat_rows) == 3
    assert all(row["approved_missing"] for row in flat_rows if row["is_missing"])
    html = features.feature_inspector_html(groups)
    for name in names:
        assert name in html
    assert html.count("NaN · imputed") == 3
    # Must be emitted as compact single-line HTML so Streamlit Markdown never
    # renders the inspector as an indented code block.
    assert html.startswith('<div class="tg-feature-group">')
    assert "\n" not in html and html.count("<table") == len(features.FEATURE_GROUPS)

    with pytest.raises(ValueError, match="configured Configuration C schema"):
        features.grouped_feature_rows(features_config, dict(reversed(list(vector.items()))))

    schema_rows = features.feature_schema_table(features_config)
    assert len(schema_rows) == 18
    assert sum("Yes" in row["Approved missing"] for row in schema_rows) == 3


def test_07_result_components_render_decision_threshold_and_escape() -> None:
    from slm_toolgate.ui.components import result

    outcome = SimpleNamespace(
        record_id='rec<script>',
        decision="ABSTAIN",
        raw_probability=0.586894,
        calibrated_probability=0.34691238768081273,
        lambda_value=0.17501723653727247,
        alpha=0.05,
        policy="group_crc_alpha_0.05",
        inference_duration_ms=1.234,
        integrity_ok=True,
        probabilities_match=True,
        decision_matches=True,
    )
    panel = result.decision_panel_html(outcome)
    assert "ABSTAIN" in panel
    assert "&lt;script&gt;" in panel
    assert "0.346912" in panel and "0.175017" in panel
    assert "Integrity verified" in panel
    gauge = result.probability_gauge_html(outcome)
    assert "frozen λ = 0.1750" in gauge
    assert "calibrated p_fail = 0.346912" in gauge
    assert result.decision_tone("EXECUTE") == "execute"
    assert result.decision_tone("ABSTAIN") == "abstain"


# ---------------------------------------------------------------------------
# Analytics and visualizations
# ---------------------------------------------------------------------------
@requires_artifacts
def test_08_analytics_transforms_and_shared_dark_plotly_theme() -> None:
    from slm_toolgate.analytics import metrics, visualizations as viz
    from slm_toolgate.services import evaluation_service as ev
    from slm_toolgate.ui import cache

    findings = cache.cached_key_findings()
    primary = cache.cached_primary_policy_metrics()
    baseline = cache.cached_all_execute_metrics()
    avoidance = metrics.baseline_failure_avoidance(primary, baseline)
    assert avoidance["failures_avoided"] == 124
    assert avoidance["executed_failures"] == 24
    assert avoidance["baseline_failures"] == 148
    assert abs(avoidance["reduction_fraction"] - 124 / 148) < 1e-12
    assert metrics.finite_or_none(float("nan")) is None
    assert metrics.finite_or_none(0.5) == 0.5

    risk_frame = metrics.risk_coverage_frame(cache.cached_crc_comparison())
    assert set(risk_frame["policy_id"]) >= {"group_crc_alpha_0.05", "all_execute_baseline"}
    assert risk_frame["is_primary"].sum() == 1
    risk_fig = viz.risk_coverage_figure(risk_frame)
    assert risk_fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert risk_fig.layout.plot_bgcolor == "#0E151D"
    assert len(risk_fig.data) >= 2
    assert risk_fig.layout.margin.t >= 60
    assert viz.PALETTE["bg"] == "#0A0F14"

    decision_fig = viz.decision_distribution_figure(primary, baseline)
    for index in range(2):
        total = sum(trace.x[index] for trace in decision_fig.data)
        assert total == 608

    split_fig = viz.split_distribution_figure(cache.cached_split_summary())
    assert len(split_fig.data) == 2
    assert list(split_fig.data[0].x) == ["train", "calibration", "locked test"]

    category = metrics.category_failure_frame(cache.cached_category_summary(), ["java", "simple"])
    assert set(category["category_short"]) == {"java", "simple"}
    cat_fig = viz.category_failure_figure(category)
    assert set(cat_fig.data[0].y) == {"java", "simple"}
    assert cat_fig.layout.font.color == viz.PALETTE["secondary"]

    exec_fig = viz.category_execution_figure(
        metrics.category_execution_frame(cache.cached_category_diagnostics())
    )
    assert len(exec_fig.data[0].y) >= 8

    model_frame = metrics.model_comparison_frame(cache.cached_model_comparison())
    assert model_frame["selected"].sum() >= 1
    model_fig = viz.model_comparison_figure(model_frame)
    assert len(model_fig.data) >= 3

    cal_fig = viz.calibration_comparison_figure(
        metrics.calibration_comparison_frame(cache.cached_calibration_comparison())
    )
    assert len(cal_fig.data) >= 4

    cohort = cache.cached_cohort()
    hist_fig = viz.feature_histogram_figure(cohort, "prompt_token_len")
    assert len(hist_fig.data) == 2
    decile_frame = metrics.feature_decile_frame(cohort, "prompt_token_len")
    assert 1 <= len(decile_frame) <= 10
    decile_fig = viz.feature_decile_figure(decile_frame, "prompt_token_len")
    assert decile_fig.layout.height == 290


@requires_artifacts
def test_09_cache_wrappers_return_frozen_shapes_and_strip_ui_preset_labels() -> None:
    from slm_toolgate.ui import cache

    assert len(cache.cached_locked_test_ids()) == 608
    categories = cache.cached_locked_test_categories()
    assert categories["java_10"] == "java"
    presets = cache.cached_presets()
    assert {item["id"] for item in presets} == {
        "java_10",
        "java_14",
        "live_multiple_226-100-0",
    }
    assert all("y_loss" not in preset for preset in presets)
    assert all(preset["verified"] for preset in presets)
    assert cache.cached_dataset_overview()["rows"] == 2431
    assert len(cache.cached_feature_missingness()) == 3
    assert cache.cached_figure_bytes("model_comparison") is not None
    assert cache.cached_figure_bytes("does_not_exist") is None
    assert cache.cached_crc_config()["policy"]["id"] == "group_crc_alpha_0.05"
    assert cache.cached_config_consistency()["feature_count"] == 18
    deps = cache.cached_dependency_status()
    assert any(item["name"] == "plotly" and item["available"] for item in deps)


def test_10_state_reveal_requires_inference_bundle_via_apptest() -> None:
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys
sys.path.insert(0, r"{SRC}")
import streamlit as st
from slm_toolgate.ui import state

state.ensure_session_state()
state.set_page("Risk Assessment")
no_bundle = state.reveal_current_outcome("java_10")
st.write("NO_BUNDLE " + str(no_bundle is None))
st.write("PAGE " + str(state.current_page()))
st.write("HAS_REVEALED " + str("revealed_outcome" in st.session_state))
state.select_preset("java_14")
st.write("SELECTED " + str(st.session_state["selected_record_id"]))
st.write("AFTER_PRESET_NO_REVEALED " + str("revealed_outcome" not in st.session_state))
"""
    app = AppTest.from_string(script).run()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = "\n".join(str(item.value) for item in app.markdown)
    assert "NO_BUNDLE True" in text
    assert "PAGE Risk Assessment" in text
    assert "HAS_REVEALED False" in text
    assert "SELECTED java_14" in text
    assert "AFTER_PRESET_NO_REVEALED True" in text


def test_11_config_features_and_errors_for_invalid_inputs() -> None:
    from slm_toolgate.config import validate_config_consistency
    from slm_toolgate.data import get_public_record, reveal_ground_truth

    result = validate_config_consistency()
    assert result["consistent"] is True
    assert result["feature_count"] == 18
    assert result["policy_id"] == "group_crc_alpha_0.05"
    assert abs(result["lambda"] - 0.17501723653727247) < 1e-15
    if not ARTIFACTS_PRESENT:
        return
    with pytest.raises(ValueError, match="not in the locked test split"):
        get_public_record("not_a_real_record")
    with pytest.raises(ValueError, match="not in the locked test split"):
        reveal_ground_truth("not_a_real_record")
    with pytest.raises(KeyError):
        from slm_toolgate.data import get_feature_vector

        get_feature_vector("not_a_real_record")


def test_12_documentation_reports_and_screenshots_cover_redesign() -> None:
    from slm_toolgate.ui import navigation

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    system_guide = (ROOT / "docs" / "03_SYSTEM_GUIDE.md").read_text(encoding="utf-8")
    user_guide = (ROOT / "docs" / "02_TOOLGUARD_USER_GUIDE.md").read_text(encoding="utf-8")
    for page in navigation.PAGES:
        assert page in readme
        assert page in user_guide
    assert "streamlit run app.py" in readme
    assert "```mermaid" in system_guide or "```mermaid" in readme
    assert "src/slm_toolgate/ui/pages" in system_guide or "ui/pages" in system_guide
    assert "src/slm_toolgate/services" in system_guide or "services/" in system_guide
    for path in (
        "reports/UI_AND_ARCHITECTURE_AUDIT.md",
        "reports/UI_REDESIGN_AND_QA.md",
        "reports/RESTRUCTURING_CHANGELOG.md",
        "reports/FINAL_REDESIGN_EXECUTION_REPORT.md",
    ):
        assert (ROOT / path).exists(), path
    audit = (ROOT / "reports" / "UI_AND_ARCHITECTURE_AUDIT.md").read_text(encoding="utf-8")
    assert "19" in audit
    changelog = (ROOT / "reports" / "RESTRUCTURING_CHANGELOG.md").read_text(encoding="utf-8")
    assert "Redesign" in changelog or "redesign" in changelog
    screenshots_dir = ROOT / "docs" / "screenshots"
    assert screenshots_dir.is_dir()
    pngs = list(screenshots_dir.glob("*.png"))
    assert len(pngs) >= 7, "Expected visual QA screenshots for all destinations"
