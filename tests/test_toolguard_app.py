"""Streamlit ToolGuard AppTest checks for navigation, label hiding, and presets."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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
pytestmark = pytest.mark.skipif(
    not ARTIFACTS_PRESENT,
    reason="Authorized local frozen benchmark/model/result artifacts are not present; "
    "the ToolGuard app requires them.",
)

PAGES = [
    "Overview",
    "Live Playground",
    "Risk Assessment",
    "Model Performance",
    "Dataset Explorer",
    "Methodology",
    "Research Experiments",
    "System Diagnostics",
]

PRESET_LABELS = {
    "Load EXECUTE · java_10": "java_10",
    "Load ABSTAIN · java_14": "java_14",
    "Load ABSTAIN · live_multiple_226-100-0": "live_multiple_226-100-0",
}


def _new_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    app.run()
    return app


def _page_text(app) -> str:
    parts = []
    for collection_name in (
        "markdown",
        "subheader",
        "header",
        "caption",
        "info",
        "warning",
        "success",
        "error",
    ):
        for item in getattr(app, collection_name, []):
            value = getattr(item, "value", None)
            if value is not None:
                parts.append(str(value))
    return "\n".join(parts)


def _nav_to(app, page: str) -> None:
    from slm_toolgate.ui.navigation import PAGE_KEYS

    key = f"nav_{PAGE_KEYS[page]}"
    matches = [button for button in app.sidebar.button if button.key == key]
    assert len(matches) == 1, page
    matches[0].click().run()
    assert len(app.exception) == 0, (page, [str(e.value) for e in app.exception])


def _button(app, label: str):
    matches = [button for button in app.button if button.label == label]
    assert len(matches) == 1, (label, [button.label for button in app.button])
    return matches[0]


def test_01_all_eight_pages_render_without_exception_and_have_new_names() -> None:
    app = _new_app()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    assert [button.label for button in app.sidebar.button] == PAGES
    assert len(app.radio) == 0
    title_by_page = {
        "Overview": "ToolGuard",
        "Live Playground": "Live Playground",
        "Risk Assessment": "Risk Assessment",
        "Model Performance": "Model Performance",
        "Dataset Explorer": "Dataset Explorer",
        "Methodology": "Methodology",
        "Research Experiments": "Research Experiments",
        "System Diagnostics": "System Diagnostics",
    }
    for page in PAGES:
        _nav_to(app, page)
        text = _page_text(app)
        assert f'class="tg-page-title">{title_by_page[page]}</div>' in text
        # The active page is stored in session state after navigation.
        assert app.session_state["current_page"] == page


def test_02_risk_page_hides_ground_truth_before_inference() -> None:
    app = _new_app()
    _nav_to(app, "Risk Assessment")
    assert len(app.exception) == 0
    assert app.selectbox[0].value == "java_10"
    page_text = _page_text(app)
    assert "Ground truth hidden until inference" in page_text
    assert "Ground truth is hidden." in page_text
    assert "Recorded outcome — revealed after inference" not in page_text
    assert "FAILURE (y_loss = 1)" not in page_text
    assert "SUCCESS (y_loss = 0)" not in page_text
    assert "Historical call failed" not in page_text
    assert "Historical call succeeded" not in page_text
    # Pre-inference session state holds no inference or revealed outcome.
    assert "inference_bundle" not in app.session_state
    assert "revealed_outcome" not in app.session_state
    assert len(app.success) == 0


def test_03_verified_presets_run_real_inference_and_require_explicit_reveal() -> None:
    app = _new_app()
    _nav_to(app, "Risk Assessment")
    expected_calibrated = {
        "java_10": 0.06722746388277805,
        "java_14": 0.34691238768081273,
        "live_multiple_226-100-0": 0.3219537521253929,
    }
    expected_decisions = {
        "java_10": "EXECUTE",
        "java_14": "ABSTAIN",
        "live_multiple_226-100-0": "ABSTAIN",
    }
    expected_labels = {
        "java_10": "SUCCESS (y_loss = 0)",
        "java_14": "FAILURE (y_loss = 1)",
        "live_multiple_226-100-0": "FAILURE (y_loss = 1)",
    }
    for label, record_id in PRESET_LABELS.items():
        _button(app, label).click().run()
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        assert app.selectbox[0].value == record_id
        # Selecting a record clears prior inference, revealed outcome, and label.
        assert "inference_bundle" not in app.session_state
        assert "revealed_outcome" not in app.session_state
        assert "Recorded outcome — revealed after inference" not in _page_text(app)
        assert expected_labels[record_id] not in _page_text(app)

        _button(app, "RUN RISK ASSESSMENT").click().run()
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        text = _page_text(app)
        assert expected_decisions[record_id] in text
        assert f"{expected_calibrated[record_id]:.6f}" in text
        assert "0.175017" in text
        assert "Fresh inference vs frozen Phase 4 prediction" in text
        # Inference is recorded, but ground truth is NOT fetched or stored yet.
        assert "inference_bundle" in app.session_state
        assert "revealed_outcome" not in app.session_state
        assert "Recorded outcome — revealed after inference" not in text
        assert expected_labels[record_id] not in text
        assert "Historical call failed" not in text
        assert "Historical call succeeded" not in text

        # Explicit reveal action is required to obtain and show the label.
        _button(app, "REVEAL RECORDED OUTCOME").click().run()
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        revealed_text = _page_text(app)
        assert "revealed_outcome" in app.session_state
        assert "Recorded outcome — revealed after inference" in revealed_text
        assert expected_labels[record_id] in revealed_text
        assert not [b for b in app.button if b.label == "REVEAL RECORDED OUTCOME"]


def test_04_switching_records_clears_inference_and_rehides_label() -> None:
    app = _new_app()
    _nav_to(app, "Risk Assessment")
    _button(app, "RUN RISK ASSESSMENT").click().run()
    assert len(app.exception) == 0
    _button(app, "REVEAL RECORDED OUTCOME").click().run()
    assert len(app.exception) == 0
    assert "Recorded outcome — revealed after inference" in _page_text(app)
    assert "revealed_outcome" in app.session_state

    # Change the selectbox to another record: inference and reveal must clear.
    app.selectbox[0].set_value("java_14").run()
    assert len(app.exception) == 0
    assert app.selectbox[0].value == "java_14"
    text = _page_text(app)
    assert "inference_bundle" not in app.session_state
    assert "revealed_outcome" not in app.session_state
    assert "Recorded outcome — revealed after inference" not in text
    assert "Ground truth is hidden." in text
    assert "FAILURE (y_loss = 1)" not in text


def test_05_risk_page_supports_execute_and_abstain_and_missing_feature_preset() -> None:
    app = _new_app()
    _nav_to(app, "Risk Assessment")
    # EXECUTE preset java_10
    _button(app, "Load EXECUTE · java_10").click().run()
    _button(app, "RUN RISK ASSESSMENT").click().run()
    assert len(app.exception) == 0
    text = _page_text(app)
    assert ">EXECUTE<" in text or "EXECUTE" in text
    assert "0.150114" in text and "0.067227" in text

    # Missing-feature ABSTAIN preset: all 3 approved fields handled.
    _button(app, "Load ABSTAIN · live_multiple_226-100-0").click().run()
    _button(app, "RUN RISK ASSESSMENT").click().run()
    assert len(app.exception) == 0
    text = _page_text(app)
    assert "ABSTAIN" in text
    assert "0.321954" in text
    assert "schema_complexity" in text
    assert "argument_count_ratio" in text
    assert "query_tool_cosine" in text
    assert "NaN · imputed" in text
    assert "Recorded outcome — revealed after inference" not in text


def test_06_system_diagnostics_runs_real_full_608_verification() -> None:
    app = _new_app()
    _nav_to(app, "System Diagnostics")
    assert len(app.exception) == 0
    text = _page_text(app)
    assert "Frozen artifact integrity checks" in text
    assert "Dependency availability" in text
    assert "Key frozen artifact hashes" in text
    assert "Not yet executed in this session" in text
    _button(app, "VERIFY COMPLETE LOCKED TEST").click().run(timeout=180)
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    text = _page_text(app)
    assert "All 608 records reproduced frozen Phase 4 decisions" in text
    verification = app.session_state["all_608_verification"]
    assert verification["ok"] is True
    assert verification["n_records"] == 608
    assert verification["n_decision_mismatches"] == 0
    assert verification["n_probability_mismatches"] == 0
