"""Streamlit ToolGuard AppTest checks for all pages, label hiding, and presets."""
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
    "System Overview",
    "Live Risk Assessment",
    "Model Performance",
    "Dataset Explorer",
    "How the System Works",
    "Research Experiments",
    "System Information",
]

PRESET_LABELS = {
    "Verified EXECUTE example (java_10)": "java_10",
    "Verified ABSTAIN / failure example (java_14)": "java_14",
    "Additional ABSTAIN example (live_multiple_226-100-0)": "live_multiple_226-100-0",
}


def _new_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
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


def _markdown_text(app) -> str:
    return _page_text(app)


def test_01_all_seven_pages_render_without_exception() -> None:
    app = _new_app()
    assert len(app.exception) == 0, [str(e.value) for e in app.exception]
    assert list(app.radio[0].options) == PAGES
    for page in PAGES:
        app.radio[0].set_value(page).run()
        assert len(app.exception) == 0, (page, [str(e.value) for e in app.exception])
        assert app.radio[0].value == page


def test_02_live_page_hides_ground_truth_before_inference() -> None:
    app = _new_app()
    app.radio[0].set_value("Live Risk Assessment").run()
    assert len(app.exception) == 0
    assert app.selectbox[0].value == "java_10"
    page_text = _markdown_text(app)
    assert "Ground truth hidden until inference" in page_text
    assert "Ground truth is hidden" in page_text
    # The revealed outcome section must not appear before inference.
    assert "Recorded outcome — revealed after inference" not in page_text
    assert "FAILURE (y_loss = 1)" not in page_text
    assert "SUCCESS (y_loss = 0)" not in page_text
    assert len(app.success) == 0


def test_03_verified_presets_run_real_inference_and_reveal_outcomes() -> None:
    app = _new_app()
    app.radio[0].set_value("Live Risk Assessment").run()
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
        preset_button = [b for b in app.button if b.label == label]
        assert len(preset_button) == 1, label
        preset_button[0].click().run()
        assert len(app.exception) == 0
        assert app.selectbox[0].value == record_id
        # Selecting a record clears prior inference and hides its label.
        assert "Recorded outcome — revealed after inference" not in _markdown_text(app)

        run_button = [b for b in app.button if "Run fresh inference" in b.label]
        assert len(run_button) == 1
        run_button[0].click().run()
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        assert len(app.success) >= 1
        text = _markdown_text(app)
        assert expected_decisions[record_id] in text
        assert f"{expected_calibrated[record_id]:.6f}" in text
        assert "0.175017" in text
        assert "Recorded outcome — revealed after inference" in text
        assert expected_labels[record_id] in text


def test_04_switching_records_clears_inference_and_rehides_label() -> None:
    app = _new_app()
    app.radio[0].set_value("Live Risk Assessment").run()
    run_button = [b for b in app.button if "Run fresh inference" in b.label][0]
    run_button.click().run()
    assert len(app.exception) == 0
    assert "Recorded outcome — revealed after inference" in _markdown_text(app)

    # Change the selectbox to another record: inference bundle must clear.
    app.selectbox[0].set_value("java_14").run()
    assert len(app.exception) == 0
    assert app.selectbox[0].value == "java_14"
    text = _markdown_text(app)
    assert "Recorded outcome — revealed after inference" not in text
    assert "Ground truth is hidden" in text


def test_05_system_info_manifest_and_full_608_button() -> None:
    app = _new_app()
    app.radio[0].set_value("System Information").run()
    assert len(app.exception) == 0
    text = _markdown_text(app)
    assert "Frozen artifact integrity checks" in text
    verify_button = [b for b in app.button if "Run 608-row fresh inference verification" in b.label]
    if verify_button:
        verify_button[0].click().run(timeout=90)
        assert len(app.exception) == 0, [str(e.value) for e in app.exception]
        assert any("Verified 608 records" in item.value for item in app.success)
