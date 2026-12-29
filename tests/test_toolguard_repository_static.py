"""Static ToolGuard/config/documentation/repository tests (no frozen data required)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def test_01_configs_load_and_match_frozen_gate_constants() -> None:
    from slm_toolgate.config import (
        load_all_configs,
        load_crc_config,
        load_features_config,
        load_model_config,
        load_project_config,
        validate_config_consistency,
    )

    configs = load_all_configs()
    assert set(configs) == {"project", "model", "features", "crc"}
    project = load_project_config()
    assert project["project"]["app_name"] == "ToolGuard"
    assert len(load_features_config()["features"]) == 18
    assert len(load_model_config()["model"]) > 0
    assert load_crc_config()["policy"]["id"] == "group_crc_alpha_0.05"

    result = validate_config_consistency()
    assert result["consistent"] is True
    assert result["feature_count"] == 18
    assert result["policy_id"] == "group_crc_alpha_0.05"
    assert result["alpha"] == 0.05
    assert abs(result["lambda"] - 0.17501723653727247) < 1e-15


def test_02_feature_config_matches_gate_feature_names_and_approved_missing() -> None:
    from gate.gate_config import APPROVED_MISSING_FEATURES, FEATURE_NAMES
    from slm_toolgate.config import load_features_config

    features = load_features_config()["features"]
    assert tuple(item["name"] for item in features) == tuple(FEATURE_NAMES)
    approved = {
        item["name"]
        for item in features
        if bool(item.get("approved_structural_missing", False))
    }
    assert approved == set(APPROVED_MISSING_FEATURES)
    assert len(approved) == 3


def test_03_repository_required_structure() -> None:
    from repo_checks import check_required_structure

    result = check_required_structure(ROOT)
    assert result["ok"], result["detail"]


def test_04_no_forbidden_node_or_web_framework_stack() -> None:
    from repo_checks import check_no_forbidden_frameworks

    result = check_no_forbidden_frameworks(ROOT)
    assert result["ok"], result["detail"]


def test_05_documentation_relative_links_are_valid() -> None:
    from repo_checks import check_docs_links

    result = check_docs_links(ROOT)
    assert result["ok"], result["detail"]


def test_06_no_local_secrets_or_env_files() -> None:
    from repo_checks import check_no_secrets

    result = check_no_secrets(ROOT)
    assert result["ok"], result["detail"]


def test_07_preserved_eda_pdf_is_six_pages_readable_and_matches_text_export() -> None:
    pdf = ROOT / "docs" / "references" / "EDA_Original_Report.pdf"
    extracted = ROOT / "docs" / "references" / "EDA_Extracted_Text.txt"
    assert pdf.exists() and pdf.stat().st_size > 100_000
    assert extracted.exists() and extracted.stat().st_size > 3_000
    text = extracted.read_text(encoding="utf-8")
    assert "PAGE 1" in text and "PAGE 6" in text
    try:
        import fitz  # PyMuPDF optional
    except Exception:
        pytest.skip("PyMuPDF not installed; PDF page count not re-read (text export checked)")
    with fitz.open(str(pdf)) as document:
        assert document.page_count == 6
        page_text = "\n".join(page.get_text() for page in document)
    assert len(page_text.strip()) > 3_000


def test_08_notebooks_are_valid_json_and_have_no_stored_errors() -> None:
    import nbformat

    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) >= 2
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        assert len(notebook.cells) >= 4
        for cell in notebook.cells:
            if cell.cell_type == "code":
                errors = [
                    output
                    for output in cell.get("outputs", [])
                    if output.get("output_type") == "error"
                ]
                assert not errors, f"{path.name} contains stored error outputs"


def test_09_key_documentation_mentions_required_limitations_and_policy() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    data_card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    presentation = (ROOT / "docs" / "06_PRESENTATION_GUIDE.md").read_text(
        encoding="utf-8"
    )
    assert "streamlit run app.py" in readme
    assert "does **not** generate new Qwen responses" in readme
    assert "does **not** execute external tools" in readme
    assert "0.17501723653727247" in readme
    assert "not cleared for public redistribution" in data_card
    assert "MIT" in data_card
    for number in range(1, 13):
        assert f"## {number}." in presentation


def test_10_app_source_delegates_to_existing_risk_gate_boundary() -> None:
    app_text = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "run_fresh_inference" in app_text
    assert "reveal_ground_truth" in app_text
    # The app must not load/refit model or calibrator joblib artifacts directly.
    assert ".joblib" not in app_text
    import slm_toolgate.model as model_module

    source = Path(model_module.__file__).read_text(encoding="utf-8")
    assert "RiskGate.from_artifacts()" in source
    assert "gate.evaluate(feature_vector)" in source
