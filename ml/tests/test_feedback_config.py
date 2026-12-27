"""Tests for the optional pre-filled Google Form molecule-feedback button."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ml.feedback_config import (
    DEFAULT_BUTTON_TEXT,
    FeedbackConfig,
    load_feedback_config,
    render_feedback_section,
)
from ml.tests.test_student_onnx_inference import CATECHOL
from lib.spectrum import load_processed_spectrum
from ml.ftir_pipeline import run_evidence_first_pipeline
from reports.structural_fg_svm_kronecker_report import run_batch


FORM = "https://docs.google.com/forms/d/e/TESTFORM/viewform"


def test_unconfigured_feedback_is_disabled(monkeypatch) -> None:
    monkeypatch.delenv("SPECTRAREASON_FEEDBACK_FORM_URL", raising=False)
    monkeypatch.delenv("SPECTRAREASON_FEEDBACK_CONFIG", raising=False)
    cfg = FeedbackConfig(form_url="")
    assert cfg.is_configured is False
    assert cfg.build_prefilled_url(["ester"], "spec") is None
    assert cfg.render_button_html(["ester"], "spec") == ""
    placeholder = FeedbackConfig(form_url="https://docs.google.com/forms/d/e/PLACEHOLDER/viewform")
    assert placeholder.is_configured is False
    assert render_feedback_section({"ml_refinement": {}}, config=placeholder) == ""


def test_prefilled_url_construction_and_escaping() -> None:
    cfg = FeedbackConfig(
        form_url=FORM,
        entry_version="entry.111",
        entry_groups="entry.222",
        entry_spectrum_id="entry.333",
        version="v1.2.0",
    )
    url = cfg.build_prefilled_url(
        functional_groups=["carboxylic_acid", "aromatic", "ester & ketone"],
        spectrum_id="Benzoic acid <run>",
    )
    assert url is not None
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    assert qs["entry.111"] == ["v1.2.0"]
    assert qs["entry.222"] == ["carboxylic acid, aromatic, ester & ketone"]
    assert qs["entry.333"] == ["Benzoic acid <run>"]
    html = cfg.render_button_html(["ester"], "spec&1")
    assert DEFAULT_BUTTON_TEXT in html
    assert "target=\"_blank\"" in html
    assert "spec&amp;1" in html or "spec%261" in html
    assert "<run>" not in html


def test_load_feedback_config_from_json(tmp_path: Path) -> None:
    path = tmp_path / "feedback.json"
    path.write_text(
        '{"form_url":"%s","entry_version":"entry.1","entry_groups":"entry.2","version":"v1.2.0"}' % FORM,
        encoding="utf-8",
    )
    cfg = load_feedback_config(config_path=path)
    assert cfg.is_configured
    url = cfg.build_prefilled_url(["phenol"])
    assert url is not None
    assert "entry.1=v1.2.0" in url
    assert "phenol" in url


def test_report_omits_feedback_button_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SPECTRAREASON_FEEDBACK_FORM_URL", raising=False)
    out = tmp_path / "REPORT.html"
    rp, _batch = run_batch(
        input_paths=[CATECHOL],
        model_path=None,
        basic_model_path=None,
        subtle_model_path=None,
        out_path=out,
        page_title="Feedback smoke",
        subtitle="unconfigured",
        max_peaks=12,
        hover_top_fg=4,
        ml_mode="both",
        ml_backend="onnx",
        rules_config={"ontology": "v4"},
        feedback_config=FeedbackConfig(form_url=""),
    )
    html = rp.read_text(encoding="utf-8")
    assert DEFAULT_BUTTON_TEXT not in html
    assert 'class="feedback-btn"' not in html
    assert "docs.google.com/forms" not in html


def test_report_includes_prefilled_feedback_button_when_configured(tmp_path: Path) -> None:
    out = tmp_path / "REPORT.html"
    cfg = FeedbackConfig(
        form_url=FORM,
        entry_version="entry.111",
        entry_groups="entry.222",
        version="v1.2.0",
    )
    rp, batch = run_batch(
        input_paths=[CATECHOL],
        model_path=None,
        basic_model_path=None,
        subtle_model_path=None,
        out_path=out,
        page_title="Feedback smoke",
        subtitle="configured",
        max_peaks=12,
        hover_top_fg=4,
        ml_mode="both",
        ml_backend="onnx",
        rules_config={"ontology": "v4"},
        feedback_config=cfg,
    )
    html = rp.read_text(encoding="utf-8")
    assert DEFAULT_BUTTON_TEXT in html
    assert "entry.111=v1.2.0" in html
    assert "docs.google.com/forms" in html
    pipeline = batch[0]["pipeline"]
    section = render_feedback_section(pipeline, config=cfg, spectrum_name="Catechol")
    assert "entry.222=" in section
