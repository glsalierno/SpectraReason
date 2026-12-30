"""Front-report wording regressions on the bundled NIST example spectra."""

from __future__ import annotations

import html
import re
from pathlib import Path

import joblib
import pytest

from lib.spectrum import load_processed_spectrum
from ml.ftir_pipeline import run_evidence_first_pipeline
from reports.front_consensus import build_consensus_interpretation_text
from reports.front_facing_report import build_front_key_evidence_table_html

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "spectra"
BUNDLED = ROOT / "data" / "training" / "bundled" / "v4_production"


def _front_text(name: str) -> tuple[str, str]:
    fam = joblib.load(BUNDLED / "struct_fg_family_v4_ontology_latest.joblib")
    spec = joblib.load(BUNDLED / "struct_fg_specific_v4_ontology_latest.joblib")
    path = EXAMPLES / name
    ps = load_processed_spectrum(path)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": path.stem},
        ml_mode="both",
        fusion_mode="annotate",
        basic_model=fam,
        subtle_model=spec,
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=path,
    )
    summary = build_consensus_interpretation_text(res, ml_enabled=True)
    table = build_front_key_evidence_table_html(res)
    table_text = html.unescape(re.sub(r"<[^>]+>", " | ", table))
    return summary, table_text


def _headline(summary: str) -> str:
    m = re.search(r"most consistent with ([^.]+)\.", summary)
    return m.group(1).lower() if m else ""


def test_catechol_front_report_does_not_claim_nitrogen_from_ring_modes() -> None:
    summary, table = _front_text("Catechol-120-80-9-IR.jdx")
    assert "nitrogen" not in _headline(summary)
    assert "nitrogen-containing" not in table.lower()
    assert "no₂ asymmetric" not in table.lower()
    head = _headline(summary)
    assert "hydroxy-containing" in head and "aromatic system" in head


def test_benzoic_acid_front_report_leads_with_carbonyl_not_alkene_or_amide() -> None:
    summary, table = _front_text("Benzoic acid - 65-85-0-IR.jdx")
    head = _headline(summary)
    # Default variant B may promote a tentative acid call. The headline then
    # leads with carboxylic acid rather than the carbonyl family.
    assert head.startswith("carbonyl-containing") or head.startswith("carboxylic acid"), head
    assert "alkene" not in head and "unsaturation" not in head
    assert "amide i" not in table.lower()
    assert "carboxylic acid" in summary.lower()
    assert "nitrogen" not in head


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.jdx")), ids=lambda p: p.name)
def test_bundled_examples_are_jdx_and_front_reports_avoid_overlap_labels(path: Path) -> None:
    summary, table = _front_text(path.name)
    low_table = table.lower()
    assert "amide i in" not in low_table
    assert "no₂ asymmetric" not in low_table
    assert "amide ii (n–h bend" not in low_table
    assert summary.startswith("This spectrum")


def test_bundled_examples_contain_no_csv_spectra() -> None:
    assert not list(EXAMPLES.glob("*.[cC][sS][vV]"))
    assert len(list(EXAMPLES.glob("*.jdx"))) >= 10


def test_nitrogen_examples_keep_nitrogen_in_front_summary() -> None:
    for name in ("Benzimidazole_51-17-2-IR.jdx", "Benzotriazole_95-14-7-IR.jdx", "DopamineHCl_B6008951-IR.jdx"):
        summary, table = _front_text(name)
        # A promoted phenol or hydroxy call can lead the headline. Nitrogen still
        # has to remain visible in the front summary or the evidence table.
        assert "nitrogen-containing" in summary.lower() or "n-h stretch" in table.lower(), name
        assert "n-h stretch" in table.lower(), name

