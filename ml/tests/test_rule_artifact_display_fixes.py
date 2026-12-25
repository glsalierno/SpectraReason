"""Regression tests for rule, artifact-detection, and report-display fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from lib.spectrum import load_processed_spectrum
from ml.ftir_artifacts import detect_spectral_artifacts
from ml.ftir_evidence import build_local_hover_context, extract_spectral_evidence
from ml.ftir_guardrails import apply_v3_guardrails
from ml.ftir_ml_refinement import _map_ml_label_to_rule
from ml.ftir_pipeline import _consensus_agreement, run_evidence_first_pipeline
from ml.ftir_report_sections import ml_refinement_html
from ml.ftir_rules import assign_functional_groups_from_evidence
from reports.front_consensus import build_consensus_interpretation_text
from reports.front_facing_report import front_page_header
from reports.structural_fg_svm_kronecker_report import _merged_ml_by_label

REPO_ROOT = Path(__file__).resolve().parents[2]
HEPTYL_ACETATE_JDX = REPO_ROOT / "ml" / "tests" / "fixtures" / "n_heptyl_acetate_112_06_1_gas.jdx"
EXAMPLES_DIR = REPO_ROOT / "examples" / "spectra"


def _synthetic_gaussian_spectrum(
    peaks: list[tuple[float, float, float]],
    *,
    wn_min: float = 450.0,
    wn_max: float = 4000.0,
    step: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    wn = np.arange(wn_min, wn_max + 0.1, step, dtype=float)
    y = np.zeros_like(wn)
    for center, height, sigma in peaks:
        y += float(height) * np.exp(-0.5 * ((wn - float(center)) / float(sigma)) ** 2)
    ymax = float(np.max(y))
    if ymax > 0:
        y = y / ymax
    return wn, y


def test_nist_n_heptyl_acetate_ester_is_clear_winner() -> None:
    """End-to-end regression on public NIST n-Heptyl acetate (CAS 112-06-1, gas)."""
    assert HEPTYL_ACETATE_JDX.is_file()
    ps = load_processed_spectrum(HEPTYL_ACETATE_JDX)
    md = {"state": "gas", "title": "Acetic acid, heptyl ester", "cas": "112-06-1"}
    pipe = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md=md,
        ml_mode="both",
        ml_backend="onnx",
        fusion_mode="annotate",
        guardrails_mode="v3",
        spectrum_path=str(HEPTYL_ACETATE_JDX),
        spectrum_is_processed=True,
    )

    # 1. No false moisture or fingerprint crowding flags on clean aliphatic ester
    flags = (pipe["evidence"].get("artifacts") or {}).get("flags") or {}
    assert not flags.get("water_vapor_or_moisture_like")
    assert not flags.get("fingerprint_crowding")

    # 2. Ester is the clear rule winner above distractors
    assigns = pipe["rule_assignments"]["assignments"]
    ester_score = float(assigns["ester"]["score"])
    assert ester_score >= 0.70
    for distractor in ("carboxylic_acid", "aldehyde", "urethane", "alkene", "aryl_ether", "aromatic"):
        assert ester_score > float(assigns.get(distractor, {}).get("score", 0.0)) + 0.35

    # 3. Consensus agreement recognizes rule + ML agreement for ester (not conflict)
    cons_ester = pipe["consensus"]["per_label"]["ester"]
    assert cons_ester["agreement_status"] == "rule_and_ml_agree"

    # 4. Merged ML map preserves each specific head's own probability (no ester -> ether leak)
    ml_map = _merged_ml_by_label(pipe)
    assert ml_map["ester"] > 0.99
    assert ml_map["ether"] < 0.05
    assert ml_map["carboxylic_acid"] < 0.05
    assert ml_map["aryl_ether"] < 0.05
    assert ml_map["aldehyde"] < 0.05
    assert ml_map["urethane"] < 0.05
    assert ml_map["aromatic"] < 0.05
    assert "carboxylic_acid_OH" not in ml_map

    # 5. Hover at sharp aliphatic C-H peaks never shows carboxylic_acid_OH
    for ch_wn in (2938.0, 2874.0):
        ctx = build_local_hover_context(
            ch_wn,
            0.5,
            pipe["evidence"]["peaks"],
            rule_assignments=pipe["rule_assignments"],
            ml_assignments=ml_map,
            evidence=pipe["evidence"],
        )
        labels = [str(b.get("label", "")) for b in ctx.get("matching_bands") or []]
        assert "carboxylic_acid_OH" not in labels
        assert "carboxylic_acid_OH" not in str(ctx.get("hover_text", ""))

    # 6. Front consensus summary reflects ester, not the hardcoded hydroxy/aromatic fallback
    summary = build_consensus_interpretation_text(pipe, ml_enabled=True)
    assert "ester" in summary.lower()
    assert "hydroxy- and C–O-containing aromatic/heteroaromatic chemistry" not in summary


def test_moisture_flag_measured_only_above_3150_cm1() -> None:
    """Sharp 2850-2965 cm-1 C-H must not trigger moisture; broad >3150 cm-1 O-H must."""
    wn_ch, y_ch = _synthetic_gaussian_spectrum([(2930.0, 1.0, 18.0), (2865.0, 0.5, 16.0), (1755.0, 0.7, 12.0)])
    ev_ch = extract_spectral_evidence(wn_ch, y_ch)
    art_ch = detect_spectral_artifacts(wn_ch, y_ch, ev_ch)
    assert not art_ch["flags"]["water_vapor_or_moisture_like"]

    wn_oh, y_oh = _synthetic_gaussian_spectrum([(3400.0, 1.0, 95.0), (1720.0, 0.5, 14.0)])
    ev_oh = extract_spectral_evidence(wn_oh, y_oh)
    art_oh = detect_spectral_artifacts(wn_oh, y_oh, ev_oh)
    assert art_oh["flags"]["water_vapor_or_moisture_like"]


def test_fingerprint_crowding_ignores_single_dominant_ester_co_band() -> None:
    """Single dominant ester C-O (~1240 cm-1) is not crowding; dense multi-peak fingerprint is."""
    wn_clean, y_clean = _synthetic_gaussian_spectrum([(1760.0, 0.65, 12.0), (1240.0, 1.0, 16.0)])
    ev_clean = extract_spectral_evidence(wn_clean, y_clean)
    art_clean = detect_spectral_artifacts(wn_clean, y_clean, ev_clean)
    assert not art_clean["flags"]["fingerprint_crowding"]

    wn_dense, y_dense = _synthetic_gaussian_spectrum(
        [
            (1260.0, 1.0, 22.0),
            (1180.0, 0.85, 24.0),
            (1085.0, 0.80, 24.0),
            (1010.0, 0.65, 22.0),
        ]
    )
    ev_dense = extract_spectral_evidence(wn_dense, y_dense)
    art_dense = detect_spectral_artifacts(wn_dense, y_dense, ev_dense)
    assert art_dense["flags"]["fingerprint_crowding"]


def test_artifact_limited_preserves_relative_rule_score_ordering() -> None:
    """artifact_limited downgrades confidence to tentative without flattening distinct scores to 0.48."""
    assignments: dict[str, Any] = {
        "ester": {"score": 0.90, "supporting_band_ids": ["ester_co", "ester_co_o"], "caution_flags": []},
        "ketone": {"score": 0.72, "supporting_band_ids": ["ketone_co"], "caution_flags": []},
        "aromatic": {"score": 0.56, "supporting_band_ids": ["aromatic_cc"], "caution_flags": []},
    }
    evidence = {
        "band_matches": [
            {"band_id": "ester_co", "matched": True, "support_score": 0.85},
            {"band_id": "ester_co_o", "matched": True, "support_score": 0.95},
            {"band_id": "ketone_co", "matched": True, "support_score": 0.70},
            {"band_id": "aromatic_cc", "matched": True, "support_score": 0.55},
        ],
        "peaks": [],
        "ratios": {},
        "artifacts": {"flags": {"fingerprint_crowding": True}, "cautions": [], "summary": "fingerprint_crowding"},
    }
    apply_v3_guardrails(assignments, evidence)
    assert assignments["ester"]["confidence_class"] == "tentative"
    assert assignments["ester"]["evidence_completeness"] == "artifact_limited"
    assert assignments["ester"]["score"] > assignments["ketone"]["score"] > assignments["aromatic"]["score"]
    assert len({assignments["ester"]["score"], assignments["ketone"]["score"], assignments["aromatic"]["score"]}) == 3


def test_ml_label_mapping_and_backend_aware_report_copy() -> None:
    """ether must not map to aryl_ether, and ONNX student reports must not emit stale SVM copy."""
    assert _map_ml_label_to_rule("ether") == ["ether"]
    assert _map_ml_label_to_rule("aromatic") == ["aromatic"]

    ml_block_onnx = {
        "ml_score_display": "calibrated student ONNX probability",
        "per_label": {
            "ester": {
                "rule_score": 0.83,
                "ml_probability": 0.998,
                "ml_score_label": "calibrated student ONNX probability",
                "final_score": 0.83,
                "agreement_status": "rule_and_ml_agree",
            }
        },
    }
    html_onnx = ml_refinement_html(ml_block_onnx, title="Specific ML")
    assert "calibrated student ONNX probability" in html_onnx
    assert "calibrated SVM probability" not in html_onnx

    ml_block_svm = {
        "ml_score_display": "calibrated SVM probability",
        "per_label": {
            "ester": {
                "rule_score": 0.83,
                "ml_probability": 0.91,
                "ml_score_label": "calibrated SVM probability",
                "final_score": 0.83,
                "agreement_status": "rule_and_ml_agree",
            }
        },
    }
    html_svm = ml_refinement_html(ml_block_svm, title="Specific ML")
    assert "calibrated SVM probability" in html_svm

    _, sub_onnx = front_page_header(n_spectra=1, audience="front", ml_backend="onnx")
    _, sub_svm = front_page_header(n_spectra=1, audience="front", ml_backend="svm")
    _, sub_generic = front_page_header(n_spectra=1, audience="front")
    assert "student ONNX" in sub_onnx and "SVM" not in sub_onnx
    assert "calibrated SVM" in sub_svm
    assert "calibrated ML" in sub_generic and "SVM" not in sub_generic


def test_carbonyl_and_aromatic_rule_specificity() -> None:
    """Aldehyde needs Fermi C-H, urethane needs N-H, and weak 1466 cm-1 CH2 bend is not aromatic."""
    wn, y = _synthetic_gaussian_spectrum(
        [(2935.0, 0.55, 16.0), (1762.0, 0.65, 10.0), (1466.0, 0.085, 12.0), (1240.0, 1.0, 15.0)]
    )
    ev = extract_spectral_evidence(wn, y, md={"state": "gas"})
    res = assign_functional_groups_from_evidence(ev, config={"guardrails_mode": "v3"})
    assigns = res["assignments"]
    assert assigns["ester"]["score"] >= 0.70
    assert assigns["aldehyde"]["score"] < 0.25
    assert assigns["urethane"]["score"] < 0.25
    assert assigns["aromatic"]["score"] < 0.15


def test_threshold_based_consensus_agreement_and_tentative_leader_summary() -> None:
    """Agreement uses head thresholds (not |rule - prob| <= 0.15) and summary surfaces tentative leader."""
    assert _consensus_agreement(0.48, 0.998, ml_threshold=0.50) == "rule_and_ml_agree"
    assert _consensus_agreement(0.10, 0.90, ml_threshold=0.50) == "ml_only_warning"
    assert _consensus_agreement(0.70, 0.05, ml_threshold=0.50) == "rule_only"
    assert _consensus_agreement(0.20, 0.20, ml_threshold=0.50) == "insufficient_evidence"

    # Mock pipeline where ester is a paired-evidence tentative leader (no Supported row)
    mock_pipe = {
        "evidence": {"artifacts": {"flags": {}}, "band_matches": []},
        "rule_assignments": {
            "assignments": {
                "ester": {
                    "score": 0.54,
                    "confidence_class": "tentative",
                    "evidence_completeness": "complete",
                    "required_evidence_fraction": 1.0,
                    "supporting_band_ids": ["ester_co", "ester_co_o"],
                    "ontology_category": "specific_fg",
                }
            }
        },
        "consensus": {"top_labels": [("ester", {"final_score": 0.54})]},
    }
    txt = build_consensus_interpretation_text(mock_pipe, ml_enabled=True)
    assert "tentative ester" in txt.lower()
    assert "hydroxy- and C–O-containing aromatic/heteroaromatic chemistry" not in txt


def test_all_bundled_nist_examples_no_regressions() -> None:
    """All 11 bundled NIST examples run cleanly with ONNX student and preserve aromatic calls."""
    jdx_files = sorted(EXAMPLES_DIR.glob("*.jdx"))
    assert len(jdx_files) == 11
    for p in jdx_files:
        ps = load_processed_spectrum(p)
        pipe = run_evidence_first_pipeline(
            ps.wn,
            ps.y,
            ml_mode="both",
            ml_backend="onnx",
            fusion_mode="annotate",
            guardrails_mode="v3",
            spectrum_path=str(p),
            spectrum_is_processed=True,
        )
        txt = build_consensus_interpretation_text(pipe, ml_enabled=True)
        assert txt.strip()
        assert "hydroxy- and C–O-containing aromatic/heteroaromatic chemistry" not in txt
        if "Biphenyl" in p.name:
            assert pipe["rule_assignments"]["assignments"]["aromatic"]["score"] >= 0.55
            assert "aromatic" in txt.lower()
        if "Benzoic acid" in p.name:
            assert pipe["rule_assignments"]["assignments"]["aromatic"]["score"] >= 0.45
        if "Catechol" in p.name:
            assert pipe["rule_assignments"]["assignments"]["aromatic"]["score"] >= 0.45
