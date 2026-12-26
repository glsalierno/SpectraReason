"""Offline tests for the 66-head narrator verifier, promotion, retry, and fallback."""

from __future__ import annotations

from ml.narrator_66h import (
    build_messages_66h,
    narrate_66h,
    render_leading_fallback,
    required_leading_groups,
    retry_instruction_66h,
    split_primary,
    verify_narrative_66h,
)
from ml.slm_narrator import is_slm_available, narrate_with_fallback


def _bundle() -> dict:
    return {
        "spectrum_id": "example-ester",
        "phase": {"phase": "condensed", "state": "condensed"},
        "likely_functional_groups": [
            {
                "label": "alkane",
                "calibrated_probability": 0.9912,
                "threshold": 0.590,
                "head_block": "specific",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
            {
                "label": "methyl",
                "calibrated_probability": 0.9720,
                "threshold": 0.560,
                "head_block": "specific",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
            {
                "label": "ester",
                "calibrated_probability": 0.9968,
                "threshold": 0.460,
                "head_block": "specific",
                "rule_confidence_class": "tentative",
                "rule_student_agreement": None,
            },
            {
                "label": "organochlorine",
                "calibrated_probability": 0.8123,
                "threshold": 0.250,
                "head_block": "specific",
                "rule_confidence_class": "tentative",
                "rule_student_agreement": None,
            },
            {
                "label": "carbonyl_containing",
                "calibrated_probability": 0.9401,
                "threshold": 0.530,
                "head_block": "family",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
        ],
        "functional_groups": [
            {
                "label": "ester",
                "confidence_class": "tentative",
                "agreement_status": "ml_only_warning",
                "supporting_peaks_cm1": [1735.0],
                "supporting_band_ids": ["ester_co"],
            },
            {
                "label": "organochlorine",
                "confidence_class": "tentative",
                "agreement_status": "ml_only_warning",
                "supporting_peaks_cm1": [750.0],
                "supporting_band_ids": [],
            },
            {
                "label": "alkane",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [2920.0],
                "supporting_band_ids": [],
            },
            {
                "label": "methyl",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [1375.0],
                "supporting_band_ids": [],
            },
            {
                "label": "carbonyl_containing",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [1735.0],
                "supporting_band_ids": ["ester_co"],
            },
        ],
        "tentative_or_borderline_groups": {"student_borderline": [], "rule_tentative": []},
        "matched_peaks": [
            {"wn_cm1": 1735.0, "rel_height": 1.0},
            {"wn_cm1": 2920.0, "rel_height": 0.6},
            {"wn_cm1": 1375.0, "rel_height": 0.4},
            {"wn_cm1": 750.0, "rel_height": 0.3},
        ],
        "matched_bands": [
            {
                "band_id": "ester_co",
                "label": "ester",
                "matched_peak_wavenumbers_cm1": [1735.0],
                "wn_low_cm1": 1715.0,
                "wn_high_cm1": 1750.0,
            }
        ],
        "artifacts": {"cautions": ["Possible baseline tilt in the fingerprint region."]},
        "measurement": {"mode": "ATR"},
    }


def test_high_confidence_specific_promotion_ranks_ahead_of_alkane_methyl() -> None:
    bundle = _bundle()
    primary, _qualified, _contradicted = split_primary(bundle)
    labels = [g["label"] for g in primary]
    assert labels[0] == "ester"
    assert labels.index("ester") < labels.index("alkane")
    assert labels.index("organochlorine") < labels.index("methyl")
    ester = next(g for g in primary if g["label"] == "ester")
    chloro = next(g for g in primary if g["label"] == "organochlorine")
    assert ester["promoted_high_prob_specific"] is True
    assert chloro["promoted_high_prob_specific"] is True
    req = required_leading_groups(bundle)
    assert req[0] == "ester"
    assert "organochlorine" in req


def test_fallback_leads_with_promoted_specific_and_passes_verifier() -> None:
    bundle = _bundle()
    narrative = render_leading_fallback(bundle)
    summary = narrative["summary"].lower()
    assert summary.startswith("the most likely functional groups")
    assert "ester" in summary
    assert summary.index("ester") < summary.index("alkane")
    ver = verify_narrative_66h(bundle, narrative)
    assert ver["passed"], ver["violations"]
    assert narrative["narrator"] == "deterministic_leading_fallback_66h"


def test_verifier_rejects_status_upgrade_and_ungrounded_probability() -> None:
    bundle = _bundle()
    bad = {
        "summary": (
            "The most likely functional groups are ester (calibrated probability 0.9968) "
            "and organochlorine. Ester is strongly supported."
        ),
        "claims": [
            {
                "fg_label": "ester",
                "status": "strong",
                "cited_wavenumbers_cm1": [1735.0],
                "band_ids": ["ester_co"],
            }
        ],
        "artifact_cautions": ["Possible baseline tilt in the fingerprint region."],
        "confirmatory_next_steps": ["Confirm with NMR."],
    }
    ver = verify_narrative_66h(bundle, bad)
    assert ver["passed"] is False
    types = {v["type"] for v in ver["violations"]}
    assert "status_upgrade" in types

    bad_prob = dict(bad)
    bad_prob["summary"] = (
        "The most likely functional groups are ester (calibrated probability 0.1234) "
        "and organochlorine, with alkane afterward."
    )
    bad_prob["claims"][0]["status"] = "tentative"
    ver2 = verify_narrative_66h(bundle, bad_prob)
    assert ver2["passed"] is False
    assert any(v["type"] == "ungrounded_probability" for v in ver2["violations"])


def test_retry_prompt_preserves_flagged_primary_groups() -> None:
    bundle = _bundle()
    text = retry_instruction_66h(
        bundle,
        [{"check": "status_consistency", "type": "status_upgrade", "value": "ester", "detail": "too high"}],
    )
    assert "do NOT delete any functional group" in text
    assert "ester" in text
    assert "organochlorine" in text
    assert "allowed_claim_status" in text
    msgs = build_messages_66h(bundle, previous_output='{"summary":"bad"}', violations=[{"type": "status_upgrade"}])
    assert msgs[-1]["role"] == "user"
    assert "do NOT delete any functional group" in msgs[-1]["content"]
    assert "ester" in msgs[-1]["content"]


def test_narrate_66h_falls_back_without_model_weights() -> None:
    bundle = _bundle()

    def _bad_generator(messages):
        return (
            '{"summary":"No functional group is present.","claims":[],'
            '"artifact_cautions":[],"confirmatory_next_steps":[]}',
            12,
        )

    out = narrate_66h(bundle, _bad_generator, model_label="offline-stub")
    assert out["fallback_used"] is True
    ver = verify_narrative_66h(bundle, out)
    assert ver["passed"], ver["violations"]
    assert "ester" in out["summary"].lower()

    det = narrate_with_fallback(bundle)
    assert det["fallback_used"] is True
    assert verify_narrative_66h(bundle, det)["passed"]
    # Core path must not require SLM weights.
    assert is_slm_available() in (True, False)
