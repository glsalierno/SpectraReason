"""Model-gated confidence tiers, including the very-strong floor."""

from __future__ import annotations

from pathlib import Path

from ml.ftir_confidence import is_supported_confidence
from ml.ftir_kd_gate import (
    apply_kd_confidence_gate,
    evaluate_spectrum_kd_gate,
    label_to_kd_head,
    labels_without_kd_head,
)
from ml.ftir_rule_config import (
    KD_GATE_DEMOTION_MAX,
    KD_GATE_STRONG_MIN,
    KD_GATE_TENTATIVE_MIN,
    KD_GATE_VERY_STRONG_MIN,
    resolve_kd_gate_variant,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "n_methylacetamide_79_16_3_gas.jdx"


def _ent(confidence: str, *, bands: list[str] | None = None, score: float = 0.4) -> dict:
    return {
        "confidence_class": confidence,
        "score": score,
        "supporting_band_ids": list(bands or []),
        "caution_flags": [],
    }


def test_thresholds_live_in_rule_config(monkeypatch) -> None:
    monkeypatch.delenv("SPECTRAREASON_KD_GATE", raising=False)
    assert KD_GATE_TENTATIVE_MIN == 0.66
    assert KD_GATE_STRONG_MIN == 0.85
    assert KD_GATE_VERY_STRONG_MIN == 0.95
    assert KD_GATE_DEMOTION_MAX == 0.05
    assert resolve_kd_gate_variant("A") == "A"
    assert resolve_kd_gate_variant("B") == "B"
    assert resolve_kd_gate_variant(None) == "B"
    assert resolve_kd_gate_variant("none") == "none"
    assert resolve_kd_gate_variant("off") == "none"


def test_variant_a_promotes_only_with_key_bands() -> None:
    assignments = {
        "amide": _ent("overlap_limited", bands=["amide_co"]),
        "ketone": _ent("not_supported", bands=[], score=0.0),
    }
    apply_kd_confidence_gate(assignments, {"amide": 0.90, "ketone": 0.99}, variant="A")
    assert assignments["amide"]["confidence_class"] == "strong"
    assert assignments["amide"]["tier_source"] == "model_promoted"
    assert assignments["ketone"]["confidence_class"] == "not_supported"
    assert assignments["ketone"]["tier_source"] == "rule"


def test_very_strong_requires_key_bands_and_probability() -> None:
    assignments = {"amide": _ent("overlap_limited", bands=["amide_co"])}
    apply_kd_confidence_gate(assignments, {"amide": 0.95}, variant="A")
    assert assignments["amide"]["confidence_class"] == "very_strong"
    assert assignments["amide"]["tier_source"] == "model_promoted"
    assert is_supported_confidence(assignments["amide"]["confidence_class"])


def test_rule_strong_stays_strong_unless_probability_reaches_very_strong() -> None:
    kept = {"amide": _ent("strong", bands=["amide_co"], score=0.9)}
    apply_kd_confidence_gate(kept, {"amide": 0.90}, variant="A")
    assert kept["amide"]["confidence_class"] == "strong"
    assert kept["amide"]["tier_source"] == "rule"

    raised = {"amide": _ent("strong", bands=["amide_co"], score=0.9)}
    apply_kd_confidence_gate(raised, {"amide": 0.96}, variant="A")
    assert raised["amide"]["confidence_class"] == "very_strong"
    assert raised["amide"]["tier_source"] == "model_promoted"


def test_variant_b_demotes_tentative_only() -> None:
    assignments = {
        "aromatic": _ent("tentative", bands=["aromatic_cc"], score=0.32),
        "amide": _ent("supported", bands=["amide_co"], score=0.7),
        "ketone": _ent("strong", bands=["ketone_co"], score=0.9),
    }
    apply_kd_confidence_gate(
        assignments,
        {"aromatic": 0.01, "amide": 0.01, "ketone": 0.01},
        variant="B",
    )
    assert assignments["aromatic"]["confidence_class"] == "band_match_only"
    assert assignments["aromatic"]["tier_source"] == "model_demoted"
    assert assignments["amide"]["confidence_class"] == "supported"
    assert assignments["ketone"]["confidence_class"] == "strong"


def test_hard_exclusion_is_not_promoted() -> None:
    assignments = {
        "amide": {
            **_ent("overlap_limited", bands=["amide_co"]),
            "hard_exclusion": True,
            "human_readable_summary": "High carbonyl without amide II or aliphatic C–H is not called amide.",
        }
    }
    apply_kd_confidence_gate(assignments, {"amide": 0.99}, variant="A")
    assert assignments["amide"]["confidence_class"] == "overlap_limited"
    assert assignments["amide"]["tier_source"] == "rule"


def test_supported_call_promotes_to_strong_or_very_strong() -> None:
    strong = {"amide": _ent("supported", bands=["amide_co"], score=0.7)}
    apply_kd_confidence_gate(strong, {"amide": 0.90}, variant="B")
    assert strong["amide"]["confidence_class"] == "strong"
    assert strong["amide"]["tier_source"] == "model_promoted"

    very = {"amide": _ent("supported", bands=["amide_co"], score=0.7)}
    apply_kd_confidence_gate(very, {"amide": 0.97}, variant="B")
    assert very["amide"]["confidence_class"] == "very_strong"
    assert very["amide"]["tier_source"] == "model_promoted"


def test_not_supported_and_local_possible_are_never_promoted() -> None:
    assignments = {
        "amide": _ent("not_supported", bands=["amide_co"], score=0.2),
        "ketone": _ent("local_possible", bands=["ketone_co"], score=0.2),
        "ester": _ent("band_match_only", bands=["ester_co"], score=0.2),
    }
    apply_kd_confidence_gate(
        assignments,
        {"amide": 0.99, "ketone": 0.99, "ester": 0.99},
        variant="B",
    )
    assert assignments["amide"]["confidence_class"] == "not_supported"
    assert assignments["ketone"]["confidence_class"] == "local_possible"
    assert assignments["ester"]["confidence_class"] == "band_match_only"
    assert assignments["amide"]["tier_source"] == "rule"
    assert assignments["ketone"]["tier_source"] == "rule"


def test_none_disables_the_gate() -> None:
    assignments = {"amide": _ent("overlap_limited", bands=["amide_co"])}
    apply_kd_confidence_gate(assignments, {"amide": 0.99}, variant="none")
    assert assignments["amide"]["confidence_class"] == "overlap_limited"
    assert assignments["amide"]["tier_source"] == "rule"


def test_default_pipeline_runs_variant_b(monkeypatch) -> None:
    from lib.spectrum import load_processed_spectrum
    from ml.ftir_pipeline import run_evidence_first_pipeline

    monkeypatch.delenv("SPECTRAREASON_KD_GATE", raising=False)
    spectrum = load_processed_spectrum(FIXTURE)
    result = run_evidence_first_pipeline(
        spectrum.wn,
        spectrum.y,
        md={"state": "gas"},
        ml_mode="both",
        ml_backend="onnx",
        student_heads=66,
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=FIXTURE,
        spectrum_is_processed=True,
    )
    assert result["kd_gate_variant"] == "B"
    amide = result["rule_assignments"]["assignments"]["amide"]
    aromatic = result["rule_assignments"]["assignments"]["aromatic"]
    assert amide["confidence_class"] == "very_strong"
    assert amide["tier_source"] == "model_promoted"
    assert aromatic["confidence_class"] == "band_match_only"
    assert aromatic["tier_source"] == "model_demoted"

    disabled = run_evidence_first_pipeline(
        spectrum.wn,
        spectrum.y,
        md={"state": "gas"},
        ml_mode="both",
        ml_backend="onnx",
        student_heads=66,
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=FIXTURE,
        spectrum_is_processed=True,
        kd_gate_variant="none",
    )
    assert disabled["kd_gate_variant"] == "none"
    assert disabled["rule_assignments"]["assignments"]["amide"]["confidence_class"] == "overlap_limited"


def test_labels_without_a_head_are_not_gated() -> None:
    assert "amide" in label_to_kd_head()
    assert "carbonyl_region" in labels_without_kd_head()
    assignments = {"carbonyl_region": _ent("tentative", bands=["ketone_co"])}
    apply_kd_confidence_gate(assignments, {"carbonyl_containing": 0.99}, variant="B")
    assert assignments["carbonyl_region"]["confidence_class"] == "tentative"
    assert assignments["carbonyl_region"]["tier_source"] == "rule"


def test_n_methylacetamide_amide_is_promoted_and_aromatic_drops_under_b() -> None:
    for variant in ("A", "B"):
        result = evaluate_spectrum_kd_gate(FIXTURE, variant=variant, state="gas")
        before = result["rule_calls_before_gating"]["amide"]
        gated = result["gated_calls"]["amide"]
        assert before["confidence_class"] == "overlap_limited"
        assert result["kd_probabilities"]["amide"] >= 0.95
        assert gated["confidence_class"] in {"tentative", "strong", "very_strong"}
        assert gated["confidence_class"] == "very_strong"
        assert gated["tier_source"] == "model_promoted"
    variant_a = evaluate_spectrum_kd_gate(FIXTURE, variant="A", state="gas")
    variant_b = evaluate_spectrum_kd_gate(FIXTURE, variant="B", state="gas")
    assert variant_a["rule_calls_before_gating"]["aromatic"]["confidence_class"] == "tentative"
    assert variant_a["gated_calls"]["aromatic"]["confidence_class"] == "tentative"
    assert variant_b["gated_calls"]["aromatic"]["confidence_class"] == "band_match_only"
    assert variant_b["gated_calls"]["aromatic"]["tier_source"] == "model_demoted"
