"""Opt-in label disabling and nitro report suppression."""

from __future__ import annotations

import numpy as np

from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_pipeline import run_evidence_first_pipeline
from ml.ftir_rules import assign_functional_groups_from_evidence
from ml.report_suppression import apply_nitro_suppression, nitro_reporting_suppressed


def _spectrum(peaks: list[tuple[float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    wn = np.arange(450.0, 4000.1, 2.0, dtype=float)
    y = np.zeros_like(wn)
    for center, height, sigma in peaks:
        y += float(height) * np.exp(-0.5 * ((wn - float(center)) / float(sigma)) ** 2)
    ymax = float(np.max(y))
    if ymax > 0:
        y = y / ymax
    return wn, y


_NITRO = [
    (1530.0, 1.0, 10.0),
    (1350.0, 0.85, 10.0),
    (1600.0, 0.35, 8.0),
    (700.0, 0.4, 10.0),
]


def test_default_config_does_not_suppress_nitro() -> None:
    assert nitro_reporting_suppressed(None) is False
    assert nitro_reporting_suppressed({}) is False
    wn, y = _spectrum(_NITRO)
    evidence = extract_spectral_evidence(wn, y, config={"ontology": "v4"})
    assignments = assign_functional_groups_from_evidence(
        evidence, config={"guardrails_mode": "v3", "ontology": "v4"}
    )["assignments"]
    assert "nitro" in assignments


def test_disabled_labels_skips_named_label() -> None:
    wn, y = _spectrum(_NITRO)
    evidence = extract_spectral_evidence(wn, y, config={"ontology": "v4"})
    assignments = assign_functional_groups_from_evidence(
        evidence,
        config={
            "guardrails_mode": "v3",
            "ontology": "v4",
            "disabled_labels": ["aromatic"],
        },
    )["assignments"]
    assert "aromatic" not in assignments
    assert "nitro" in assignments


def test_suppress_nitro_reporting_removes_nitro_from_pipeline() -> None:
    wn, y = _spectrum(_NITRO)
    default = run_evidence_first_pipeline(
        wn,
        y,
        md={"state": "condensed"},
        ml_mode="none",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
    )
    assert "nitro" in default["rule_assignments"]["assignments"]
    assert not default.get("suppress_nitro_reporting")

    suppressed = run_evidence_first_pipeline(
        wn,
        y,
        md={"state": "condensed"},
        ml_mode="none",
        guardrails_mode="v3",
        rules_config={"ontology": "v4", "suppress_nitro_reporting": True},
    )
    assert "nitro" not in suppressed["rule_assignments"]["assignments"]
    assert suppressed["suppress_nitro_reporting"] is True
    band_ids = {str(match.get("band_id")) for match in suppressed["evidence"]["band_matches"]}
    assert "nitro_asym" not in band_ids
    assert "nitro_sym" not in band_ids


def test_apply_nitro_suppression_scrubs_prose() -> None:
    pipeline = {
        "evidence": {
            "band_matches": [
                {"band_id": "nitro_asym", "label": "nitro asymmetric"},
                {"band_id": "amide_co", "label": "amide I"},
            ]
        },
        "rule_assignments": {
            "assignments": {
                "nitro": {"score": 0.8},
                "amide": {
                    "score": 0.4,
                    "caution_flags": ["nitro overlap"],
                    "evidence": ["amide I"],
                    "notes": ["nitro mimic"],
                },
            },
            "ambiguity_labels": [{"title": "nitro vs N-oxide"}, {"title": "amide overlap"}],
        },
        "consensus": {
            "per_label": {"nitro": {}, "amide": {}},
            "top_labels": [("nitro", {}), ("amide", {})],
        },
        "ml_refinement": {"basic": {"per_label": {"nitro": {}, "amide": {}}}},
    }
    apply_nitro_suppression(pipeline)
    assert "nitro" not in pipeline["rule_assignments"]["assignments"]
    assert pipeline["rule_assignments"]["assignments"]["amide"]["caution_flags"] == []
    assert pipeline["consensus"]["top_labels"] == [("amide", {})]
