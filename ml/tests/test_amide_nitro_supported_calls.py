"""Amide and nitro supported-call regressions for gas-phase and overlap cases."""

from __future__ import annotations

import numpy as np

from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_guardrails import promote_tertiary_amide_with_ml
from ml.ftir_pipeline import run_evidence_first_pipeline
from ml.ftir_rules import assign_functional_groups_from_evidence


def _synthetic_gaussian_spectrum(
    peaks: list[tuple[float, float, float]],
    *,
    wn_min: float = 450.0,
    wn_max: float = 4000.0,
    step: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    wn = np.arange(wn_min, wn_max + 0.1, step, dtype=float)
    y = np.zeros_like(wn)
    for center, height, sigma in peaks:
        y += float(height) * np.exp(-0.5 * ((wn - float(center)) / float(sigma)) ** 2)
    ymax = float(np.max(y))
    if ymax > 0:
        y = y / ymax
    return wn, y


def _assign(peaks: list[tuple[float, float, float]], *, state: str) -> dict:
    wn, y = _synthetic_gaussian_spectrum(peaks)
    ev = extract_spectral_evidence(wn, y, md={"state": state}, config={"ontology": "v4"})
    return assign_functional_groups_from_evidence(
        ev, config={"guardrails_mode": "v3", "ontology": "v4"}
    )["assignments"]


def _supported(entry: dict) -> bool:
    return str(entry.get("confidence_class") or "") in {"supported", "strong"}


def test_gas_acetanilide_like_spectrum_supports_amide_not_nitro() -> None:
    assigns = _assign(
        [
            (1726.0, 0.91, 10.0),
            (1602.0, 0.38, 8.0),
            (1510.0, 1.00, 8.0),
            (3466.0, 0.08, 12.0),
            (3060.0, 0.12, 10.0),
        ],
        state="gas",
    )
    assert _supported(assigns["amide"]), assigns["amide"]
    assert not _supported(assigns["nitro"]), assigns["nitro"]


def test_gas_n_methylacetamide_like_spectrum_supports_amide() -> None:
    assigns = _assign(
        [
            (1722.0, 1.00, 10.0),
            (1490.0, 0.55, 8.0),
            (3486.0, 0.08, 12.0),
        ],
        state="gas",
    )
    assert _supported(assigns["amide"]), assigns["amide"]
    assert not _supported(assigns["nitro"]), assigns["nitro"]


def test_nitrobenzene_like_spectrum_supports_nitro() -> None:
    assigns = _assign(
        [
            (1546.0, 1.00, 8.0),
            (1354.0, 0.81, 8.0),
            (1610.0, 0.13, 8.0),
            (3086.0, 0.10, 10.0),
        ],
        state="gas",
    )
    assert _supported(assigns["nitro"]), assigns["nitro"]
    assert not _supported(assigns["amide"]), assigns["amide"]


def test_nitroaniline_like_spectrum_is_not_called_amide() -> None:
    assigns = _assign(
        [
            (1522.0, 1.00, 8.0),
            (1346.0, 0.72, 8.0),
            (1626.0, 0.80, 8.0),
            (3410.0, 0.20, 12.0),
            (3526.0, 0.16, 12.0),
        ],
        state="gas",
    )
    assert not _supported(assigns["amide"]), assigns["amide"]
    assert _supported(assigns["nitro"]), assigns["nitro"]


def test_anilide_like_spectrum_is_not_called_nitro() -> None:
    assigns = _assign(
        [
            (1658.0, 1.00, 10.0),
            (1558.0, 0.65, 8.0),
            (3278.0, 0.67, 14.0),
            (1600.0, 0.90, 8.0),
            (1322.0, 0.82, 8.0),
        ],
        state="condensed",
    )
    assert _supported(assigns["amide"]), assigns["amide"]
    assert not _supported(assigns["nitro"]), assigns["nitro"]


def test_tertiary_amide_path_stays_tentative_until_ml_agrees() -> None:
    assigns = _assign(
        [
            (1682.0, 1.00, 10.0),
            (1422.0, 0.40, 8.0),
            (1460.0, 0.12, 8.0),
        ],
        state="gas",
    )
    assert assigns["amide"].get("tertiary_amide_path") is True
    # Gas tertiary amides have no N–H stretch, so the rule call stays overlap-limited
    # until the calibrated amide head agrees.
    assert assigns["amide"]["confidence_class"] == "overlap_limited"
    promote_tertiary_amide_with_ml(assigns, amide_probability=0.20, amide_threshold=0.49)
    assert assigns["amide"]["confidence_class"] == "overlap_limited"
    promote_tertiary_amide_with_ml(assigns, amide_probability=0.92, amide_threshold=0.49)
    assert _supported(assigns["amide"]), assigns["amide"]


def test_ketone_and_ester_are_not_tertiary_amide_supported() -> None:
    ketone = _assign([(1706.0, 0.96, 10.0), (1446.0, 0.13, 8.0), (3060.0, 0.12, 10.0)], state="gas")
    ester = _assign([(1746.0, 0.90, 10.0), (1240.0, 1.00, 12.0), (1370.0, 0.20, 8.0)], state="gas")
    assert not _supported(ketone["amide"]), ketone["amide"]
    assert not ketone["amide"].get("tertiary_amide_path")
    assert not _supported(ester["amide"]), ester["amide"]
    assert not ester["amide"].get("tertiary_amide_path")


def test_pipeline_gas_phase_flag_enables_amide_supported_call() -> None:
    wn, y = _synthetic_gaussian_spectrum(
        [(1722.0, 1.00, 10.0), (1490.0, 0.55, 8.0), (3486.0, 0.08, 12.0)]
    )
    res = run_evidence_first_pipeline(
        wn,
        y,
        md={"state": "gas"},
        ml_mode="none",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_is_processed=True,
    )
    amide = res["rule_assignments"]["assignments"]["amide"]
    assert _supported(amide), amide
