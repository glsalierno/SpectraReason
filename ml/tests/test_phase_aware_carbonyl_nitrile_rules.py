"""Phase-aware carboxylic acid, aldehyde, and nitrile rule regressions."""

from __future__ import annotations

import numpy as np

from ml.ftir_evidence import extract_spectral_evidence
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


def test_gas_acid_monomer_carbonyl_and_free_oh() -> None:
    assigns = _assign(
        [(1790.0, 1.0, 10.0), (3580.0, 0.35, 8.0), (1280.0, 0.25, 12.0)],
        state="gas",
    )
    assert _supported(assigns["carboxylic_acid"])
    assert not _supported(assigns["ketone"])
    assert not _supported(assigns["ester"])


def test_condensed_acid_dimer_needs_pairing_not_ketone_co_alone() -> None:
    acid = _assign(
        [(1705.0, 1.0, 10.0), (1285.0, 0.55, 12.0), (930.0, 0.22, 10.0), (3000.0, 0.35, 40.0)],
        state="liquid",
    )
    ketone = _assign(
        [(1715.0, 1.0, 10.0), (1220.0, 0.45, 12.0), (1360.0, 0.30, 10.0)],
        state="liquid",
    )
    assert _supported(acid["carboxylic_acid"])
    assert not _supported(ketone["carboxylic_acid"])


def test_aldehyde_requires_fermi_doublet_and_rejects_ketone() -> None:
    aldehyde = _assign(
        [(1728.0, 1.0, 10.0), (2725.0, 0.22, 8.0), (2820.0, 0.20, 8.0)],
        state="gas",
    )
    ketone = _assign(
        [(1718.0, 1.0, 10.0), (1360.0, 0.25, 10.0)],
        state="gas",
    )
    assert _supported(aldehyde["aldehyde"])
    assert not _supported(ketone["aldehyde"])


def test_nitrile_sharp_band_not_alkyne_or_isocyanate() -> None:
    nitrile = _assign([(2235.0, 0.85, 4.0), (1450.0, 0.20, 10.0)], state="liquid")
    alkyne = _assign([(2235.0, 0.70, 4.0), (3305.0, 0.55, 6.0)], state="liquid")
    isocyanate = _assign([(2274.0, 0.90, 8.0)], state="gas")
    assert _supported(nitrile["nitrile"])
    assert not _supported(alkyne["nitrile"])
    assert not _supported(isocyanate["nitrile"])


def test_condensed_ketone_without_acid_oop_is_not_carboxylic_acid() -> None:
    assigns = _assign(
        [(1712.0, 1.0, 10.0), (2920.0, 0.45, 18.0), (1460.0, 0.30, 12.0)],
        state="liquid",
    )
    assert not _supported(assigns["carboxylic_acid"])


def test_gas_nitrile_with_moderate_sharpness_is_supported() -> None:
    assigns = _assign([(2234.0, 0.22, 6.0), (1450.0, 0.15, 10.0)], state="gas")
    assert _supported(assigns["nitrile"])


def test_aldehyde_amide_ester_and_acid_demote_ketone() -> None:
    aldehyde = _assign(
        [(1728.0, 1.0, 10.0), (2725.0, 0.22, 8.0), (2820.0, 0.20, 8.0)],
        state="gas",
    )
    amide = _assign(
        [(1710.0, 1.0, 10.0), (3430.0, 0.20, 12.0), (1550.0, 0.35, 10.0)],
        state="gas",
    )
    ester = _assign(
        [(1742.0, 1.0, 10.0), (1240.0, 0.80, 12.0), (1045.0, 0.40, 12.0)],
        state="gas",
    )
    acid = _assign(
        [(1705.0, 1.0, 10.0), (1285.0, 0.55, 12.0), (930.0, 0.22, 10.0), (3000.0, 0.35, 40.0)],
        state="liquid",
    )
    assert _supported(aldehyde["aldehyde"])
    assert _supported(amide["amide"])
    assert _supported(ester["ester"])
    assert _supported(acid["carboxylic_acid"])
    # Ketone calls are no longer withdrawn for carbonyl overlap. That withdrawal
    # dropped ketone recall below v1.3.0.
    assert _supported(aldehyde["ketone"])
    assert _supported(amide["ketone"])
    assert _supported(ester["ketone"])
    assert _supported(acid["ketone"])


def test_nitro_band_does_not_demote_aryl_ketone() -> None:
    assigns = _assign(
        [(1690.0, 0.90, 10.0), (1546.0, 1.0, 10.0), (1348.0, 0.70, 10.0), (1254.0, 0.40, 12.0)],
        state="gas",
    )
    assert _supported(assigns["ketone"])
    assert _supported(assigns["nitro"])


def test_condensed_aldehyde_weak_fermi_doublet() -> None:
    weak = _assign(
        [(1711.0, 1.0, 10.0), (2731.0, 0.08, 6.0), (2810.0, 0.07, 6.0)],
        state="liquid",
    )
    assert not _supported(weak["aldehyde"])
    strong = _assign(
        [(1711.0, 1.0, 10.0), (2731.0, 0.22, 6.0), (2820.0, 0.20, 6.0)],
        state="liquid",
    )
    assert _supported(strong["aldehyde"])
    # A condensed aldehyde call no longer demotes ketone by itself.


def test_low_carbonyl_diketone_is_not_condensed_acid() -> None:
    assigns = _assign(
        [(1684.0, 1.0, 10.0), (1208.0, 0.70, 12.0), (932.0, 0.10, 10.0)],
        state="liquid",
    )
    assert not _supported(assigns["carboxylic_acid"])
    assert _supported(assigns["ketone"])


def test_anhydride_pair_is_not_carboxylic_acid() -> None:
    assigns = _assign(
        [(1820.0, 0.85, 10.0), (1755.0, 1.0, 10.0), (1280.0, 0.40, 12.0), (930.0, 0.15, 10.0)],
        state="liquid",
    )
    assert not _supported(assigns["carboxylic_acid"])
