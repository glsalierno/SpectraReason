"""CSV ingestion: repeated wavenumbers are averaged so derivatives stay finite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lib.ftir_foundation import (
    average_duplicate_wavenumbers,
    preprocess_spectrum,
    read_csv_spectrum,
    read_jdx_spectrum,
)
from lib.spectrum import load_processed_spectrum

ROOT = Path(__file__).resolve().parents[2]
CATECHOL = ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx"


def _synthetic_absorbance(wn: np.ndarray) -> np.ndarray:
    y = 0.05 + 0.0 * wn
    for center, height, width in ((3350.0, 0.6, 40.0), (1600.0, 0.5, 8.0), (1500.0, 0.8, 7.0), (1250.0, 1.0, 10.0)):
        y = y + height / (1.0 + ((wn - center) / width) ** 2)
    return y


def _write_csv(path: Path, wn: np.ndarray, y: np.ndarray) -> None:
    lines = ["wavenumber_cm1,absorbance"] + [f"{w:.4f},{v:.6f}" for w, v in zip(wn, y)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sharpness_values(path: Path) -> tuple[np.ndarray, list[float]]:
    from ml.ftir_evidence import extract_spectral_evidence

    ps = load_processed_spectrum(path)
    ev = extract_spectral_evidence(ps.wn, ps.y, config={"ontology": "v4"})
    sharp = [float(p["quality_sharpness"]) for p in ev.get("peaks") or [] if p.get("quality_sharpness") is not None]
    return ps.wn, sharp


def test_duplicate_wavenumbers_are_averaged_and_strictly_monotonic(tmp_path: Path) -> None:
    wn = np.arange(1800.0, 999.0, -1.0)  # descending export order
    y = _synthetic_absorbance(wn)
    dup_wn = np.repeat(wn, 3)
    offsets = np.tile(np.array([-0.03, 0.0, 0.03]), wn.size)
    dup_y = np.repeat(y, 3) + offsets
    path = tmp_path / "duplicated.csv"
    _write_csv(path, dup_wn, dup_y)

    x, v = read_csv_spectrum(path)
    assert x.size == wn.size
    assert np.all(np.diff(x) > 0), "x-values must be strictly increasing and unique"
    assert len(np.unique(x)) == x.size
    order = np.argsort(wn)
    np.testing.assert_allclose(x, wn[order])
    np.testing.assert_allclose(v, y[order], atol=1e-6)


def test_peak_sharpness_finite_and_matches_deduplicated_spectrum(tmp_path: Path) -> None:
    wn = np.arange(400.0, 4000.0, 1.0)
    y = _synthetic_absorbance(wn)
    clean = tmp_path / "clean.csv"
    _write_csv(clean, wn, y)
    dup = tmp_path / "duplicated.csv"
    _write_csv(dup, np.repeat(wn, 4), np.repeat(y, 4))

    wn_clean, sharp_clean = _sharpness_values(clean)
    wn_dup, sharp_dup = _sharpness_values(dup)
    assert sharp_clean, "expected picked peaks on the synthetic spectrum"
    assert np.all(np.isfinite(wn_dup))
    assert np.all(np.diff(wn_dup) > 0)
    assert sharp_dup and all(np.isfinite(s) for s in sharp_dup)
    assert max(sharp_dup) < 1.0
    np.testing.assert_allclose(wn_dup, wn_clean)
    np.testing.assert_allclose(sharp_dup, sharp_clean, atol=1e-9)

    second_derivative = np.gradient(np.gradient(load_processed_spectrum(dup).y, wn_dup), wn_dup)
    assert np.all(np.isfinite(second_derivative))


def test_non_duplicate_csv_is_unchanged(tmp_path: Path) -> None:
    wn_desc = np.arange(1800.0, 999.0, -2.0)
    y = _synthetic_absorbance(wn_desc)
    path = tmp_path / "plain.csv"
    _write_csv(path, wn_desc, y)
    x, v = read_csv_spectrum(path)
    np.testing.assert_array_equal(x, wn_desc)  # original row order preserved
    np.testing.assert_allclose(v, y, atol=1e-6)

    x2, v2 = average_duplicate_wavenumbers(wn_desc, y)
    assert x2 is not None and np.array_equal(x2, wn_desc)


def test_preprocess_unaffected_for_unique_wavenumbers() -> None:
    wn, y, _ = read_jdx_spectrum(CATECHOL)
    a, b, _ = preprocess_spectrum(wn, y)
    c, d, _ = preprocess_spectrum(*average_duplicate_wavenumbers(wn, y))
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b, d)


@pytest.mark.parametrize("name", ["Indoleacetic acid-87-51-4-IR.jdx", "p-toluiquinone_553-97-9-IR.jdx"])
def test_micrometer_jdx_axis_is_converted_to_wavenumbers(name: str) -> None:
    wn, _y, _u = read_jdx_spectrum(ROOT / "examples" / "spectra" / name)
    assert 500.0 < float(np.min(wn)) < 800.0
    assert 4000.0 < float(np.max(wn)) < 5500.0
