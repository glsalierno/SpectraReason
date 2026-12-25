"""Artifact checks: no false saturation on normalized spectra, and high-frequency noise detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lib.ftir_foundation import preprocess_spectrum, read_spectrum, to_absorbance
from lib.spectrum import load_processed_spectrum
from ml.ftir_artifacts import (
    HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD,
    detect_spectral_artifacts,
)
from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_evidence_features import evidence_feature_vector, stable_evidence_feature_names
from ml.ftir_pipeline import run_evidence_first_pipeline

ROOT = Path(__file__).resolve().parents[2]
SPECTRA = sorted((ROOT / "examples" / "spectra").glob("*.jdx"))
NOISE_SEED = 13


def _artifacts(wn: np.ndarray, y: np.ndarray) -> dict:
    evidence = extract_spectral_evidence(np.asarray(wn, float), np.asarray(y, float), peaks=None, config={"ontology": "v4"})
    return detect_spectral_artifacts(np.asarray(wn, float), np.asarray(y, float), evidence)


def _flat_top_clip(y: np.ndarray, level: float = 0.9) -> np.ndarray:
    clipped = np.minimum(np.asarray(y, float), level)
    return (clipped - clipped.min()) / (clipped.max() - clipped.min())


def test_bundled_examples_are_nist_jdx() -> None:
    assert len(SPECTRA) >= 10


# --- saturation -----------------------------------------------------------------


@pytest.mark.parametrize("path", SPECTRA, ids=[p.stem for p in SPECTRA])
def test_clean_normalized_examples_do_not_trigger_saturation(path: Path) -> None:
    ps = load_processed_spectrum(path)
    assert float(np.max(ps.y)) == pytest.approx(1.0)
    art = run_evidence_first_pipeline(ps.wn, ps.y)["evidence"]["artifacts"]
    assert art["flags"]["possible_saturation"] is False
    assert "possible_saturation" not in art["summary"]
    assert art["metrics"]["saturation"]["input_scale"] == "minmax_normalized"


@pytest.mark.parametrize("path", SPECTRA, ids=[p.stem for p in SPECTRA])
def test_flat_top_clipped_examples_trigger_saturation(path: Path) -> None:
    ps = load_processed_spectrum(path)
    clipped = _flat_top_clip(ps.y, 0.9)
    art = _artifacts(ps.wn, clipped)
    assert art["flags"]["possible_saturation"] is True
    assert art["metrics"]["saturation"]["flat_top_plateau_points"] >= 3
    assert any("flat_top_plateau" in r for r in art["metrics"]["saturation"]["reasons"])


def test_synthetic_flat_top_peak_triggers_saturation() -> None:
    wn = np.linspace(400.0, 4000.0, 1801)
    peak = np.exp(-0.5 * ((wn - 1700.0) / 25.0) ** 2) + 0.4 * np.exp(-0.5 * ((wn - 1200.0) / 30.0) ** 2)
    sharp = peak / peak.max()
    assert _artifacts(wn, sharp)["flags"]["possible_saturation"] is False
    clipped = _flat_top_clip(peak, 0.8)
    assert _artifacts(wn, clipped)["flags"]["possible_saturation"] is True


def test_raw_saturated_absorbance_triggers_saturation() -> None:
    wn = np.linspace(400.0, 4000.0, 1801)
    raw = 0.05 + 2.6 * np.exp(-0.5 * ((wn - 1700.0) / 25.0) ** 2)
    art = _artifacts(wn, raw)
    assert art["metrics"]["saturation"]["input_scale"] == "raw"
    assert art["flags"]["possible_saturation"] is True
    assert any(r.startswith("raw_absorbance_max") for r in art["metrics"]["saturation"]["reasons"])


def test_raw_clipped_plateau_below_absorbance_limit_triggers_saturation() -> None:
    wn = np.linspace(400.0, 4000.0, 1801)
    raw = 0.05 + 1.5 * np.exp(-0.5 * ((wn - 1700.0) / 40.0) ** 2)
    raw = np.minimum(raw, 1.2)
    assert float(raw.max()) < 2.0
    assert _artifacts(wn, raw)["flags"]["possible_saturation"] is True


def test_raw_absorbance_argument_is_checked_for_normalized_trace() -> None:
    path = ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx"
    ps = load_processed_spectrum(path)
    evidence = extract_spectral_evidence(ps.wn, ps.y, peaks=None, config={"ontology": "v4"})
    clean_raw = 0.02 + 0.5 * ps.y
    assert detect_spectral_artifacts(ps.wn, ps.y, evidence, raw_absorbance=clean_raw)["flags"]["possible_saturation"] is False
    saturated_raw = 0.02 + 2.5 * ps.y
    art = detect_spectral_artifacts(ps.wn, ps.y, evidence, raw_absorbance=saturated_raw)
    assert art["flags"]["possible_saturation"] is True


# --- high-frequency noise -------------------------------------------------------


@pytest.mark.parametrize("path", SPECTRA, ids=[p.stem for p in SPECTRA])
def test_clean_examples_do_not_trigger_high_frequency_noise(path: Path) -> None:
    ps = load_processed_spectrum(path)
    art = _artifacts(ps.wn, ps.y)
    assert art["flags"]["high_frequency_noise"] is False
    assert art["metrics"]["high_frequency_noise_sigma"] < HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD


def _noisy_processed(path: Path, snr: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian noise (sigma = peak span / snr) added to the processed trace."""
    ps = load_processed_spectrum(path)
    rng = np.random.default_rng(NOISE_SEED)
    span = float(np.max(ps.y) - np.min(ps.y))
    return ps.wn, ps.y + rng.normal(0.0, span / snr, size=ps.y.shape)


def _noisy_preprocessed(path: Path, snr: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian noise added to raw absorbance before the standard preprocessing."""
    wn_raw, inten, hint = read_spectrum(path)
    ab, _ = to_absorbance(inten, hint)
    rng = np.random.default_rng(NOISE_SEED)
    span = float(np.max(ab) - np.min(ab))
    wn, y, _ = preprocess_spectrum(wn_raw, ab + rng.normal(0.0, span / snr, size=ab.shape), intensity_mode="absorbance")
    return np.asarray(wn, float), np.asarray(y, float)


@pytest.mark.parametrize("snr", [30.0, 25.0, 15.0])
@pytest.mark.parametrize("path", SPECTRA, ids=[p.stem for p in SPECTRA])
def test_noisy_processed_examples_trigger_high_frequency_noise(path: Path, snr: float) -> None:
    wn, y = _noisy_processed(path, snr)
    art = _artifacts(wn, y)
    assert art["flags"]["high_frequency_noise"] is True
    assert art["metrics"]["estimated_snr"] is not None
    assert "high_frequency_noise" in art["summary"]
    assert any("estimated SNR" in c for c in art["cautions"])


@pytest.mark.parametrize("snr", [30.0, 25.0, 15.0])
@pytest.mark.parametrize("path", SPECTRA, ids=[p.stem for p in SPECTRA])
def test_noise_before_preprocessing_triggers_high_frequency_noise(path: Path, snr: float) -> None:
    wn, y = _noisy_preprocessed(path, snr)
    assert _artifacts(wn, y)["flags"]["high_frequency_noise"] is True


def test_noise_score_is_scale_independent() -> None:
    wn, y = _noisy_processed(ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx", 25.0)
    base = _artifacts(wn, y)["metrics"]["high_frequency_noise_sigma"]
    scaled = _artifacts(wn, 3.7 * y + 0.2)["metrics"]["high_frequency_noise_sigma"]
    assert scaled == pytest.approx(base, rel=1e-6)


# --- feature layout stability ---------------------------------------------------


def test_report_only_noise_flag_does_not_change_evidence_feature_layout() -> None:
    names = stable_evidence_feature_names(feature_set="spectral+evidence_v2")
    assert "art_high_frequency_noise" not in names
    wn, y = _noisy_processed(ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx", 25.0)
    evidence = extract_spectral_evidence(wn, y, peaks=None, config={"ontology": "v4"})
    evidence["artifacts"] = detect_spectral_artifacts(wn, y, evidence)
    assert evidence["artifacts"]["flags"]["high_frequency_noise"] is True
    _, vec_names = evidence_feature_vector(evidence, feature_set="spectral+evidence_v2")
    assert vec_names == names
