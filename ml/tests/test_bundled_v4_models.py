"""Regression tests: bundled v4 advisory SVMs match the live spectral+evidence_v2 layout.

The bundled v4 family/specific models were previously trained on a 434-feature
layout while the live `spectral+evidence_v2` extractor produced 577 features, so
`predict` failed and reports silently fell back to rule-only output. These tests
assert that the bundled models load without version warnings, expose the live
feature dimension, and return valid calibrated probabilities on the bundled
Catechol example.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUNDLED = ROOT / "data" / "training" / "bundled" / "v4_production"
CATECHOL = ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx"

MODELS = {
    "family": (BUNDLED / "struct_fg_family_v4_ontology_latest.joblib", 8),
    "specific": (BUNDLED / "struct_fg_specific_v4_ontology_latest.joblib", 26),
}


def _load(path: Path) -> dict:
    if not path.is_file():
        pytest.skip(f"bundled model missing: {path.name}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        try:
            from sklearn.exceptions import InconsistentVersionWarning

            warnings.simplefilter("error", InconsistentVersionWarning)
        except ImportError:  # pragma: no cover
            pass
        return joblib.load(path)


def _catechol():
    from lib.ftir_foundation import read_spectrum

    wn, y, _mode = read_spectrum(CATECHOL)
    return np.asarray(wn, dtype=float), np.asarray(y, dtype=float)


def _live_feature_dim() -> int:
    from ml.structural_fg_svm import build_feature_row_layout

    wn, y = _catechol()
    from ml.ftir_evidence import extract_spectral_evidence

    ev = extract_spectral_evidence(wn, y, peaks=None, config={"ontology": "v4"})
    row, _ = build_feature_row_layout(
        wn, y, {}, feature_set="spectral+evidence_v2", calc=None, mordred_dim=0, smarts_feature_labels=[], evidence=ev
    )
    return int(np.asarray(row).size)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_bundled_v4_model_matches_live_feature_dim(kind: str) -> None:
    path, n_heads = MODELS[kind]
    bundle = _load(path)
    names = list(bundle.get("feature_names") or [])
    n_in = int(bundle["scaler"].n_features_in_)
    assert n_in == len(names)
    assert (bundle.get("meta") or {}).get("feature_dim") == n_in
    assert len(bundle.get("labels") or []) == n_heads
    npz = BUNDLED / f"ds_v4_{kind}_spectral_evidence_v2_nist.npz"
    if npz.is_file():
        with np.load(npz, allow_pickle=True) as d:
            assert int(d["X"].shape[1]) == n_in


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_bundled_v4_model_returns_calibrated_probabilities_on_catechol(kind: str) -> None:
    from ml.structural_fg_svm import predict_proba_row

    path, n_heads = MODELS[kind]
    bundle = _load(path)
    assert bundle.get("ml_score_kind") == "calibrated_probability"
    wn, y = _catechol()
    probs = predict_proba_row(bundle, wn=wn, y=y, md={})
    assert len(probs) == n_heads
    vals = np.asarray(list(probs.values()), dtype=float)
    assert np.all(np.isfinite(vals))
    assert np.all((vals >= 0.0) & (vals <= 1.0))


def test_bundled_v4_specific_model_has_26_cleaned_heads_without_carboxylic_acid_oh() -> None:
    from ml.ftir_ontology import TRAINABLE_SPECIFIC_V4

    bundle = _load(MODELS["specific"][0])
    labels = [str(x).lower() for x in bundle.get("labels") or []]
    meta_labels = [str(x).lower() for x in (bundle.get("meta") or {}).get("label_names") or []]
    assert len(labels) == 26
    assert "carboxylic_acid_oh" not in labels
    assert "carboxylic_acid_oh" not in meta_labels
    assert labels == [str(x).lower() for x in TRAINABLE_SPECIFIC_V4]
    npz = BUNDLED / "ds_v4_specific_spectral_evidence_v2_nist.npz"
    if npz.is_file():
        with np.load(npz, allow_pickle=True) as d:
            assert int(d["Y"].shape[1]) == 26


def test_evidence_first_pipeline_has_no_ml_error_on_catechol() -> None:
    from ml.ftir_pipeline import run_evidence_first_pipeline

    fam = _load(MODELS["family"][0])
    spec = _load(MODELS["specific"][0])
    wn, y = _catechol()
    res = run_evidence_first_pipeline(
        wn,
        y,
        md={"title": "Catechol"},
        ml_mode="both",
        fusion_mode="annotate",
        basic_model=fam,
        subtle_model=spec,
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=CATECHOL,
    )
    refinement = res.get("ml_refinement") or {}
    for key in ("basic", "subtle"):
        block = refinement.get(key)
        assert block, f"{key} missing from pipeline result"
        assert not block.get("ml_error"), f"{key} ml_error: {block.get('ml_error')}"
        probs = block.get("ml_probabilities") or {}
        assert probs, f"{key} returned no ML probabilities"
        vals = np.asarray(list(probs.values()), dtype=float)
        assert np.all(np.isfinite(vals)) and np.all((vals >= 0.0) & (vals <= 1.0))
