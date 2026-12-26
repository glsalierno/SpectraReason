"""Offline tests for the optional 66-head Stage B ONNX student."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lib.ftir_foundation import read_spectrum
from lib.spectrum import load_processed_spectrum
from ml.ftir_ontology import TRAINABLE_66H_V4, TRAINABLE_FAMILY_V4, TRAINABLE_SPECIFIC_66H_V4
from ml.ftir_pipeline import run_evidence_first_pipeline
from ml.student_onnx_infer import (
    DEFAULT_STUDENT_66H_DAG,
    DEFAULT_STUDENT_66H_ONNX_META,
    DEFAULT_STUDENT_66H_ONNX_MODEL,
    STUDENT_66H_ONNX_BYTES,
    STUDENT_66H_ONNX_SHA256,
    StudentHybridCNNOnnx,
    load_dag_edges_66h,
    load_student_66h_onnx_bundles,
    load_student_onnx_bundles,
    verify_student_66h_onnx_sha256,
)

ROOT = Path(__file__).resolve().parents[2]
CATECHOL = ROOT / "examples" / "spectra" / "Catechol-120-80-9-IR.jdx"
BENZOIC_ACID = ROOT / "examples" / "spectra" / "Benzoic acid - 65-85-0-IR.jdx"


def test_66h_onnx_sha256_size_and_metadata() -> None:
    assert DEFAULT_STUDENT_66H_ONNX_MODEL.is_file()
    assert DEFAULT_STUDENT_66H_ONNX_META.is_file()
    assert DEFAULT_STUDENT_66H_DAG.is_file()
    assert DEFAULT_STUDENT_66H_ONNX_MODEL.stat().st_size == STUDENT_66H_ONNX_BYTES
    digest = verify_student_66h_onnx_sha256(DEFAULT_STUDENT_66H_ONNX_MODEL)
    assert digest == STUDENT_66H_ONNX_SHA256

    meta = json.loads(DEFAULT_STUDENT_66H_ONNX_META.read_text(encoding="utf-8"))
    assert meta["onnx_sha256"] == STUDENT_66H_ONNX_SHA256
    assert meta["n_params"] == 2417926
    assert meta["label_names"] == list(TRAINABLE_66H_V4)
    assert len(meta["thresholds_val_f1"]) == 66
    assert len(meta["temperatures_applied_in_graph"]) == 66
    assert meta["label_groups"]["family"] == [0, 7]
    assert meta["label_groups"]["specific_66h_new10"] == [56, 65]


def test_66h_onnxruntime_inference_shapes_and_bounds() -> None:
    student = StudentHybridCNNOnnx(
        model_path=DEFAULT_STUDENT_66H_ONNX_MODEL,
        meta_path=DEFAULT_STUDENT_66H_ONNX_META,
    )
    assert student.n_heads == 66
    assert student.label_names[:8] == list(TRAINABLE_FAMILY_V4)
    assert student.label_names[8:] == list(TRAINABLE_SPECIFIC_66H_V4)
    assert student.thresholds.shape == (66,)
    assert student.temperatures.shape == (66,)
    assert np.all((student.thresholds > 0.0) & (student.thresholds < 1.0))

    raw_wn, raw_y, raw_mode = read_spectrum(CATECHOL)
    out = student.predict(raw_wn, raw_y, None, phase="gas", intensity_mode=raw_mode)
    assert out["probs"].shape == (1, 66)
    assert out["predictions"].shape == (1, 66)
    assert np.all(np.isfinite(out["probs"]))
    assert np.all((out["probs"] >= 0.0) & (out["probs"] <= 1.0))

    fam, spec = student.predict_split(raw_wn, raw_y, None, phase="gas", intensity_mode=raw_mode)
    assert len(fam) == 8
    assert len(spec) == 58
    p = dict(zip(out["label_names"], out["probs"][0].tolist()))
    assert p["hydroxy_containing"] > 0.90
    assert p["phenol"] > 0.90
    assert p["aromatic"] > 0.90


def test_66h_dag_metadata_loads_sixty_verified_edges() -> None:
    edges = load_dag_edges_66h(DEFAULT_STUDENT_66H_DAG)
    assert len(edges) == 60
    dag = json.loads(DEFAULT_STUDENT_66H_DAG.read_text(encoding="utf-8"))
    assert dag["n_labels"] == 66
    labels = set(dag["label_names"])
    for child, parent in edges:
        assert child in labels
        assert parent in labels
    assert ("alcohol", "hydroxy_containing") in edges
    assert ("ester", "carbonyl_containing") in edges
    assert ("methyl", "alkane") in edges


def test_66h_bundles_and_pipeline_specific_width() -> None:
    fam_bundle, spec_bundle, dag_meta = load_student_66h_onnx_bundles()
    assert fam_bundle["backend"] == "student_onnx_66h"
    assert len(fam_bundle["labels"]) == 8
    assert len(spec_bundle["labels"]) == 58
    assert len(dag_meta.get("edges") or []) == 60
    assert "ester" in spec_bundle["meta"]["per_label_thresholds"]
    assert "ester" in spec_bundle["meta"]["per_label_temperatures"]

    ps = load_processed_spectrum(BENZOIC_ACID)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Benzoic acid"},
        ml_mode="both",
        ml_backend="onnx",
        student_heads=66,
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=BENZOIC_ACID,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "student_onnx"
    spec_probs = res["ml_refinement"]["subtle"]["ml_probabilities"]
    fam_probs = res["ml_refinement"]["basic"]["ml_probabilities"]
    assert len(fam_probs) == 8
    assert len(spec_probs) == 58
    assert spec_probs["carboxylic_acid"] > 0.90
    assert spec_probs["aromatic"] > 0.90
    assert res["n_heads"] == 66
    assert res["phase"] == "condensed"


def test_auto_backend_falls_back_to_43h_when_66h_lfs_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ml.student_onnx_infer as mod
    from ml.student_onnx_infer import DEFAULT_STUDENT_ONNX_META, DEFAULT_STUDENT_ONNX_MODEL

    fake = tmp_path / DEFAULT_STUDENT_66H_ONNX_MODEL.name
    fake.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:c4e61e8b45934dc4fb6897fb3d4898994d9d966991f79689230dc5a4cf5ab258\n"
        "size 9693937\n",
        encoding="utf-8",
    )
    meta = tmp_path / DEFAULT_STUDENT_66H_ONNX_META.name
    meta.write_bytes(DEFAULT_STUDENT_66H_ONNX_META.read_bytes())

    real_resolve = mod.resolve_student_onnx_paths

    def _resolve(model_path=None, meta_path=None, *, prefer_66h=False):
        if prefer_66h and model_path is None:
            return fake, meta
        return real_resolve(model_path, meta_path, prefer_66h=prefer_66h)

    monkeypatch.setattr(mod, "resolve_student_onnx_paths", _resolve)
    ps = load_processed_spectrum(BENZOIC_ACID)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Benzoic acid"},
        ml_mode="both",
        ml_backend="auto",
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=BENZOIC_ACID,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "student_onnx"
    assert res["n_heads"] == 43
    assert any("43-head student fallback" in w for w in res.get("warnings") or [])
    assert DEFAULT_STUDENT_ONNX_MODEL.is_file()
    assert DEFAULT_STUDENT_ONNX_META.is_file()


def test_66h_lfs_pointer_keeps_friendly_error_before_sha_check(tmp_path: Path) -> None:
    fake = tmp_path / DEFAULT_STUDENT_66H_ONNX_MODEL.name
    fake.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:c4e61e8b45934dc4fb6897fb3d4898994d9d966991f79689230dc5a4cf5ab258\n"
        "size 9693937\n",
        encoding="utf-8",
    )
    meta = tmp_path / DEFAULT_STUDENT_66H_ONNX_META.name
    meta.write_bytes(DEFAULT_STUDENT_66H_ONNX_META.read_bytes())
    with pytest.raises(RuntimeError, match="git lfs pull") as excinfo:
        load_student_onnx_bundles(model_path=fake, meta_path=meta)
    message = str(excinfo.value)
    assert "Git LFS pointer" in message
    assert "SHA-256 mismatch" not in message

    digest = verify_student_66h_onnx_sha256(DEFAULT_STUDENT_66H_ONNX_MODEL)
    assert digest == STUDENT_66H_ONNX_SHA256
    fam, spec = load_student_onnx_bundles(
        model_path=DEFAULT_STUDENT_66H_ONNX_MODEL,
        meta_path=DEFAULT_STUDENT_66H_ONNX_META,
    )
    assert fam["meta"]["n_heads"] == 66
    assert len(spec["labels"]) == 58
