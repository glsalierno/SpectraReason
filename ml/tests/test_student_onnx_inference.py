"""Tests for the Stage B 4-channel student_hybrid_cnn_4ch_stageb_clean_43h ONNX backend and LinearSVC fallback."""

from __future__ import annotations

import builtins
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import savgol_coeffs

from lib.ftir_foundation import read_spectrum
from lib.spectrum import load_processed_spectrum
from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_ontology import TRAINABLE_FAMILY_V4, TRAINABLE_SPECIFIC_V4
from ml.ftir_pipeline import run_evidence_first_pipeline
from ml.structural_fg_svm import build_feature_row_layout
from ml.student_onnx_infer import (
    DEFAULT_STUDENT_ONNX_META,
    DEFAULT_STUDENT_ONNX_MODEL,
    REGION_NORM_FLOOR,
    REGION_SLICES,
    StudentHybridCNNOnnx,
    build_4ch_from_channel0,
    check_not_lfs_pointer,
    infer_phase_from_metadata,
    is_onnxruntime_available,
    load_student_onnx_bundles,
    phase_to_onehot,
    prepare_spectrum_channels,
    prepare_spectrum_channels_from_processed,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "spectra"
CATECHOL = EXAMPLES / "Catechol-120-80-9-IR.jdx"
BENZOIC_ACID = EXAMPLES / "Benzoic acid - 65-85-0-IR.jdx"
INDOLE = EXAMPLES / "Benzimidazole_51-17-2-IR.jdx"
PYRROLE = EXAMPLES / "Benzotriazole_95-14-7-IR.jdx"
BIPHENYL = EXAMPLES / "Biphenyl_92-52-4-IR.jdx"

LFS_POINTER_TEXT = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:68396866d22ad8395caaded66aea9f83bad7b2c98988a2ddf2392887b825e352\n"
    "size 3856613\n"
)


def _extract_x_ev_577(path: Path) -> np.ndarray:
    ps = load_processed_spectrum(path)
    ev = extract_spectral_evidence(ps.wn, ps.y, peaks=None, config={"ontology": "v4"})
    row, _ = build_feature_row_layout(
        ps.wn,
        ps.y,
        {},
        feature_set="spectral+evidence_v2",
        calc=None,
        mordred_dim=0,
        smarts_feature_labels=[],
        evidence=ev,
    )
    return np.asarray(row, dtype=np.float32)


def test_bundled_onnx_artifacts_exist_and_align_with_v4_ontology() -> None:
    assert DEFAULT_STUDENT_ONNX_MODEL.is_file()
    assert DEFAULT_STUDENT_ONNX_META.is_file()
    assert is_onnxruntime_available()

    student = StudentHybridCNNOnnx(
        model_path=DEFAULT_STUDENT_ONNX_MODEL,
        meta_path=DEFAULT_STUDENT_ONNX_META,
    )
    from ml.ftir_ontology import TRAINABLE_SPECIFIC_43H_V4

    assert len(student.label_names) == 43
    assert student.label_names[:8] == list(TRAINABLE_FAMILY_V4)
    assert student.label_names[8:] == list(TRAINABLE_SPECIFIC_43H_V4)
    assert student.thresholds.shape == (43,)
    assert np.all((student.thresholds > 0.0) & (student.thresholds < 1.0))
    inp0 = student.session.get_inputs()[0]
    assert inp0.name == "x_spec_4ch_raw"
    assert list(inp0.shape[1:]) == [4, 901]


@pytest.mark.parametrize(
    ("spec_path", "expected_phase"),
    [
        (CATECHOL, "gas"),
        (BENZOIC_ACID, "condensed"),
        (INDOLE, "gas"),
        (PYRROLE, "gas"),
        (BIPHENYL, "gas"),
    ],
)
def test_preprocessing_parity_raw_vs_processed_and_phase_inference(
    spec_path: Path, expected_phase: str
) -> None:
    raw_wn, raw_y, raw_mode = read_spectrum(spec_path)
    ps = load_processed_spectrum(spec_path)

    ch_raw = prepare_spectrum_channels(raw_wn, raw_y, intensity_mode=raw_mode)
    ch_proc = prepare_spectrum_channels_from_processed(ps.wn, ps.y)

    assert ch_raw.shape == (4, 901)
    assert ch_raw.dtype == np.float32
    assert np.all(np.isfinite(ch_raw))
    assert float(np.max(np.abs(ch_raw - ch_proc))) == 0.0
    assert infer_phase_from_metadata({}, spectrum_path=spec_path) == expected_phase


def test_4ch_builder_region_norm_floor_and_savgol_derivatives() -> None:
    ps = load_processed_spectrum(CATECHOL)
    ch = prepare_spectrum_channels_from_processed(ps.wn, ps.y)
    assert ch.shape == (4, 901)

    # Channel 0 in [0, 1], Channel 2 region-normalized in [0, 1]
    ch0 = ch[0]
    assert float(ch0.min()) >= 0.0 and float(ch0.max()) <= 1.0
    assert float(ch[2].min()) >= 0.0 and float(ch[2].max()) <= 1.0

    # Verify exact SG 1st and 2nd derivative kernels with replicate/edge padding
    c1 = savgol_coeffs(11, 3, deriv=1, delta=4.0, use="conv")[::-1].astype(np.float32)
    c2 = savgol_coeffs(11, 3, deriv=2, delta=4.0, use="conv")[::-1].astype(np.float32)
    pad = np.pad(ch0, (5, 5), mode="edge")
    np.testing.assert_allclose(ch[1], np.correlate(pad, c1, mode="valid"), atol=1e-6)
    np.testing.assert_allclose(ch[3], np.correlate(pad, c2, mode="valid"), atol=1e-6)

    # Verify region-norm floor=0.05 prevents amplifying flat/quiet regions
    synthetic = np.zeros(901, dtype=np.float32)
    synthetic[100] = 0.01  # span 0.01 < floor 0.05 in FP region
    synthetic[350] = 0.50  # span 0.50 > floor 0.05 in DT region
    out = build_4ch_from_channel0(synthetic, floor=REGION_NORM_FLOOR)
    assert REGION_SLICES == ((0, 276), (276, 526), (526, 901))
    assert np.isclose(out[2, 100], 0.01 / 0.05, atol=1e-6)
    assert np.isclose(out[2, 350], 1.0, atol=1e-6)
    assert float(out[2, 526:901].max()) == 0.0


def test_phase_onehot_encodings() -> None:
    np.testing.assert_array_equal(phase_to_onehot("gas"), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(phase_to_onehot(0), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(phase_to_onehot("condensed"), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(phase_to_onehot("solid"), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(phase_to_onehot(1), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(phase_to_onehot("unknown"), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(phase_to_onehot(-1), [0.0, 0.0, 1.0])


def test_student_onnx_calibrated_predictions_on_nist_examples() -> None:
    student = StudentHybridCNNOnnx(
        model_path=DEFAULT_STUDENT_ONNX_MODEL,
        meta_path=DEFAULT_STUDENT_ONNX_META,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Catechol (gas): phenol + aromatic + hydroxy, low nitrogen
        raw_wn, raw_y, raw_mode = read_spectrum(CATECHOL)
        out_cat = student.predict(
            raw_wn, raw_y, _extract_x_ev_577(CATECHOL), phase="gas", intensity_mode=raw_mode
        )
        p_cat = dict(zip(out_cat["label_names"], out_cat["probs"][0].tolist()))
        assert out_cat["probs"].shape == (1, 43)
        assert np.all(np.isfinite(out_cat["probs"]))
        assert np.all((out_cat["probs"] >= 0.0) & (out_cat["probs"] <= 1.0))
        assert p_cat["hydroxy_containing"] > 0.90
        assert p_cat["aromatic_system"] > 0.90
        assert p_cat["phenol"] > 0.90
        assert p_cat["aromatic"] > 0.90
        assert p_cat["nitrogen_containing"] < 0.10

        # Benzoic acid (condensed): carbonyl + carboxylic_acid + aromatic
        raw_wn, raw_y, raw_mode = read_spectrum(BENZOIC_ACID)
        out_ba = student.predict(
            raw_wn, raw_y, _extract_x_ev_577(BENZOIC_ACID), phase="condensed", intensity_mode=raw_mode
        )
        p_ba = dict(zip(out_ba["label_names"], out_ba["probs"][0].tolist()))
        assert p_ba["carbonyl_containing"] > 0.90
        assert p_ba["aromatic_system"] > 0.90
        assert p_ba["carboxylic_acid"] > 0.90
        assert p_ba["aromatic"] > 0.90

        # Benzimidazole (gas): heteroaromatic + pyrrole_like_NH + aromatic
        raw_wn, raw_y, raw_mode = read_spectrum(INDOLE)
        out_ind = student.predict(
            raw_wn, raw_y, _extract_x_ev_577(INDOLE), phase="gas", intensity_mode=raw_mode
        )
        p_ind = dict(zip(out_ind["label_names"], out_ind["probs"][0].tolist()))
        assert p_ind["aromatic_system"] > 0.90
        assert p_ind["heteroaromatic"] > 0.90
        assert p_ind["pyrrole_like_NH"] > 0.85


def test_pure_spectral_passthrough_x_ev_zero_and_none() -> None:
    student = StudentHybridCNNOnnx(
        model_path=DEFAULT_STUDENT_ONNX_MODEL,
        meta_path=DEFAULT_STUDENT_ONNX_META,
    )
    raw_wn, raw_y, raw_mode = read_spectrum(BENZOIC_ACID)
    out_none = student.predict(raw_wn, raw_y, None, phase="condensed", intensity_mode=raw_mode)
    out_zero = student.predict(
        raw_wn, raw_y, np.zeros(577, dtype=np.float32), phase="condensed", intensity_mode=raw_mode
    )
    assert out_none["probs"].shape == (1, 43)
    assert np.all(np.isfinite(out_none["probs"]))
    assert np.all((out_none["probs"] >= 0.0) & (out_none["probs"] <= 1.0))
    np.testing.assert_array_equal(out_none["probs"], out_zero["probs"])
    p = dict(zip(out_none["label_names"], out_none["probs"][0].tolist()))
    assert p["aromatic"] > 0.90
    assert p["carboxylic_acid"] > 0.90


def test_pipeline_runs_student_onnx_backend_cleanly() -> None:
    ps = load_processed_spectrum(CATECHOL)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Catechol"},
        ml_mode="both",
        ml_backend="onnx",
        student_heads=43,
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=CATECHOL,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "student_onnx"
    ref = res["ml_refinement"]
    assert not ref["basic"].get("ml_error")
    assert not ref["subtle"].get("ml_error")
    fam_probs = ref["basic"]["ml_probabilities"]
    spec_probs = ref["subtle"]["ml_probabilities"]
    assert len(fam_probs) == 8
    assert len(spec_probs) == 35
    assert fam_probs["hydroxy_containing"] > 0.90
    assert spec_probs["phenol"] > 0.90
    assert res["n_heads"] == 43


def test_default_auto_backend_prefers_66h_student() -> None:
    ps = load_processed_spectrum(CATECHOL)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Catechol"},
        ml_mode="both",
        ml_backend="auto",
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=CATECHOL,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "student_onnx"
    assert res["n_heads"] == 66
    spec_probs = res["ml_refinement"]["subtle"]["ml_probabilities"]
    assert len(spec_probs) == 58
    assert spec_probs["phenol"] > 0.90


def test_auto_backend_falls_back_to_linear_svc_when_onnxruntime_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ml.student_onnx_infer as mod

    monkeypatch.setattr(mod, "is_onnxruntime_available", lambda: False)
    ps = load_processed_spectrum(CATECHOL)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Catechol"},
        ml_mode="both",
        ml_backend="auto",
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=CATECHOL,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "svm_fallback"
    assert any("LinearSVC fallback" in w for w in res.get("warnings") or [])
    ref = res["ml_refinement"]
    assert not ref["basic"].get("ml_error")
    assert not ref["subtle"].get("ml_error")
    assert len(ref["basic"]["ml_probabilities"]) == 8
    assert len(ref["subtle"]["ml_probabilities"]) == 26


def test_explicit_onnx_backend_raises_clear_import_error_when_onnxruntime_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("simulated missing onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(ImportError, match="onnxruntime is required"):
        load_student_onnx_bundles()


def test_cli_report_batch_smoke_with_student_onnx_backend(tmp_path: Path) -> None:
    from ml import cli

    out_dir = tmp_path / "student_report"
    rc = cli.main(
        [
            "report",
            "batch",
            "--inputs",
            str(CATECHOL),
            str(BENZOIC_ACID),
            "--ontology",
            "v4",
            "--guardrails",
            "v3",
            "--ml-mode",
            "both",
            "--ml-backend",
            "onnx",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    html_file = out_dir / "REPORT.html"
    assert html_file.is_file()
    html = html_file.read_text(encoding="utf-8")
    assert (
        "student_hybrid_cnn_4ch_stageb_clean_66h_wide" in html
        or "student_hybrid_cnn_4ch_stageb_clean_43h" in html
        or "student_onnx" in html
    )


def test_run_batch_auto_backend_falls_back_to_linear_svc_when_onnxruntime_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ml.student_onnx_infer as mod
    from reports.structural_fg_svm_kronecker_report import run_batch

    monkeypatch.setattr(mod, "is_onnxruntime_available", lambda: False)
    out_html = tmp_path / "fallback_report" / "REPORT.html"
    rp, batch = run_batch(
        input_paths=[CATECHOL],
        model_path=None,
        basic_model_path=None,
        subtle_model_path=None,
        out_path=out_html,
        page_title="Fallback smoke",
        subtitle="SVM fallback",
        max_peaks=20,
        hover_top_fg=5,
        ml_mode="both",
        ml_backend="auto",
        rules_config={"ontology": "v4"},
    )
    assert rp.is_file()
    assert len(batch) == 1
    ref = batch[0]["pipeline"]["ml_refinement"]
    assert not ref["basic"].get("ml_error")
    assert not ref["subtle"].get("ml_error")
    assert len(ref["basic"]["ml_probabilities"]) == 8
    assert len(ref["subtle"]["ml_probabilities"]) == 26


def test_unfetched_git_lfs_pointer_raises_friendly_pull_instruction(tmp_path: Path) -> None:
    fake = tmp_path / "student_hybrid_cnn_4ch_stageb_clean_43h.onnx"
    fake.write_text(LFS_POINTER_TEXT, encoding="utf-8")
    meta = tmp_path / "student_hybrid_cnn_4ch_stageb_clean_43h_meta.json"
    meta.write_bytes(DEFAULT_STUDENT_ONNX_META.read_bytes())

    with pytest.raises(RuntimeError, match="git lfs pull") as excinfo:
        check_not_lfs_pointer(fake)
    message = str(excinfo.value)
    assert "Git LFS pointer" in message
    assert "Protobuf parsing failed" not in message

    with pytest.raises(RuntimeError, match="git lfs pull"):
        StudentHybridCNNOnnx(model_path=fake, meta_path=meta)

    # A real ONNX file is not mistaken for a pointer.
    check_not_lfs_pointer(DEFAULT_STUDENT_ONNX_MODEL)


def test_auto_backend_surfaces_git_lfs_pull_instruction_for_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ml.student_onnx_infer as mod

    fake = tmp_path / "student_hybrid_cnn_4ch_stageb_clean_43h.onnx"
    fake.write_text(LFS_POINTER_TEXT, encoding="utf-8")
    meta = tmp_path / "student_hybrid_cnn_4ch_stageb_clean_43h_meta.json"
    meta.write_bytes(DEFAULT_STUDENT_ONNX_META.read_bytes())
    monkeypatch.setattr(mod, "resolve_student_onnx_paths", lambda *a, **k: (fake, meta))

    ps = load_processed_spectrum(CATECHOL)
    res = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Catechol"},
        ml_mode="both",
        ml_backend="auto",
        student_heads=43,
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=CATECHOL,
        spectrum_is_processed=True,
    )
    assert res["ml_backend"] == "svm_fallback"
    assert any("LinearSVC fallback" in w for w in res.get("warnings") or [])
