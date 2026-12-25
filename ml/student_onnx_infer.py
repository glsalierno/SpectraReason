"""Zero-PyTorch ONNX Runtime inference for the distilled ``student_hybrid_cnn_tiny`` model.

Verified ONNX parity: ``max |p_torch - p_onnx| = 2.00e-6`` across all 3,183
held-out NIST test spectra.

The ONNX graph is self-contained: feature standardization, CoordConv grid,
hierarchical 8 -> 26 skip connection, and per-head OOF temperature calibration
are baked in. Feed prepared spectrum channels ``(batch, 2, 901)``, raw 577-D
``spectral+evidence_v2`` evidence features ``(batch, 577)``, and a phase
one-hot ``(batch, 3)``; the graph returns calibrated probabilities ``(batch, 34)``
(8 family heads followed by 26 specific heads).

Spectrum channels match the aligned NIST training tensor:
  grid 400..4000 cm^-1 at 4 cm^-1 (901 bins)
  channel 0: absorbance, rolling-minimum baseline (window 151),
             Savitzky-Golay smooth (window 11, polyorder 2),
             min-max normalized on the native grid, then linearly
             interpolated; values outside the measured span are 0
  channel 1: Savitzky-Golay first derivative of channel 0
             (window_length=11, polyorder=3, deriv=1, delta=4.0)

Phase one-hot order is ``[gas, condensed, unknown]``.
Requires ``numpy``, ``scipy``, and ``onnxruntime``. Does not require PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

GRID_CM1 = np.arange(400.0, 4000.0 + 4.0, 4.0, dtype=np.float64)
if GRID_CM1.shape != (901,):  # pragma: no cover
    raise RuntimeError(f"Unexpected GRID_CM1 shape: {GRID_CM1.shape}")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUNDLED_DIR = _REPO_ROOT / "data" / "training" / "bundled" / "student_hybrid_cnn_tiny"
_RUNS_DIR = _REPO_ROOT / "ml" / "runs"

DEFAULT_STUDENT_ONNX_MODEL = _BUNDLED_DIR / "student_hybrid_cnn_tiny.onnx"
DEFAULT_STUDENT_ONNX_META = _BUNDLED_DIR / "student_hybrid_cnn_tiny_meta.json"


LFS_POINTER_SIGNATURE = b"version https://git-lfs.github.com/spec/v1"


def check_not_lfs_pointer(path: str | Path) -> None:
    """Raise a clear error if ``path`` is an unfetched Git LFS pointer file.

    A clone without Git LFS leaves a small text pointer in place of the real
    model, which ONNX Runtime would otherwise reject with a cryptic
    "Protobuf parsing failed" error.
    """
    p = Path(path)
    try:
        with p.open("rb") as fh:
            head = fh.read(len(LFS_POINTER_SIGNATURE))
    except OSError:
        return
    if head == LFS_POINTER_SIGNATURE:
        raise RuntimeError(
            f"{p.name} is a Git LFS pointer, not the ONNX model itself. "
            "Fetch the bundled model files with `git lfs install` and `git lfs pull`, "
            "then rerun. To use the 577-D LinearSVC models instead, pass --ml-backend svm."
        )


def is_onnxruntime_available() -> bool:
    """Return True if ``onnxruntime`` can be imported in the active environment."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_student_onnx_paths(
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve the student ONNX model and metadata JSON paths.

    Search order when paths are omitted:
    1. ``ml/runs/student_hybrid_cnn_tiny.{onnx,meta.json}``
    2. ``data/training/bundled/student_hybrid_cnn_tiny/student_hybrid_cnn_tiny.{onnx,meta.json}``
    """
    if model_path is not None:
        mp = Path(model_path)
    elif (_RUNS_DIR / "student_hybrid_cnn_tiny.onnx").is_file():
        mp = _RUNS_DIR / "student_hybrid_cnn_tiny.onnx"
    else:
        mp = DEFAULT_STUDENT_ONNX_MODEL

    if meta_path is not None:
        jp = Path(meta_path)
    elif model_path is not None and (mp.parent / f"{mp.stem}_meta.json").is_file():
        jp = mp.parent / f"{mp.stem}_meta.json"
    elif (_RUNS_DIR / "student_hybrid_cnn_tiny_meta.json").is_file():
        jp = _RUNS_DIR / "student_hybrid_cnn_tiny_meta.json"
    else:
        jp = DEFAULT_STUDENT_ONNX_META

    return mp, jp


def resolve_bundled_svm_paths() -> tuple[Path | None, Path | None]:
    """Locate the bundled 577-D v4 family and specific LinearSVC ``.joblib`` files."""
    fam_name = "struct_fg_family_v4_ontology_latest.joblib"
    spec_name = "struct_fg_specific_v4_ontology_latest.joblib"
    bundled_v4 = _REPO_ROOT / "data" / "training" / "bundled" / "v4_production"

    fam: Path | None = None
    for cand in (_RUNS_DIR / fam_name, bundled_v4 / fam_name):
        if cand.is_file():
            fam = cand
            break

    spec: Path | None = None
    for cand in (_RUNS_DIR / spec_name, bundled_v4 / spec_name):
        if cand.is_file():
            spec = cand
            break

    return fam, spec


def _baseline_movmin(y: np.ndarray, window: int = 151) -> np.ndarray:
    """Rolling-minimum baseline subtraction, edge-padded."""
    window = max(3, int(window) | 1)
    pad = window // 2
    yp = np.pad(np.asarray(y, dtype=float), (pad, pad), mode="edge")
    out = np.empty(len(y), dtype=float)
    for i in range(len(y)):
        out[i] = yp[i + pad] - np.min(yp[i : i + window])
    return out


def _to_absorbance(y: np.ndarray, intensity_mode: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    mode = intensity_mode.lower()
    if mode == "auto":
        mx = float(np.nanmax(y))
        mn = float(np.nanmin(y))
        med = float(np.nanmedian(y))
        if mx <= 1.05 and mn >= 0.0:
            mode = "transmittance"
        elif 0.0 <= mn and mx <= 120.0 and (med > 25.0 or float(np.nanpercentile(y, 90)) > 60.0):
            mode = "transmittance"
        else:
            mode = "absorbance"
    if mode == "absorbance":
        return y
    if mode in ("transmittance", "transmittance_fraction", "transmittance_percent"):
        yy = y.copy()
        if np.nanmax(yy) > 1.5:
            yy = yy / 100.0
        return -np.log10(np.clip(yy, 1e-12, None))
    raise ValueError(f"Unknown intensity_mode: {intensity_mode!r}")


def _resample_normalized_to_channels(wn: np.ndarray, normalized: np.ndarray) -> np.ndarray:
    """Interpolate a sorted, [0, 1]-normalized spectrum onto GRID_CM1 and compute 1st derivative."""
    channel0 = np.interp(GRID_CM1, wn, normalized)
    channel0[(GRID_CM1 < wn[0]) | (GRID_CM1 > wn[-1])] = 0.0
    # Reference aligned tensors store channel 0 as float16, then cast to float32.
    channel0 = channel0.astype(np.float16).astype(np.float32)
    channel1 = savgol_filter(
        channel0, window_length=11, polyorder=3, deriv=1, delta=4.0
    ).astype(np.float32)
    return np.stack([channel0, channel1], axis=0)


def prepare_spectrum_channels(
    wn: np.ndarray,
    y: np.ndarray,
    intensity_mode: str = "absorbance",
) -> np.ndarray:
    """Resample a raw spectrum to ``(2, 901)`` channels used by the student.

    ``wn`` and ``y`` are raw wavenumber (cm^-1) and intensity. Micrometer axes
    must already be converted to cm^-1. ``intensity_mode`` is ``absorbance``,
    ``transmittance``, ``transmittance_percent``, ``transmittance_fraction``,
    or ``auto``.
    """
    wn = np.asarray(wn, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if wn.shape != y.shape or wn.size < 3:
        raise ValueError("wn and y must be 1-D arrays of equal length >= 3")
    finite = np.isfinite(wn) & np.isfinite(y)
    wn, y = wn[finite], y[finite]
    order = np.argsort(wn, kind="mergesort")
    wn, y = wn[order], y[order]
    uniq, inverse = np.unique(wn, return_inverse=True)
    if uniq.size != wn.size:
        sums = np.bincount(inverse, weights=y)
        counts = np.bincount(inverse)
        wn, y = uniq, sums / counts

    ab = _to_absorbance(y, intensity_mode)
    corrected = _baseline_movmin(ab, 151)
    if len(corrected) < 13:
        smoothed = corrected.astype(float)
    else:
        smoothed = savgol_filter(corrected, window_length=11, polyorder=2)
    lo = float(np.nanmin(smoothed))
    hi = float(np.nanmax(smoothed))
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Cannot normalize: non-finite or flat spectrum after processing")
    normalized = (smoothed - lo) / span
    return _resample_normalized_to_channels(wn, normalized)


def prepare_spectrum_channels_from_processed(wn: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Build ``(2, 901)`` channels from an already-preprocessed ``(wn, y)`` spectrum.

    Matches ``prepare_spectrum_channels`` bit-for-bit when ``(wn, y)`` comes from
    ``lib.spectrum.load_processed_spectrum`` (rolling-min 151, SG 11/2, min-max [0, 1]).
    """
    wn = np.asarray(wn, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if wn.shape != y.shape or wn.size < 3:
        raise ValueError("wn and y must be 1-D arrays of equal length >= 3")
    finite = np.isfinite(wn) & np.isfinite(y)
    wn, y = wn[finite], y[finite]
    order = np.argsort(wn, kind="mergesort")
    wn, y = wn[order], y[order]
    lo = float(np.nanmin(y))
    hi = float(np.nanmax(y))
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Cannot normalize: non-finite or flat processed spectrum")
    normalized = (y - lo) / span if (abs(lo) > 1e-6 or abs(hi - 1.0) > 1e-6) else y
    return _resample_normalized_to_channels(wn, normalized)


def phase_to_onehot(phase_str_or_int: Any) -> np.ndarray:
    """Encode phase as ``[gas, condensed, unknown]``.

    Accepts strings (``gas``, ``condensed``, ``unknown``, and common aliases) or
    integer codes ``0=gas``, ``1=condensed``, ``-1=unknown``. A length-3 one-hot
    vector is returned unchanged after validation.
    """
    if isinstance(phase_str_or_int, (list, tuple, np.ndarray)):
        arr = np.asarray(phase_str_or_int, dtype=np.float32).ravel()
        if arr.shape != (3,):
            raise ValueError("phase one-hot must have length 3")
        return arr.astype(np.float32)
    if isinstance(phase_str_or_int, (int, np.integer)):
        code = int(phase_str_or_int)
        if code == 0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if code == 1:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if code == -1:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        raise ValueError(f"Unknown phase code: {phase_str_or_int!r}")
    text = str(phase_str_or_int).strip().lower()
    if text in {"gas", "vapor", "vapour", "gas phase", "gas_phase"}:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if text in {
        "condensed",
        "liquid",
        "solid",
        "neat",
        "film",
        "solution",
        "condensed phase",
        "condensed_phase",
    }:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if text in {"unknown", "unk", "", "none", "nan"}:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    raise ValueError(f"Unknown phase: {phase_str_or_int!r}")


def _classify_state_text(text: str) -> str:
    low = text.strip().lower()
    if not low or low in {"unknown", "unk", "none", "nan"}:
        return "unknown"
    if any(k in low for k in ("gas", "vapor", "vapour")):
        return "gas"
    if any(
        k in low
        for k in (
            "condensed",
            "solid",
            "liquid",
            "neat",
            "film",
            "solution",
            "kbr",
            "nujol",
            "mull",
            "pellet",
            "atr",
            "powder",
            "melt",
        )
    ):
        return "condensed"
    return "unknown"


def infer_phase_from_metadata(
    md: dict[str, Any] | None = None,
    spectrum_path: str | Path | None = None,
) -> str:
    """Infer ``gas``, ``condensed``, or ``unknown`` from metadata and/or JDX header."""
    if md:
        for key in ("phase", "state", "sample_state", "sample_type"):
            val = md.get(key)
            if val is not None and str(val).strip():
                classified = _classify_state_text(str(val))
                if classified != "unknown":
                    return classified
        if str(md.get("measurement_mode") or "").strip().lower() == "atr":
            return "condensed"

    if spectrum_path is not None:
        p = Path(spectrum_path)
        if p.is_file() and p.suffix.lower() in (".jdx", ".dx"):
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as fh:
                    for _ in range(60):
                        line = fh.readline()
                        if not line:
                            break
                        if line.upper().startswith("##STATE="):
                            classified = _classify_state_text(line.split("=", 1)[1])
                            if classified != "unknown":
                                return classified
                            break
            except OSError:
                pass
    return "unknown"


class StudentHybridCNNOnnx:
    """Zero-PyTorch ONNX Runtime wrapper for ``student_hybrid_cnn_tiny``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for student_hybrid_cnn_tiny ONNX inference. "
                "Install with pip install onnxruntime (or pip install -e .[onnx]), "
                "or select the 577-D LinearSVC backend with --ml-backend svm."
            ) from exc

        mp, jp = resolve_student_onnx_paths(model_path, meta_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Student ONNX model not found: {mp}")
        if not jp.is_file():
            raise FileNotFoundError(f"Student ONNX metadata not found: {jp}")
        check_not_lfs_pointer(mp)

        self.model_path = mp
        self.meta_path = jp
        self.meta: dict[str, Any] = json.loads(jp.read_text(encoding="utf-8"))
        self.label_names: list[str] = list(self.meta["label_names"])
        self.thresholds = np.asarray(self.meta["thresholds_val_f1"], dtype=np.float32)
        if self.thresholds.shape != (34,) or len(self.label_names) != 34:
            raise ValueError("Expected 34 label names and 34 thresholds")

        head_groups = self.meta.get("head_groups") or {}
        fam_grp = head_groups.get("family") or {"start": 0, "stop": 8}
        spec_grp = head_groups.get("specific") or {"start": 8, "stop": 34}
        self.family_slice = slice(int(fam_grp["start"]), int(fam_grp["stop"]))
        self.specific_slice = slice(int(spec_grp["start"]), int(spec_grp["stop"]))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(mp), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def predict_channels(
        self,
        x_spec: np.ndarray,
        x_ev_577: np.ndarray,
        phase: Any,
    ) -> dict[str, Any]:
        x_spec = np.asarray(x_spec, dtype=np.float32)
        if x_spec.ndim == 2:
            x_spec = x_spec[None, ...]
        if x_spec.ndim != 3 or x_spec.shape[1:] != (2, 901):
            raise ValueError(
                f"x_spec must have shape (2, 901) or (batch, 2, 901), got {x_spec.shape}"
            )
        x_ev = np.asarray(x_ev_577, dtype=np.float32)
        if x_ev.ndim == 1:
            x_ev = x_ev[None, ...]
        if x_ev.ndim != 2 or x_ev.shape[1] != 577:
            raise ValueError(
                f"x_ev_577 must have shape (577,) or (batch, 577), got {x_ev.shape}"
            )
        if x_ev.shape[0] != x_spec.shape[0]:
            raise ValueError("spectrum and evidence batch sizes differ")

        if isinstance(phase, (list, tuple, np.ndarray)) and np.asarray(phase).ndim == 2:
            phase_oh = np.asarray(phase, dtype=np.float32)
        else:
            phase_oh = phase_to_onehot(phase)[None, :]
            if x_spec.shape[0] != 1:
                phase_oh = np.repeat(phase_oh, x_spec.shape[0], axis=0)
        if phase_oh.shape != (x_spec.shape[0], 3):
            raise ValueError(
                f"phase one-hot must have shape (batch, 3), got {phase_oh.shape}"
            )

        probs = self.session.run(
            ["probs"],
            {
                "x_spec_raw": x_spec,
                "x_ev_raw": x_ev,
                "phase_oh": phase_oh,
            },
        )[0].astype(np.float32)
        preds = (probs >= self.thresholds[None, :]).astype(np.int8)
        return {
            "probs": probs,
            "predictions": preds,
            "label_names": self.label_names,
            "thresholds": self.thresholds,
        }

    def predict(
        self,
        wn: np.ndarray,
        y: np.ndarray,
        x_ev_577: np.ndarray,
        phase: Any = "unknown",
        intensity_mode: str = "absorbance",
    ) -> dict[str, Any]:
        """Run ``(wn, y, x_ev_577, phase) ->`` calibrated 34-head probabilities."""
        channels = prepare_spectrum_channels(wn, y, intensity_mode=intensity_mode)
        return self.predict_channels(channels, x_ev_577, phase)

    def predict_split(
        self,
        wn: np.ndarray,
        y: np.ndarray,
        x_ev_577: np.ndarray,
        *,
        phase: Any = "unknown",
        intensity_mode: str = "absorbance",
        already_processed: bool = False,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(family_probs_8, specific_probs_26)`` dicts for one spectrum."""
        channels = (
            prepare_spectrum_channels_from_processed(wn, y)
            if already_processed
            else prepare_spectrum_channels(wn, y, intensity_mode=intensity_mode)
        )
        out = self.predict_channels(channels, x_ev_577, phase)
        probs = out["probs"][0]
        names = self.label_names
        fam = {
            names[i]: float(probs[i])
            for i in range(*self.family_slice.indices(len(names)))
        }
        spec = {
            names[i]: float(probs[i])
            for i in range(*self.specific_slice.indices(len(names)))
        }
        return fam, spec


def load_student_onnx_bundles(
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ``student_hybrid_cnn_tiny`` as ``(family_bundle, specific_bundle)`` dicts.

    Both bundles share a single ``StudentHybridCNNOnnx`` session and conform to
    the bundle interface expected by ``ml.ftir_pipeline.run_evidence_first_pipeline``
    and ``ml.ftir_ml_refinement.refine_assignments_with_ml``.
    """
    student = StudentHybridCNNOnnx(model_path=model_path, meta_path=meta_path)
    names = student.label_names
    thresholds = student.thresholds

    fam_idx = list(range(*student.family_slice.indices(len(names))))
    spec_idx = list(range(*student.specific_slice.indices(len(names))))

    def _make_bundle(kind: str, indices: list[int]) -> dict[str, Any]:
        labels = [names[i] for i in indices]
        thr_map = {names[i]: float(thresholds[i]) for i in indices}
        return {
            "backend": "student_onnx",
            "model_kind": kind,
            "ml_score_kind": "calibrated_probability",
            "calibration": {
                "fitted": True,
                "method": "per_head_oof_temperature",
            },
            "labels": labels,
            "student_model": student,
            "meta": {
                "ontology": "v4",
                "model_kind": kind,
                "model_name": str(student.meta.get("model_name") or "student_hybrid_cnn_tiny"),
                "format": str(student.meta.get("format") or "onnx_fp32"),
                "feature_set": "spectral+evidence_v2",
                "feature_dim": 577,
                "label_names": labels,
                "per_label_thresholds": thr_map,
                "ml_score_kind": "calibrated_probability",
            },
        }

    return _make_bundle("family", fam_idx), _make_bundle("specific", spec_idx)


def predict_student_onnx_bundle(
    bundle: dict[str, Any],
    *,
    wn: np.ndarray,
    y: np.ndarray,
    md: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Predict ``{label: calibrated_prob}`` for a student ONNX bundle dict."""
    student: StudentHybridCNNOnnx = bundle["student_model"]
    md = dict(md or {})
    wn_arr = np.asarray(wn, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    from ml.ftir_evidence import extract_spectral_evidence
    from ml.structural_fg_svm import build_feature_row_layout

    ev_extra = (
        evidence
        if evidence is not None
        else extract_spectral_evidence(wn_arr, y_arr, peaks=None, config={"ontology": "v4"})
    )
    x_ev, _ = build_feature_row_layout(
        wn_arr,
        y_arr,
        md,
        feature_set="spectral+evidence_v2",
        calc=None,
        mordred_dim=0,
        smarts_feature_labels=[],
        evidence=ev_extra,
    )

    phase = infer_phase_from_metadata(md)
    already_processed = bool(md.get("_spectrum_is_processed", False))
    intensity_mode = str(md.get("_intensity_mode") or "absorbance")
    fam_probs, spec_probs = student.predict_split(
        wn_arr,
        y_arr,
        x_ev,
        phase=phase,
        intensity_mode=intensity_mode,
        already_processed=already_processed,
    )
    kind = str(bundle.get("model_kind") or "family").lower()
    if kind in ("family", "basic"):
        return fam_probs
    if kind in ("specific", "subtle"):
        return spec_probs
    return {**fam_probs, **spec_probs}
