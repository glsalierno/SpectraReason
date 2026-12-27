"""Zero-PyTorch ONNX Runtime inference for the Stage B 4-channel student ``student_hybrid_cnn_4ch_stageb_clean_43h``.

Verified ONNX parity: ``max |p_torch - p_onnx| = 1.31e-6`` on the 3,183 held-out
NIST test spectra (and ``1.37e-6`` / ``1.61e-6`` on 2,085 zero-shot Chemotion ATR
spectra with and without evidence features).

The ONNX graph is self-contained: 4-channel standardization, 577-D evidence
standardization with automatic pure-spectral bypass when ``x_ev_raw = 0``,
CoordConv grid, hierarchical 8 -> 26 skip connection, and per-head OOF
temperature calibration are baked in. Feed prepared 4-channel spectra
``(batch, 4, 901)``, raw 577-D ``spectral+evidence_v2`` features ``(batch, 577)``
(or all zeros / ``None`` for pure-spectral passthrough), and a phase one-hot
``(batch, 3)``; the graph returns calibrated probabilities ``(batch, 34)``
(8 family heads followed by 26 specific heads).

Spectrum channels on ``GRID_CM1`` (400..4000 cm^-1 at 4 cm^-1, 901 bins):
  channel 0: global [0, 1] normalized absorbance (rolling-min 151, SG 11/2)
  channel 1: Savitzky-Golay 1st derivative (window=11, polyorder=3, delta=4.0, edge pad)
  channel 2: region-normalized absorbance across FP [0:276], DT [276:526],
             and X-H [526:901] with denominator floor 0.05
  channel 3: Savitzky-Golay 2nd derivative (window=11, polyorder=3, delta=4.0, edge pad)

Phase one-hot order is ``[gas, condensed, unknown]``.
Requires ``numpy``, ``scipy``, and ``onnxruntime``. Does not require PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_coeffs, savgol_filter

GRID_CM1 = np.arange(400.0, 4000.0 + 4.0, 4.0, dtype=np.float64)
if GRID_CM1.shape != (901,):  # pragma: no cover
    raise RuntimeError(f"Unexpected GRID_CM1 shape: {GRID_CM1.shape}")

# Wavenumber region slices on GRID_CM1 (400..4000 cm^-1, step 4 cm^-1):
#   FP:  400..1500 cm^-1 -> [0:276]
#   DT: 1504..2500 cm^-1 -> [276:526]
#   XH: 2504..4000 cm^-1 -> [526:901]
REGION_SLICES: tuple[tuple[int, int], ...] = ((0, 276), (276, 526), (526, 901))
REGION_NORM_FLOOR: float = 0.05

_SG1_KERNEL = savgol_coeffs(11, 3, deriv=1, delta=4.0, use="conv")[::-1].astype(np.float32)
_SG2_KERNEL = savgol_coeffs(11, 3, deriv=2, delta=4.0, use="conv")[::-1].astype(np.float32)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUNDLED_DIR_43H = _REPO_ROOT / "data" / "training" / "bundled" / "student_hybrid_cnn_4ch_stageb_clean_43h"
_BUNDLED_DIR_66H = _REPO_ROOT / "data" / "training" / "bundled" / "student_hybrid_cnn_4ch_stageb_clean_66h_wide"
_RUNS_DIR = _REPO_ROOT / "ml" / "runs"

# Legacy default: 43-head model for backward compatibility
DEFAULT_STUDENT_ONNX_MODEL = _BUNDLED_DIR_43H / "student_hybrid_cnn_4ch_stageb_clean_43h.onnx"
DEFAULT_STUDENT_ONNX_META = _BUNDLED_DIR_43H / "student_hybrid_cnn_4ch_stageb_clean_43h_meta.json"

# 66-head wide model paths (v1.2.0)
DEFAULT_STUDENT_66H_ONNX_MODEL = _BUNDLED_DIR_66H / "student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx"
DEFAULT_STUDENT_66H_ONNX_META = _BUNDLED_DIR_66H / "student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json"
DEFAULT_STUDENT_66H_DAG = _BUNDLED_DIR_66H / "dag_edges_clean_66h.json"
STUDENT_66H_ONNX_SHA256 = "c4e61e8b45934dc4fb6897fb3d4898994d9d966991f79689230dc5a4cf5ab258"
STUDENT_66H_ONNX_BYTES = 9693937

LFS_POINTER_SIGNATURE = b"version https://git-lfs.github.com/spec/v1"


def is_lfs_pointer(path: str | Path) -> bool:
    """Return True when ``path`` is an unfetched Git LFS pointer file."""
    p = Path(path)
    try:
        with p.open("rb") as fh:
            head = fh.read(len(LFS_POINTER_SIGNATURE))
    except OSError:
        return False
    return head == LFS_POINTER_SIGNATURE


def check_not_lfs_pointer(path: str | Path) -> None:
    """Raise a clear error if ``path`` is an unfetched Git LFS pointer file.

    A clone without Git LFS leaves a small text pointer in place of the real
    model, which ONNX Runtime would otherwise reject with a cryptic
    "Protobuf parsing failed" error.
    """
    p = Path(path)
    if is_lfs_pointer(p):
        raise RuntimeError(
            f"{p.name} is a Git LFS pointer, not the ONNX model itself. "
            "Fetch the bundled model files with `git lfs install` and `git lfs pull`, "
            "then rerun. To use the 577-D LinearSVC models instead, pass --ml-backend svm."
        )


def student_onnx_artifact_ready(model_path: str | Path, meta_path: str | Path) -> bool:
    """Return True when both ONNX and metadata files exist and the model is fetched."""
    mp = Path(model_path)
    jp = Path(meta_path)
    return mp.is_file() and jp.is_file() and not is_lfs_pointer(mp)


def prefer_66h_student(student_heads: int | str | None = None) -> bool:
    """Return True when the caller wants the 66-head student (the default)."""
    key = str(student_heads if student_heads is not None else "66").strip().lower()
    return key in {"", "66", "66h"}


def resolve_auto_student_onnx_paths(
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    *,
    student_heads: int | str | None = None,
) -> tuple[Path, Path, str, str | None]:
    """Resolve student ONNX paths for ``--ml-backend auto``.

    Default / ``student_heads=66`` prefers the fetched 66-head artifact. If that
    Git LFS binary is missing or still a pointer, fall back to the 43-head
    student when it is fetched. Returns ``(model_path, meta_path, width, warning)``.
    """
    if model_path is not None:
        mp, jp = resolve_student_onnx_paths(model_path, meta_path)
        width = "66" if "66h" in mp.name else "43"
        return mp, jp, width, None

    if prefer_66h_student(student_heads):
        mp66, jp66 = resolve_student_onnx_paths(meta_path=meta_path, prefer_66h=True)
        if student_onnx_artifact_ready(mp66, jp66):
            return mp66, jp66, "66", None
        mp43, jp43 = resolve_student_onnx_paths(prefer_66h=False)
        if student_onnx_artifact_ready(mp43, jp43):
            return (
                mp43,
                jp43,
                "43",
                "66-head ONNX artifact unavailable or unfetched; using 43-head student fallback.",
            )
        return mp66, jp66, "66", None

    mp43, jp43 = resolve_student_onnx_paths(meta_path=meta_path, prefer_66h=False)
    return mp43, jp43, "43", None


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
    *,
    prefer_66h: bool = False,
) -> tuple[Path, Path]:
    """Resolve the student ONNX model and metadata JSON paths.

    Search order when paths are omitted and prefer_66h=False:
    1. ``ml/runs/student_hybrid_cnn_4ch_stageb_clean_43h.{onnx,_meta.json}``
    2. ``data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h.{onnx,_meta.json}``

    When prefer_66h=True (the ``--ml-backend auto`` default):
    1. ``ml/runs/student_hybrid_cnn_4ch_stageb_clean_66h_wide.{onnx,_meta.json}``
    2. ``data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_66h_wide/student_hybrid_cnn_4ch_stageb_clean_66h_wide.{onnx,_meta.json}``
    """
    if model_path is not None:
        mp = Path(model_path)
    elif prefer_66h:
        if (_RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx").is_file():
            mp = _RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx"
        else:
            mp = DEFAULT_STUDENT_66H_ONNX_MODEL
    elif (_RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_43h.onnx").is_file():
        mp = _RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_43h.onnx"
    else:
        mp = DEFAULT_STUDENT_ONNX_MODEL

    if meta_path is not None:
        jp = Path(meta_path)
    elif model_path is not None and (mp.parent / f"{mp.stem}_meta.json").is_file():
        jp = mp.parent / f"{mp.stem}_meta.json"
    elif prefer_66h:
        if (_RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json").is_file():
            jp = _RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json"
        else:
            jp = DEFAULT_STUDENT_66H_ONNX_META
    elif (_RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_43h_meta.json").is_file():
        jp = _RUNS_DIR / "student_hybrid_cnn_4ch_stageb_clean_43h_meta.json"
    else:
        jp = DEFAULT_STUDENT_ONNX_META

    return mp, jp


def resolve_student_66h_dag_path(dag_path: str | Path | None = None) -> Path:
    """Resolve the 66-head DAG edges JSON path."""
    if dag_path is not None:
        return Path(dag_path)
    if (_RUNS_DIR / "dag_edges_clean_66h.json").is_file():
        return _RUNS_DIR / "dag_edges_clean_66h.json"
    return DEFAULT_STUDENT_66H_DAG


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


def build_4ch_from_channel0(channel0: np.ndarray, floor: float = REGION_NORM_FLOOR) -> np.ndarray:
    """Construct ``(4, 901)`` Stage B channels from ``channel0`` (shape ``(901,)``).

    Matches the Stage B training/distillation ``build_4ch`` builder:
      ch0: global [0, 1] normalized absorbance
      ch1: Savitzky-Golay 1st derivative (w=11, p=3, delta=4.0, edge/replicate pad)
      ch2: region-normalized absorbance on FP [0:276], DT [276:526], X-H [526:901] (floor=0.05)
      ch3: Savitzky-Golay 2nd derivative (w=11, p=3, delta=4.0, edge/replicate pad)
    """
    ch0 = np.asarray(channel0, dtype=np.float32).ravel()
    if ch0.shape != (901,):
        raise ValueError(f"channel0 must have shape (901,), got {ch0.shape}")
    a_pad = np.pad(ch0, (5, 5), mode="edge")
    ch1 = np.correlate(a_pad, _SG1_KERNEL, mode="valid").astype(np.float32)
    ch3 = np.correlate(a_pad, _SG2_KERNEL, mode="valid").astype(np.float32)
    parts: list[np.ndarray] = []
    for s0, s1 in REGION_SLICES:
        reg = ch0[s0:s1]
        lo = float(np.min(reg))
        hi = float(np.max(reg))
        denom = max(hi - lo, float(floor))
        parts.append(np.clip((reg - lo) / denom, 0.0, 1.0).astype(np.float32))
    ch2 = np.concatenate(parts, axis=0).astype(np.float32)
    return np.stack([ch0, ch1, ch2, ch3], axis=0)


def _resample_normalized_to_channels(wn: np.ndarray, normalized: np.ndarray) -> np.ndarray:
    """Interpolate a sorted, [0, 1]-normalized spectrum onto GRID_CM1 and build 4 channels."""
    channel0 = np.interp(GRID_CM1, wn, normalized)
    channel0[(GRID_CM1 < wn[0]) | (GRID_CM1 > wn[-1])] = 0.0
    # Reference aligned tensors store channel 0 as float16, then cast to float32.
    channel0 = channel0.astype(np.float16).astype(np.float32)
    return build_4ch_from_channel0(channel0)


def prepare_spectrum_channels(
    wn: np.ndarray,
    y: np.ndarray,
    intensity_mode: str = "absorbance",
) -> np.ndarray:
    """Resample a raw spectrum to ``(4, 901)`` channels used by the Stage B student.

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
    """Build ``(4, 901)`` channels from an already-preprocessed ``(wn, y)`` spectrum.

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
    """Zero-PyTorch ONNX Runtime wrapper for ``student_hybrid_cnn_4ch_stageb_clean_43h``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for student_hybrid_cnn_4ch_stageb_clean_43h ONNX inference. "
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
        self.temperatures = np.asarray(
            self.meta.get("temperatures_applied_in_graph") or [1.0] * len(self.label_names),
            dtype=np.float32,
        )
        n_labels = len(self.label_names)
        if n_labels not in (34, 43, 66) or self.thresholds.shape != (n_labels,):
            raise ValueError(
                f"Expected 43, 66 (or legacy 34) label names and matching thresholds, got {n_labels}"
            )
        self.n_heads = n_labels
        if n_labels == 66 and _is_bundled_66h_onnx(mp):
            verify_student_66h_onnx_sha256(mp)

        label_groups = self.meta.get("label_groups") or {}
        head_groups = self.meta.get("head_groups") or {}
        if "family" in label_groups and isinstance(label_groups["family"], (list, tuple)):
            fam_lo, fam_hi = int(label_groups["family"][0]), int(label_groups["family"][1])
            self.family_slice = slice(fam_lo, fam_hi + 1)
            core_grp = label_groups.get("specific_core")
            new_grp = label_groups.get("specific_new")
            new43h_grp = label_groups.get("specific_43h_new9")
            new56h_grp = label_groups.get("specific_56h_new13")
            new66h_grp = label_groups.get("specific_66h_new10")
            spec_start = int(core_grp[0]) if core_grp else fam_hi + 1
            # For 66-head: last index is from new66h_grp; for 43-head: from new_grp or new43h_grp
            if new66h_grp:
                spec_stop = int(new66h_grp[1]) + 1
            elif new_grp:
                spec_stop = int(new_grp[1]) + 1
            elif new43h_grp:
                spec_stop = int(new43h_grp[1]) + 1
            else:
                spec_stop = n_labels
            self.specific_slice = slice(spec_start, spec_stop)
            self.specific_core_slice = (
                slice(int(core_grp[0]), int(core_grp[1]) + 1) if core_grp else slice(spec_start, min(spec_start + 26, spec_stop))
            )
            # Compute new slices for 43h, 56h, 66h blocks
            if new43h_grp:
                self.specific_43h_new_slice = slice(int(new43h_grp[0]), int(new43h_grp[1]) + 1)
            elif new_grp:
                self.specific_43h_new_slice = slice(int(new_grp[0]), int(new_grp[1]) + 1)
            else:
                self.specific_43h_new_slice = slice(self.specific_core_slice.stop, self.specific_core_slice.stop)
            if new56h_grp:
                self.specific_56h_new_slice = slice(int(new56h_grp[0]), int(new56h_grp[1]) + 1)
            else:
                self.specific_56h_new_slice = slice(spec_stop, spec_stop)
            if new66h_grp:
                self.specific_66h_new_slice = slice(int(new66h_grp[0]), int(new66h_grp[1]) + 1)
            else:
                self.specific_66h_new_slice = slice(spec_stop, spec_stop)
            # Legacy alias
            self.specific_new_slice = self.specific_43h_new_slice
        else:
            fam_grp = head_groups.get("family") or {"start": 0, "stop": 8}
            spec_grp = head_groups.get("specific") or {"start": 8, "stop": n_labels}
            self.family_slice = slice(int(fam_grp["start"]), int(fam_grp["stop"]))
            self.specific_slice = slice(int(spec_grp["start"]), int(spec_grp["stop"]))
            self.specific_core_slice = slice(self.specific_slice.start, min(self.specific_slice.start + 26, self.specific_slice.stop))
            self.specific_new_slice = slice(self.specific_core_slice.stop, self.specific_slice.stop)
            self.specific_43h_new_slice = self.specific_new_slice
            self.specific_56h_new_slice = slice(self.specific_slice.stop, self.specific_slice.stop)
            self.specific_66h_new_slice = slice(self.specific_slice.stop, self.specific_slice.stop)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(mp), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._spec_input_name = self.session.get_inputs()[0].name

    def predict_channels(
        self,
        x_spec: np.ndarray,
        x_ev_577: np.ndarray | None = None,
        phase: Any = "unknown",
    ) -> dict[str, Any]:
        """Run inference on ``(4, 901)`` or ``(batch, 4, 901)`` channels.

        Pass ``x_ev_577=None`` (or all zeros) to trigger the baked-in pure-spectral
        passthrough mode inside the ONNX graph.
        """
        x_spec = np.asarray(x_spec, dtype=np.float32)
        if x_spec.ndim == 2:
            x_spec = x_spec[None, ...]
        if x_spec.ndim != 3 or x_spec.shape[1:] != (4, 901):
            raise ValueError(
                f"x_spec must have shape (4, 901) or (batch, 4, 901), got {x_spec.shape}"
            )
        if x_ev_577 is None:
            x_ev = np.zeros((x_spec.shape[0], 577), dtype=np.float32)
        else:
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
                self._spec_input_name: x_spec,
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
        x_ev_577: np.ndarray | None = None,
        phase: Any = "unknown",
        intensity_mode: str = "absorbance",
    ) -> dict[str, Any]:
        """Run ``(wn, y, x_ev_577, phase) ->`` calibrated n-head probabilities.

        Supports 34, 43, or 66 head models. Pass ``x_ev_577=None`` (or zeros) for pure-spectral passthrough.
        """
        channels = prepare_spectrum_channels(wn, y, intensity_mode=intensity_mode)
        return self.predict_channels(channels, x_ev_577, phase)

    def predict_split(
        self,
        wn: np.ndarray,
        y: np.ndarray,
        x_ev_577: np.ndarray | None = None,
        *,
        phase: Any = "unknown",
        intensity_mode: str = "absorbance",
        already_processed: bool = False,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(family_probs_8, specific_probs_35)`` dicts for one spectrum."""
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
    """Load ``student_hybrid_cnn_4ch_stageb_clean_43h`` as ``(family_bundle, specific_bundle)`` dicts.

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
                "model_name": str(student.meta.get("model_name") or "student_hybrid_cnn_4ch_stageb_clean_43h"),
                "format": str(student.meta.get("format") or "onnx_fp32"),
                "feature_set": "spectral_4ch+evidence_v2",
                "feature_dim": 577,
                "n_heads": student.n_heads,
                "label_names": labels,
                "per_label_thresholds": thr_map,
                "ml_score_kind": "calibrated_probability",
            },
        }

    return _make_bundle("family", fam_idx), _make_bundle("specific", spec_idx)


def load_student_66h_onnx_bundles(
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    dag_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load ``student_hybrid_cnn_4ch_stageb_clean_66h_wide`` as ``(family_bundle, specific_bundle, dag_meta)`` dicts.

    Returns the 66-head student bundles and the DAG edges metadata for the 60 verified parent-child edges.
    """
    mp, jp = resolve_student_onnx_paths(model_path, meta_path, prefer_66h=True)
    student = StudentHybridCNNOnnx(model_path=mp, meta_path=jp)
    names = student.label_names
    thresholds = student.thresholds
    temperatures = student.temperatures

    fam_idx = list(range(*student.family_slice.indices(len(names))))
    spec_idx = list(range(*student.specific_slice.indices(len(names))))

    def _make_bundle(kind: str, indices: list[int]) -> dict[str, Any]:
        labels = [names[i] for i in indices]
        thr_map = {names[i]: float(thresholds[i]) for i in indices}
        temp_map = {names[i]: float(temperatures[i]) for i in indices}
        return {
            "backend": "student_onnx_66h",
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
                "model_name": str(student.meta.get("model_name") or "student_hybrid_cnn_4ch_stageb_clean_66h_wide"),
                "format": str(student.meta.get("format") or "onnx_fp32"),
                "feature_set": "spectral_4ch+evidence_v2",
                "feature_dim": 577,
                "n_heads": student.n_heads,
                "label_names": labels,
                "per_label_thresholds": thr_map,
                "per_label_temperatures": temp_map,
                "ml_score_kind": "calibrated_probability",
            },
        }

    # Load DAG edges
    dp = resolve_student_66h_dag_path(dag_path)
    dag_meta: dict[str, Any] = {}
    if dp.is_file():
        dag_meta = json.loads(dp.read_text(encoding="utf-8"))

    return _make_bundle("family", fam_idx), _make_bundle("specific", spec_idx), dag_meta


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_bundled_66h_onnx(model_path: str | Path) -> bool:
    """Return True when ``model_path`` is the shipped 66-head ONNX artifact name."""
    return Path(model_path).name == DEFAULT_STUDENT_66H_ONNX_MODEL.name


def verify_student_66h_onnx_sha256(model_path: str | Path | None = None) -> str:
    """Verify the bundled 66-head ONNX SHA-256 and return the digest."""
    mp = Path(model_path) if model_path is not None else resolve_student_onnx_paths(prefer_66h=True)[0]
    check_not_lfs_pointer(mp)
    digest = sha256_file(mp)
    if digest != STUDENT_66H_ONNX_SHA256:
        raise ValueError(
            f"66-head ONNX SHA-256 mismatch for {mp.name}: got {digest}, expected {STUDENT_66H_ONNX_SHA256}"
        )
    return digest


def load_dag_edges_66h(dag_path: str | Path | None = None) -> list[tuple[str, str]]:
    """Load the 60 verified DAG edges as (child_label, parent_label) tuples."""
    dp = resolve_student_66h_dag_path(dag_path)
    if not dp.is_file():
        return []
    dag = json.loads(dp.read_text(encoding="utf-8"))
    label_names = dag.get("label_names") or []
    edges: list[tuple[str, str]] = []
    for edge in dag.get("edges") or []:
        child_idx = edge.get("child_idx")
        parent_idx = edge.get("parent_idx")
        child = edge.get("child") or (label_names[child_idx] if child_idx is not None and child_idx < len(label_names) else None)
        parent = edge.get("parent") or (label_names[parent_idx] if parent_idx is not None and parent_idx < len(label_names) else None)
        if child and parent:
            edges.append((str(child), str(parent)))
    return edges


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

    if bool(md.get("pure_spectral", False)):
        x_ev: np.ndarray | None = None
    else:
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
