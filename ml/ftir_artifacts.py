"""
Atmospheric / baseline / noise artifact hints for evidence-first FTIR (v3 guardrails).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Saturation / clipping -------------------------------------------------------
# ``load_processed_spectrum`` min-max normalizes every spectrum to [0, 1], so the
# processed peak is 1.0 by construction. A normalized trace is therefore judged
# saturated only when its global maximum is a flat plateau (genuine clipping),
# never because ``y_max`` is close to 1.0.
_NORMALIZED_MIN_TOL = 0.05
_NORMALIZED_MAX_TOL = 0.02
# Raw (un-normalized) absorbance at or above this level transmits <= 1 % and is
# treated as detector-limited.
RAW_SATURATION_ABSORBANCE = 2.0
# Flat-top plateau: consecutive points within this fraction of the span below the
# global maximum, with point-to-point steps no larger than the step tolerance.
_PLATEAU_LEVEL_TOL = 0.002
_PLATEAU_STEP_TOL = 0.0005
_PLATEAU_MIN_POINTS = 3

# High-frequency noise ----------------------------------------------------------
# Robust noise sigma estimated from the second difference (MAD), divided by the
# min-max span so the score is scale independent. Clean bundled NIST examples
# score <= 0.0004 after preprocessing; Gaussian noise at SNR 25 scores >= 0.004
# even after Savitzky-Golay smoothing (>= 0.03 when added to a processed trace).
HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD = 0.002
# Artifact flags that are reported to users but are not columns of the trained
# evidence feature layout (keeps bundled-model feature vectors unchanged).
REPORT_ONLY_ARTIFACT_FLAGS: frozenset[str] = frozenset({"high_frequency_noise"})


def looks_minmax_normalized(absorbance: np.ndarray) -> bool:
    """True when a trace spans approximately [0, 1] (min-max normalized output)."""
    y = np.asarray(absorbance, dtype=float).reshape(-1)
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return False
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    if hi <= lo:
        return False
    return abs(lo) <= _NORMALIZED_MIN_TOL and abs(hi - 1.0) <= _NORMALIZED_MAX_TOL


def flat_top_plateau_points(absorbance: np.ndarray) -> int:
    """
    Longest run of consecutive points pinned flat at the global maximum.

    A point belongs to the plateau when it lies within ``_PLATEAU_LEVEL_TOL`` of
    the span below the maximum and successive plateau points differ by at most
    ``_PLATEAU_STEP_TOL`` of the span. A sharp peak that merely reaches the
    maximum contributes a run of one or two points.
    """
    y = np.asarray(absorbance, dtype=float).reshape(-1)
    finite = y[np.isfinite(y)]
    if y.size < _PLATEAU_MIN_POINTS or finite.size == 0:
        return 0
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return 0
    level = hi - _PLATEAU_LEVEL_TOL * span
    step = _PLATEAU_STEP_TOL * span
    best = 1
    run = 0
    prev = math.nan
    for v in y:
        if np.isfinite(v) and v >= level:
            if run > 0 and abs(float(v) - prev) <= step:
                run += 1
            else:
                run = 1
            best = max(best, run)
            prev = float(v)
        else:
            run = 0
            prev = math.nan
    return int(best)


def estimate_high_frequency_noise(absorbance: np.ndarray) -> dict[str, float | None]:
    """
    Robust high-frequency noise estimate, normalized to the peak-to-baseline span.

    ``noise_sigma`` is ``1.4826 * MAD(diff(y, 2)) / sqrt(6) / span``; ``snr`` is
    its reciprocal (``None`` when the noise estimate is zero).
    """
    y = np.asarray(absorbance, dtype=float).reshape(-1)
    y = y[np.isfinite(y)]
    if y.size < 8:
        return {"noise_sigma": 0.0, "snr": None}
    span = float(np.max(y) - np.min(y))
    if span <= 0:
        return {"noise_sigma": 0.0, "snr": None}
    d2 = np.diff(y / span, n=2)
    sigma = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / math.sqrt(6.0))
    snr = (1.0 / sigma) if sigma > 0 else None
    return {"noise_sigma": sigma, "snr": snr}


def _raw_saturation_reasons(raw: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    finite = raw[np.isfinite(raw)]
    hi = float(np.max(finite)) if finite.size else math.nan
    plateau = flat_top_plateau_points(raw)
    reasons: list[str] = []
    if np.isfinite(hi) and hi >= RAW_SATURATION_ABSORBANCE:
        reasons.append(f"raw_absorbance_max:{hi:.3f}")
    if plateau >= _PLATEAU_MIN_POINTS:
        reasons.append(f"raw_flat_top_plateau:{plateau}_points")
    info = {
        "raw_absorbance_max": hi if np.isfinite(hi) else None,
        "raw_flat_top_plateau_points": plateau,
    }
    return reasons, info


def assess_saturation(
    absorbance: np.ndarray,
    *,
    raw_absorbance: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Decide whether ``possible_saturation`` should be raised.

    * Raw / un-normalized absorbance: saturated when the maximum is at least
      ``RAW_SATURATION_ABSORBANCE`` or the maximum is a flat clipped plateau.
    * Min-max normalized traces (maximum 1.0 by construction): saturated only
      when the global maximum is a flat clipped plateau.
    * When the pre-normalization ``raw_absorbance`` is supplied, it is checked
      with the raw rules as well.
    """
    y = np.asarray(absorbance, dtype=float).reshape(-1)
    finite = y[np.isfinite(y)]
    hi = float(np.max(finite)) if finite.size else math.nan
    normalized = looks_minmax_normalized(y)
    plateau = flat_top_plateau_points(y)
    reasons: list[str] = []
    if plateau >= _PLATEAU_MIN_POINTS:
        reasons.append(f"flat_top_plateau:{plateau}_points")
    if not normalized and np.isfinite(hi) and hi >= RAW_SATURATION_ABSORBANCE:
        reasons.append(f"raw_absorbance_max:{hi:.3f}")

    out: dict[str, Any] = {
        "saturated": False,
        "input_scale": "minmax_normalized" if normalized else "raw",
        "absorbance_max": hi if np.isfinite(hi) else None,
        "flat_top_plateau_points": plateau,
    }
    if raw_absorbance is not None:
        raw = np.asarray(raw_absorbance, dtype=float).reshape(-1)
        raw_reasons, raw_info = _raw_saturation_reasons(raw)
        reasons.extend(raw_reasons)
        out.update(raw_info)
    out["saturated"] = bool(reasons)
    out["reasons"] = reasons
    return out


def detect_spectral_artifacts(
    wavenumber: np.ndarray,
    absorbance: np.ndarray,
    evidence: dict[str, Any],
    *,
    measurement: dict[str, Any] | None = None,
    raw_absorbance: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Return flags + human-readable cautions. Soft signals only — no hard zeroing here.

    ``raw_absorbance`` is the optional pre-normalization absorbance trace; when
    given it is used for the raw saturation checks.
    """
    wn = np.asarray(wavenumber, dtype=float).reshape(-1)
    y = np.asarray(absorbance, dtype=float).reshape(-1)
    order = np.argsort(wn)
    wn, y = wn[order], y[order]
    y_max = float(np.nanmax(y)) if y.size else 0.0
    regions = evidence.get("regions") or {}
    oh = regions.get("oh_nh_broad", {})
    fp = regions.get("fingerprint", {})
    nit = regions.get("nitrile", {})

    meas = measurement or evidence.get("measurement") or {}
    is_atr = bool(meas.get("is_atr")) or str(meas.get("mode") or "").upper() == "ATR"
    atr_aware = bool(meas.get("atr_aware", is_atr))

    flags: dict[str, bool] = {
        "water_vapor_or_moisture_like": False,
        "co2_region_elevated": False,
        "fingerprint_crowding": False,
        "atr_crystal_fingerprint_overlap": False,
        "possible_baseline_artifact": False,
        "possible_edge_artifact": False,
        "possible_saturation": False,
        "weak_nitrile_region_spike": False,
        "high_frequency_noise": False,
    }
    cautions: list[str] = []

    # Measure moisture O–H broadness strictly above 3150 cm⁻¹ so sharp 2850–2965 cm⁻¹
    # aliphatic C–H stretches never trigger a false moisture flag.
    m_oh_hi = (wn > 3150.0) & (wn <= 3700.0)
    if np.any(m_oh_hi) and y_max > 0:
        seg_oh = y[m_oh_hi]
        oh_mean = float(np.nanmean(seg_oh))
        oh_std = float(np.nanstd(seg_oh))
        broad = float(oh_std / (oh_mean + 1e-9)) if oh_mean > 1e-9 else 0.0
        oh_rel = float(np.nanmax(seg_oh) / (y_max + 1e-9))
    else:
        broad = 0.0
        oh_rel = 0.0
    if broad > 0.55 and oh_rel > 0.35:
        flags["water_vapor_or_moisture_like"] = True
        cautions.append(
            "Broad O–H / H-bond envelope resembles moisture / water vapor interference; "
            "do not assign alcohol/phenol/acid from this region alone."
        )

    # CO2 doublet region ~2300–2400 often shows atmospheric lines in some instruments
    co2_lo, co2_hi = 2280.0, 2400.0
    m_co2 = (wn >= co2_lo) & (wn <= co2_hi)
    if np.any(m_co2):
        seg = y[m_co2]
        co2_rel = float(np.nanmax(seg) / (y_max + 1e-9)) if y_max > 0 else 0.0
        if co2_rel > 0.18:
            flags["co2_region_elevated"] = True
            cautions.append(
                "Elevated signal in CO₂ / atmospheric region — avoid nitrile vs alkyne calls from weak 2200–2260 cm⁻¹ spikes alone."
            )

    fp_rel = float(fp.get("rel_max", 0) or 0)
    c_o = regions.get("c_o_stretch", {})
    c_o_rel = float(c_o.get("rel_max", 0) or 0)
    # Require genuine multi-peak crowding in 900–1400 cm⁻¹ rather than a single
    # dominant diagnostic ester/ether C–O band (e.g. ~1240 cm⁻¹).
    ev_peaks = evidence.get("peaks")
    fp_mean = float(fp.get("mean", 0) or 0)
    fp_max_val = float(fp.get("max", 0) or 0)
    fp_fill = float(fp_mean / (fp_max_val + 1e-9)) if fp_max_val > 1e-9 else 0.0
    if isinstance(ev_peaks, list) and ev_peaks:
        fp_mod_peaks = [
            pk
            for pk in ev_peaks
            if 900.0 <= float(pk.get("wn_cm1", pk.get("wn", 0)) or 0) <= 1400.0
            and float(pk.get("rel_height", pk.get("height", 0)) or 0) >= 0.22
        ]
        fp_strong_peaks = [
            pk
            for pk in fp_mod_peaks
            if float(pk.get("rel_height", pk.get("height", 0)) or 0) >= 0.35
        ]
        is_crowded = len(fp_mod_peaks) >= 3 or (len(fp_strong_peaks) >= 2 and fp_fill >= 0.22)
    else:
        is_crowded = fp_fill >= 0.25 or fp_max_val <= 1e-9
    if fp_rel > 0.55 and c_o_rel > 0.35 and is_crowded:
        flags["fingerprint_crowding"] = True
        cautions.append(
            "Dense fingerprint / C–O overlap — siloxane vs ether vs ester requires paired evidence, not one band."
        )

    # ATR crystal / contact / fingerprint overlap (interpretation only — no spectral correction)
    if atr_aware and is_atr:
        flags["atr_crystal_fingerprint_overlap"] = True
        atr_msg = (
            "ATR-sensitive overlap region: crystal/contact/fingerprint effects can mimic Si–O / Si–O–Si "
            "or organic C–O bands; organosilicon requires paired silicon evidence."
        )
        if atr_msg not in cautions:
            cautions.append(atr_msg)

    # Baseline tilt proxy: difference of endpoints vs median
    if wn.size > 40:
        left = float(np.nanmean(y[:20]))
        right = float(np.nanmean(y[-20:]))
        mid = float(np.nanmedian(y))
        tilt = abs(left - right) / (abs(mid) + 1e-6)
        if tilt > 0.35:
            flags["possible_baseline_artifact"] = True
            cautions.append("Possible baseline tilt / offset; peak heights relative to local baseline may be biased.")

    # Saturation / clipping. Normalized traces peak at 1.0 by construction, so only
    # a flat clipped plateau (or raw detector-limited absorbance) counts.
    saturation = assess_saturation(y, raw_absorbance=raw_absorbance)
    if saturation["saturated"]:
        flags["possible_saturation"] = True
        cautions.append(
            "Possible saturation or clipped absorbance — peak intensities are unreliable "
            f"({', '.join(saturation['reasons'])})."
        )

    if wn.size > 10:
        span = float(wn.max() - wn.min())
        if span < 700:
            flags["possible_edge_artifact"] = True
            cautions.append("Narrow spectral span — edge features may be truncated.")

    # Isolated nitrile-region spike without regional context
    nit_rel = float(nit.get("rel_max", 0) or 0)
    peaks = evidence.get("peaks") or []
    in_nit = [p for p in peaks if 2200 <= float(p.get("wn_cm1", 0)) <= 2265]
    if in_nit and nit_rel < 0.12:
        flags["weak_nitrile_region_spike"] = True
        cautions.append(
            "Weak nitrile-region peak with low regional envelope — treat nitrile / terminal alkyne as tentative."
        )

    # High-frequency noise / low SNR (scale independent)
    noise = estimate_high_frequency_noise(y)
    sigma = float(noise["noise_sigma"] or 0.0)
    if sigma >= HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD:
        flags["high_frequency_noise"] = True
        snr_txt = f", estimated SNR ≈ {noise['snr']:.0f}" if noise["snr"] is not None else ""
        cautions.append(
            "High-frequency noise / low SNR "
            f"(noise sigma {sigma:.4f} of peak span{snr_txt}; threshold "
            f"{HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD:g}) — weak bands and peak shapes may be unreliable."
        )

    return {
        "flags": flags,
        "cautions": cautions[:12],
        "summary": ", ".join(k for k, v in flags.items() if v) or "none",
        "metrics": {
            "saturation": saturation,
            "high_frequency_noise_sigma": sigma,
            "estimated_snr": noise["snr"],
            "high_frequency_noise_threshold": HIGH_FREQUENCY_NOISE_SIGMA_THRESHOLD,
        },
    }
