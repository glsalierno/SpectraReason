"""
Front-facing consensus presentation: professional labels, ambiguity-aware filtering.

Debug/audit reports keep raw ontology keys and confidence classes.
"""

from __future__ import annotations

import re
from typing import Any

from reports.kronecker_pi_layout import _esc, _truncate
from reports.product_v1_report import chemistry_label

MARKER_CONSENSUS_TABLE = "<!-- report-feature:consensus-interpretation-table -->"

# Standalone local motifs hidden from front consensus / key evidence (unless nitro supported).
_FRONT_HIDE_LOCAL_STANDALONE = frozenset(
    {
        "NO2_asym_region",
        "NO2_sym_region",
        "C_O_fingerprint_region",
        "carbonyl_region",
        "broad_OH_NH_region",
        "nitrile_alkyne_region",
        "CH_stretch_region",
        "aliphatic_CH_region",
        "aromatic_CH_region",
        "upper_mid_activity_region",
        "nh_ch_transition_region",
        "fingerprint_crowding_region",
        "Si_O_overlap_region",
        "amide_II_region",
        "enamine_region",
        "heterocyclic_N_O_region",
        "n_oxide_confounded_region",
        "aromatic_CC_region",
    }
)

_FRONT_AMBIGUITY_MOTIFS = frozenset(
    {
        "N_O_NO2_overlap",
        "n_oxide_confounded_region",
        "heterocyclic_N_O_region",
        "heterocyclic_N_oxide",
        "pyrrole_N_oxide_like",
        "amide_II_region",
        "enamine_region",
        "Si_O_overlap_region",
        "fingerprint_C_O_or_Si_O_overlap",
    }
)

_FRONT_DISPLAY_NAMES: dict[str, str] = {
    "nitro": "Nitro",
    "NO2_asym_region": "N–O / NO₂ overlap region",
    "NO2_sym_region": "N–O / NO₂ overlap region",
    "N_O_NO2_overlap": "N–O / NO₂ overlap",
    "heterocyclic_N_O_region": "Heterocyclic N–O / N-oxide-like",
    "heterocyclic_N_oxide": "Heterocyclic N–O / N-oxide-like",
    "pyrrole_N_oxide_like": "Pyrrole N-oxide-like",
    "n_oxide_confounded_region": "N–O / NO₂ overlap",
    "amide": "Amide",
    "amide_II_region": "Amide II / enamine / pyrrole-like overlap",
    "secondary_amine": "Secondary amine",
    "pyrrole_like_NH": "Pyrrole-like N–H",
    "enamine_region": "Enamine / C=C–N overlap",
    "C_O_fingerprint_region": "C–O / fingerprint activity",
    "fingerprint_C_O_or_Si_O_overlap": "C–O / Si–O overlap",
    "aromatic_CC_region": "Aromatic / heteroaromatic ring modes",
    "heteroaromatic": "Heteroaromatic",
    "aromatic": "Aromatic",
    "ether": "Ether",
    "aryl_ether": "Aryl ether",
    "siloxane": "Siloxane (ATR-sensitive)",
    "phenol": "Phenol",
    "alcohol": "Alcohol",
}


def front_display_name(lab: str, pipeline: dict[str, Any], ent: dict[str, Any] | None = None) -> str:
    lb = str(lab)
    if lb in _FRONT_DISPLAY_NAMES:
        return _FRONT_DISPLAY_NAMES[lb]
    if lb.endswith("_region"):
        base = lb.replace("_region", "").replace("_", " ")
        return f"{base.replace('c o', 'C–O')} region activity"
    return chemistry_label(lb, pipeline, ent)


def nitro_is_supported(pipeline: dict[str, Any]) -> bool:
    ent = ((pipeline.get("rule_assignments") or {}).get("assignments") or {}).get("nitro") or {}
    if not isinstance(ent, dict):
        return False
    sc = float(ent.get("score", 0) or 0)
    cc = str(ent.get("confidence_class") or "").lower()
    ec = str(ent.get("evidence_completeness") or "").lower()
    if sc < 0.38:
        return False
    if cc in ("local_possible", "local_motif_only", "overlap_limited", "not_supported"):
        return False
    if ec in ("single_band", "partial"):
        return False
    return cc in ("very_strong", "strong", "supported") and ec == "complete"


# --- Front-report evidence guards (v1.0.1) -------------------------------------
# Several library windows overlap: aromatic ring stretches (1450-1600 cm-1) fall
# inside the amide II / NO2 asymmetric windows, and conjugated carbonyls near
# 1660-1690 cm-1 fall inside the alkene C=C and "amide I" windows. The guards
# below keep the front summary from presenting such overlap as supported
# chemistry. They only change front-facing presentation; rule scores and the
# feature vectors used by the advisory models are untouched.

_N_RING_OVERLAP_BANDS = frozenset({"nitro_asym", "nitro_sym", "amide_ii"})
_N_STRETCH_BANDS = ("amine_nh", "amine_nh2", "amide_nh", "pyrrole_nh", "cyclic_amine_nh")
_N_STRETCH_MIN_SUPPORT = 0.35
_CARBONYL_BANDS = ("carboxylic_co", "ketone_co", "ester_co", "aldehyde_co", "amide_co", "urethane_co", "carbonate_co")
_CARBONYL_PEAK_TOL_CM1 = 2.0
_CARBONYL_DOMINANT_FRACTION = 0.5
_FRONT_NH_CORROBORATED_SPECIFICS = frozenset(
    {"urethane", "primary_amine", "secondary_amine", "aliphatic_amine", "aniline_like_amine", "cyclic_amine"}
)


def _band_matches(pipeline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m in (pipeline.get("evidence") or {}).get("band_matches") or []:
        if isinstance(m, dict) and m.get("band_id"):
            out[str(m["band_id"])] = m
    return out


def _band_support(matches: dict[str, dict[str, Any]], band_id: str) -> float:
    m = matches.get(band_id) or {}
    if not m.get("matched"):
        return 0.0
    try:
        return float(m.get("support_score", m.get("peak_support", 0.0)) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _band_peaks(matches: dict[str, dict[str, Any]], band_id: str) -> list[tuple[float, float]]:
    m = matches.get(band_id) or {}
    if not m.get("matched"):
        return []
    peaks: list[tuple[float, float]] = []
    for pk in m.get("peaks_near") or []:
        try:
            peaks.append((float(pk.get("wn_cm1")), float(pk.get("rel_height", pk.get("height", 0.0)) or 0.0)))
        except (TypeError, ValueError):
            continue
    return peaks


def nitrogen_stretch_corroborated(pipeline: dict[str, Any]) -> bool:
    """True when a primary nitrogen band (N-H stretch, nitrile, or paired nitro) is present."""
    matches = _band_matches(pipeline)
    if any(_band_support(matches, b) >= _N_STRETCH_MIN_SUPPORT for b in _N_STRETCH_BANDS):
        return True
    nitrile = matches.get("nitrile_cn") or {}
    if nitrile.get("matched") and _band_support(matches, "nitrile_cn") >= 0.45:
        return True
    if nitro_is_supported(pipeline):
        return True
    # A nitrogen-family row whose own evidence is an N-H stretch is itself corroboration.
    assigns = (pipeline.get("rule_assignments") or {}).get("assignments") or {}
    n_ent = assigns.get("nitrogen_containing") or {}
    n_ids = {str(b) for b in n_ent.get("supporting_band_ids") or []}
    n_cc = str(n_ent.get("confidence_class") or "").lower()
    return bool(n_ids & set(_N_STRETCH_BANDS)) and n_cc in ("very_strong", "strong", "supported")


def nitrogen_family_from_ring_overlap_only(ent: dict[str, Any], pipeline: dict[str, Any]) -> bool:
    """nitrogen_containing supported only by amide II / NO2 windows that coincide with ring stretches."""
    ids = {str(b) for b in ent.get("supporting_band_ids") or []}
    if not ids or not ids <= _N_RING_OVERLAP_BANDS:
        return False
    return not nitrogen_stretch_corroborated(pipeline)


def _carbonyl_peak_positions(matches: dict[str, dict[str, Any]]) -> list[float]:
    pos: list[float] = []
    for b in _CARBONYL_BANDS:
        if _band_support(matches, b) >= _CARBONYL_DOMINANT_FRACTION:
            pos.extend(w for w, _h in _band_peaks(matches, b))
    return pos


def hydroxy_family_from_ch_stretch_only(ent: dict[str, Any], pipeline: dict[str, Any]) -> bool:
    """hydroxy_containing supported only by the acid O-H window picking up aromatic C-H stretches (>= 3000 cm-1)."""
    ids = {str(b) for b in ent.get("supporting_band_ids") or []}
    if "acid_oh_broad" not in ids or ids & {"broad_oh", "alcohol_oh", "phenol_oh"}:
        return False
    peaks = _band_peaks(_band_matches(pipeline), "acid_oh_broad")
    if not peaks:
        return False
    top_h = max(h for _w, h in peaks)
    significant = [w for w, h in peaks if h >= 0.25 * top_h]
    return bool(significant) and all(w >= 3000.0 for w in significant)


def alkene_band_is_carbonyl(pipeline: dict[str, Any]) -> bool:
    """True when the dominant peak in the alkene C=C window is itself a strong carbonyl band."""
    matches = _band_matches(pipeline)
    alk = _band_peaks(matches, "alkene_cc")
    if not alk:
        return False
    top_h = max(h for _w, h in alk)
    if top_h < _CARBONYL_DOMINANT_FRACTION:
        return False
    carbonyl = _carbonyl_peak_positions(matches)
    if not carbonyl:
        return False
    dominant = [w for w, h in alk if h >= 0.9 * top_h]
    if all(any(abs(w - c) <= _CARBONYL_PEAK_TOL_CM1 for c in carbonyl) for w in dominant):
        return True
    return False


def alkene_band_is_aromatic_ring(pipeline: dict[str, Any]) -> bool:
    """True when the dominant alkene-window peak is an aromatic ring stretch at or below 1620 cm-1."""
    matches = _band_matches(pipeline)
    alk = _band_peaks(matches, "alkene_cc")
    ring = [w for w, _h in _band_peaks(matches, "aromatic_cc")]
    if not alk or not ring:
        return False
    top_h = max(h for _w, h in alk)
    dominant = [w for w, h in alk if h >= 0.9 * top_h]
    return all(
        w <= 1620.0 and any(abs(w - r) <= _CARBONYL_PEAK_TOL_CM1 for r in ring) for w in dominant
    )


def alkene_band_explained_by_overlap(pipeline: dict[str, Any]) -> bool:
    return alkene_band_is_carbonyl(pipeline) or alkene_band_is_aromatic_ring(pipeline)


def carbonyl_family_amide_label_unsupported(pipeline: dict[str, Any]) -> bool:
    """Carbonyl family evidence labelled "amide I" although the amide assignment itself is not supported."""
    assigns = (pipeline.get("rule_assignments") or {}).get("assignments") or {}
    amide = assigns.get("amide") or {}
    amide_ok = str(amide.get("confidence_class") or "").lower() in ("very_strong", "strong", "supported")
    return not amide_ok


def front_evidence_phrase(phrase: str, pipeline: dict[str, Any], lab: str) -> str:
    """Relabel overlap-window evidence with chemically neutral wording for front readers."""
    text = str(phrase)
    if lab == "carbonyl_containing" and "amide I" in text and carbonyl_family_amide_label_unsupported(pipeline):
        text = text.replace("amide I", "C=O stretch (carbonyl region)")
    if lab == "nitrogen_containing" and nitrogen_stretch_corroborated(pipeline):
        matches = _band_matches(pipeline)
        nh = max((_band_support(matches, b) for b in _N_STRETCH_BANDS), default=0.0)
        if nh >= _N_STRETCH_MIN_SUPPORT and ("NO₂ asymmetric" in text or "amide II" in text):
            nh_peaks = [w for b in _N_STRETCH_BANDS for w, _h in _band_peaks(matches, b)]
            where = f"near {max(nh_peaks):.0f} cm⁻¹" if nh_peaks else "in 3200-3500 cm⁻¹"
            text = f"N-H stretch {where}"
    if lab == "aromatic_system" and "heteroaromatic" in text and not nitrogen_stretch_corroborated(pipeline):
        text = text.replace("heteroaromatic ring modes", "aromatic / ring modes")
    return text


def professional_confidence_label(ent: dict[str, Any], pipeline: dict[str, Any], lab: str) -> str:
    """Human-readable confidence for front-facing tables (not raw ontology)."""
    cc = str(ent.get("confidence_class") or "").lower()
    ec = str(ent.get("evidence_completeness") or "").lower()
    oc = str(ent.get("ontology_category") or "").lower()
    sc = float(ent.get("score", 0) or 0)
    if lab == "nitro" and not nitro_is_supported(pipeline):
        return "Insufficient evidence"
    if oc == "local_motif" or cc in ("local_possible", "local_motif_only"):
        return "Local overlap only"
    if cc == "overlap_limited" or ec == "single_band":
        return "Supported with overlap"
    if cc == "very_strong":
        return "Very strong match"
    if cc == "strong" and ec == "complete":
        return "Strong match"
    if cc == "band_match_only":
        return "Band match only"
    if cc == "supported":
        return "Supported" if ec == "complete" else "Supported with overlap"
    if cc == "tentative":
        return "Tentative subclass"
    if sc < 0.2:
        return "Insufficient evidence"
    return "Supported with overlap"


def should_show_front_consensus_row(lab: str, ent: dict[str, Any], pipeline: dict[str, Any]) -> bool:
    """Filter rows for front consensus / key evidence."""
    if not isinstance(ent, dict):
        return False
    lb = str(lab)
    oc = str(ent.get("ontology_category") or "").lower()
    cc = str(ent.get("confidence_class") or "").lower()
    sc = float(ent.get("score", 0) or 0)
    if sc < 0.18 and lb not in _FRONT_AMBIGUITY_MOTIFS:
        return False
    if cc == "not_supported" and sc < 0.25:
        return False
    if lb in ("NO2_asym_region", "NO2_sym_region"):
        return False
    if lb == "nitro":
        return nitro_is_supported(pipeline)
    if lb == "amide" and cc in ("overlap_limited", "local_possible", "tentative"):
        return False
    if lb in _FRONT_HIDE_LOCAL_STANDALONE:
        return False
    if oc == "local_motif" and lb not in _FRONT_AMBIGUITY_MOTIFS:
        return False
    if oc == "artifact":
        return False
    if lb.endswith("_region") and oc == "local_motif":
        return False
    if lb == "nitrogen_containing" and nitrogen_family_from_ring_overlap_only(ent, pipeline):
        return False
    if lb in ("alkene", "unsaturation_possible") and alkene_band_explained_by_overlap(pipeline):
        return False
    if lb == "hydroxy_containing" and hydroxy_family_from_ch_stretch_only(ent, pipeline):
        return False
    if lb in _FRONT_NH_CORROBORATED_SPECIFICS and not nitrogen_stretch_corroborated(pipeline):
        return False
    return True


def collect_front_ambiguities(pipeline: dict[str, Any], *, max_items: int = 5) -> list[str]:
    """Concise ambiguity / confounder lines for consensus table."""
    assigns = (pipeline.get("rule_assignments") or {}).get("assignments") or {}
    items: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        t = text.strip()
        if t and t not in seen:
            seen.add(t)
            items.append(t)

    if not nitro_is_supported(pipeline):
        asym = float((assigns.get("NO2_asym_region") or {}).get("score", 0) or 0)
        sym = float((assigns.get("NO2_sym_region") or {}).get("score", 0) or 0)
        if asym >= 0.15 or sym >= 0.12:
            _add("N–O / NO₂ overlap (paired nitro bands not confirmed)")

    mid = max(
        float((assigns.get("heterocyclic_N_O_region") or {}).get("score", 0) or 0),
        float((assigns.get("heterocyclic_N_oxide") or {}).get("score", 0) or 0),
        float((assigns.get("pyrrole_N_oxide_like") or {}).get("score", 0) or 0),
        float((assigns.get("N_O_NO2_overlap") or {}).get("score", 0) or 0),
    )
    if mid >= 0.15:
        _add("Heterocyclic N–O / N-oxide-like overlap (1250–1650 cm⁻¹)")

    amide_sc = float((assigns.get("amide") or {}).get("score", 0) or 0)
    amide_ii = float((assigns.get("amide_II_region") or {}).get("score", 0) or 0)
    if amide_ii >= 0.15 and (amide_sc < 0.35 or str((assigns.get("amide") or {}).get("confidence_class")) in (
        "tentative",
        "local_possible",
        "overlap_limited",
    )):
        _add("Amide II / enamine / pyrrole-like overlap")

    enamine = float((assigns.get("enamine_region") or {}).get("score", 0) or 0)
    if enamine >= 0.15:
        _add("Enamine / C=C–N modes in mid-IR")

    sio = float((assigns.get("Si_O_overlap_region") or {}).get("score", 0) or 0)
    co = float((assigns.get("ether") or {}).get("score", 0) or 0)
    if sio >= 0.15 or (co >= 0.2 and float((assigns.get("siloxane") or {}).get("score", 0) or 0) >= 0.15):
        _add("C–O / Si–O fingerprint overlap")

    for amb in (pipeline.get("rule_assignments") or {}).get("ambiguity_labels") or []:
        if isinstance(amb, dict):
            title = str(amb.get("title") or "")
            if title and "NO₂" not in title.upper() and "nitro" not in title.lower():
                _add(title[:90])
        if len(items) >= max_items:
            break

    return items[:max_items]


def build_consensus_interpretation_text(pipeline: dict[str, Any], *, ml_enabled: bool) -> str:
    """Prose consensus for spectrum card and batch table."""
    from reports.front_facing_report import spectrum_quality_limited

    limited, lim_msg = spectrum_quality_limited(pipeline)
    if limited:
        return (
            f"This spectrum has limited reliable assignment. {lim_msg} "
            "Review the plot and technical details for band-level context."
        )

    assigns = (pipeline.get("rule_assignments") or {}).get("assignments") or {}
    from reports.v4_evidence_report import evidence_ranked_assignments

    ranked = [
        (lab, ent)
        for lab, ent in evidence_ranked_assignments(pipeline, top_n=14)
        if should_show_front_consensus_row(lab, ent, pipeline)
    ]

    lead_parts: list[str] = []
    for lab, ent in ranked[:4]:
        disp = front_display_name(lab, pipeline, ent)
        conf = professional_confidence_label(ent, pipeline, lab)
        if conf in ("Very strong match", "Strong match", "Supported", "Supported with overlap"):
            lead_parts.append(disp.lower())
    if not lead_parts:
        # Surface top paired-evidence tentative leader(s) before falling back to generic prose.
        paired_tentative = [
            (lab, ent)
            for lab, ent in ranked
            if (
                float(ent.get("required_evidence_fraction", 0) or 0) >= 1.0
                and len(ent.get("supporting_band_ids") or []) >= 2
                and float(ent.get("score", 0) or 0) >= 0.25
            )
        ]
        fallback_candidates = paired_tentative or [
            (lab, ent) for lab, ent in ranked[:2] if float(ent.get("score", 0) or 0) >= 0.25
        ]
        for lab, ent in fallback_candidates[:2]:
            disp = front_display_name(lab, pipeline, ent)
            lead_parts.append(f"tentative {disp.lower()}")
    if not lead_parts:
        lead_parts.append("tentative organic chemistry (confirm with paired diagnostic bands)")

    parts = [
        f"This spectrum is most consistent with {', '.join(lead_parts[:3])}.",
    ]

    phenol = float((assigns.get("phenol") or {}).get("score", 0) or 0)
    alcohol = float((assigns.get("alcohol") or {}).get("score", 0) or 0)
    acid = assigns.get("carboxylic_acid") or {}
    acid_ids = {str(b) for b in acid.get("supporting_band_ids") or []}
    if (
        float(acid.get("score", 0) or 0) >= 0.3
        and "carboxylic_co" in acid_ids
        and not (phenol >= 0.3 or alcohol >= 0.3)
    ):
        parts.append(
            "Carboxylic acid is a plausible carbonyl subclass: the C=O band is accompanied by "
            "broad O–H absorption in the 2500–3300 cm⁻¹ region."
        )
    elif phenol >= 0.3 or alcohol >= 0.3:
        parts.append("Phenol/alcohol subclassing remains tentative without stronger paired diagnostic bands.")

    if not nitro_is_supported(pipeline):
        asym = float((assigns.get("NO2_asym_region") or {}).get("score", 0) or 0)
        sym = float((assigns.get("NO2_sym_region") or {}).get("score", 0) or 0)
        if asym >= 0.12 or sym >= 0.1:
            if nitrogen_stretch_corroborated(pipeline):
                parts.append(
                    "Bands near 1500 and 1320 cm⁻¹ are better described as N–O/NO₂ overlap "
                    "unless paired nitro evidence is unambiguous."
                )
            else:
                parts.append(
                    "Bands near 1500 and 1320 cm⁻¹ overlap aromatic ring modes and N–O/NO₂ windows; "
                    "without N–H, C≡N, or paired nitro bands they do not support a nitrogen assignment."
                )

    amide_ent = assigns.get("amide") or {}
    if (
        float(amide_ent.get("score", 0) or 0) >= 0.2
        and str(amide_ent.get("confidence_class")) in (
            "tentative",
            "local_possible",
            "overlap_limited",
        )
        and nitrogen_stretch_corroborated(pipeline)
    ):
        parts.append("Amide calls require paired carbonyl and N–H/amide II context.")

    text = " ".join(parts[:4])
    return text[:480] + ("…" if len(text) > 480 else "")


def collect_supported_evidence_phrases(pipeline: dict[str, Any], *, max_phrases: int = 3) -> str:
    from reports.front_facing_report import format_key_spectral_evidence
    from reports.v4_evidence_report import evidence_ranked_assignments

    phrases: list[str] = []
    for lab, ent in evidence_ranked_assignments(pipeline, top_n=16):
        if not should_show_front_consensus_row(lab, ent, pipeline):
            continue
        phrases.append(format_key_spectral_evidence(ent, pipeline, lab))
        if len(phrases) >= max_phrases:
            break
    return "; ".join(phrases) if phrases else "Diagnostic region activity (see plot)"


def build_front_consensus_table_html(*, rows: list[dict[str, Any]], ml_enabled: bool) -> str:
    """Top-of-report consensus table (replaces Summary)."""
    parts = [
        MARKER_CONSENSUS_TABLE,
        "<section id='summary-table' class='summary-table-section product-summary card front-summary consensus-section'>",
        "<h2 class='summary-table-heading'>Consensus interpretation</h2>",
        "<p class='muted small'>Evidence-first consensus; ML is advisory when enabled.</p>",
        "<p class='muted small'>",
        "Local overlap motifs (NO₂ regions, fingerprint windows) appear under ambiguities or technical details, not as standalone supported chemistry.",
        "</p>",
        "<div class='table-scroll summary-table-wrap'>"
        "<table class='tbl tbl-zebra tbl-sticky tbl-summary tbl-front-consensus'><thead><tr>"
        "<th>Spectrum</th>",
        "<th>Consensus interpretation</th>",
        "<th>Supported evidence</th>",
        "<th>Ambiguities / confounders</th>",
        "<th>Confidence</th>",
        "<th></th>",
        "</tr></thead><tbody>",
    ]
    for r in rows:
        pipeline = r.get("_pipeline") or {}
        consensus = build_consensus_interpretation_text(pipeline, ml_enabled=ml_enabled)
        ev = collect_supported_evidence_phrases(pipeline)
        amb = "; ".join(collect_front_ambiguities(pipeline))
        from reports.v4_evidence_report import evidence_ranked_assignments

        conf = "Supported with overlap"
        for lab, ent in evidence_ranked_assignments(pipeline, top_n=8):
            if should_show_front_consensus_row(lab, ent, pipeline):
                c = professional_confidence_label(ent, pipeline, lab)
                if c == "Strong match":
                    conf = c
                    break
                if c in ("Supported", "Supported with overlap"):
                    conf = c
        parts.append(
            f"<tr><td class='td-spectrum'>{_esc(r['name'])}</td>"
            f"<td>{_esc(_truncate(consensus, 200))}</td>"
            f"<td>{_esc(_truncate(ev, 120))}</td>"
            f"<td>{_esc(_truncate(amb or '—', 140))}</td>"
            f"<td>{_esc(conf)}</td>"
            f"<td><a href='#{_esc(r['anchor'])}'>View</a></td></tr>"
        )
    parts.append("</tbody></table></div></section>")
    return "".join(parts)


def build_front_ambiguity_cards_html(pipeline: dict[str, Any], *, anchor: str = "") -> str:
    items = collect_front_ambiguities(pipeline, max_items=4)
    if not items:
        return ""
    lis = "".join(f"<li>{_esc(x)}</li>" for x in items)
    eid = f"{_esc(anchor)}-ambiguity" if anchor else "ambiguity-cards"
    return (
        f"<section class='ambiguity-cards' id='{eid}'>"
        "<h3>Ambiguities &amp; confounders</h3>"
        f"<ul class='caution-front'>{lis}</ul></section>"
    )
