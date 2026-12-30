"""66-head leading-call narrator: prompt builder, 4-layer verifier, and deterministic fallback.

This module provides:
1. 66-head entity vocabulary with longest-first span matching
2. High-confidence calibrated ML specific-head promotion (p >= 0.50 into sentence 1)
3. 4-layer deterministic verifier (wavenumber, entity, status, probability grounding)
4. Leading-call ranking: discriminating specific heads rank ahead of family/background
5. Deterministic fallback narrative guaranteeing 100% verified output
"""

from __future__ import annotations

import json
import re
from typing import Any

from ml.ftir_ontology import BACKGROUND_HEADS_66H, TRAINABLE_66H_V4, TRAINABLE_FAMILY_V4
from ml.student_onnx_infer import infer_phase_from_metadata, load_dag_edges_66h

# System prompt for 66-head LLM narrator
SYSTEM_PROMPT_66H = (
    "You are an FTIR spectroscopy assistant. Write one compact JSON object using ONLY the structured "
    "evidence bundle from the 66-head calibrated ONNX student and classical FTIR rules. Rules: cite only "
    "wavenumbers that appear in matched_peaks or inside matched_bands regions; name only labels copied "
    "exactly from functional_groups[].label, likely_functional_groups, tentative_or_borderline_groups or "
    "matched_bands, and never present a not_supported group as present; copy each group's allowed claim "
    "status exactly and never upgrade it (a group whose agreement_status is ml_only_warning, or whose rule "
    "status is tentative, overlap_limited, local_possible or null, must not get claim status supported or "
    "strong); quote only probabilities and thresholds that appear in the bundle; copy every artifacts.cautions "
    "sentence into artifact_cautions. Output rules: emit minified JSON only, with no markdown code fences, "
    "no prose outside the JSON, and no <think> reasoning. "
    "summary must be one short paragraph of about 80-160 words with three parts in this order: "
    "(1) LEAD with a clear assertion of the most likely functional groups: start the first sentence with "
    "'The most likely functional groups' and name the discriminating groups in primary_call first in their "
    "given order (including high-confidence calibrated specific heads promoted into primary_call, noting "
    "their calibrated probability and rule status if tentative), and mention aliphatic background heads "
    "(alkane, methyl) concisely after discriminating groups as aliphatic backbone when present. Do not open "
    "with doubt or with what is missing. "
    "(2) Then, separately, name secondary or tentative possibilities from qualified_student_calls or "
    "tentative_or_borderline_groups, saying they are tentative, borderline, or limited by the rule status; "
    "never upgrade them. (3) Close with one concise caveat (phase/STATE, overlap, saturation, baseline, or "
    "an ontology boundary such as a sulfite ester not being a sulfonyl) and one concrete confirmatory check. "
    "Use 'most likely' rather than certainty words such as confirmed, definitely, clearly present or proves. "
    "Do not pad, and do not restate the peak list. Do not paste artifact flag names; describe cautions in "
    "ordinary words. claims must be a JSON array of objects with fg_label, status, cited_wavenumbers_cm1 "
    "(array of numbers) and band_ids (array of band_id strings from that group's supporting_band_ids or from "
    "matched_bands[].band_id; use [] if none). confirmatory_next_steps must be a JSON array of 1-3 concise "
    "strings. Allowed status values: strong, supported, tentative, overlap_limited, artifact_limited, "
    "local_possible, not_supported."
)

# Narrative schema version
NARRATIVE_SCHEMA_VERSION = "v1.2.0"

# High-confidence promotion threshold
HIGH_CONF_PROMOTE_PROB = 0.50

# Key discriminating heads (rank ahead of generic)
KEY_HEADS = frozenset({
    "organofluorine", "organochlorine", "organobromine", "organoiodine",
    "sulfonyl", "phosphoryl",
})

# 66-head entity phrase patterns for entity detection
NEW_HEAD_PHRASES: dict[str, tuple[str, ...]] = {
    # 43h new 9
    "alpha_beta_unsaturated_carbonyl": ("alpha beta unsaturated carbonyl", "α β unsaturated carbonyl", "a b unsaturated carbonyl"),
    "aryl_conjugated_carbonyl": ("aryl conjugated carbonyl",),
    "conjugated_diene": ("conjugated diene", "conjugated dienes"),
    "organofluorine": ("organofluorine", "organo fluorine", "organic fluorine"),
    "organochlorine": ("organochlorine", "organo chlorine", "organic chlorine", "organochloride"),
    "organobromine": ("organobromine", "organo bromine", "organic bromine"),
    "organoiodine": ("organoiodine", "organo iodine", "organic iodine"),
    "sulfonyl": ("sulfonyl", "sulphonyl"),
    "phosphoryl": ("phosphoryl",),
    # 56h new 13
    "thioether": ("thioether", "thioethers", "thio ether"),
    "lactam": ("lactam", "lactams"),
    "urea": ("urea", "ureas"),
    "isothiocyanate": ("isothiocyanate", "isothiocyanates"),
    "lactone": ("lactone", "lactones"),
    "thiol": ("thiol", "thiols"),
    "imine": ("imine", "imines"),
    "acyl_halide": ("acyl halide", "acyl halides"),
    "epoxide": ("epoxide", "epoxides"),
    "isocyanate": ("isocyanate", "isocyanates"),
    "oxime": ("oxime", "oximes"),
    "anhydride": ("anhydride", "anhydrides"),
    "pyridine_like_N": ("pyridine like n", "pyridine like nitrogen", "pyridine n"),
    # 66h new 10
    "alkane": ("alkane", "alkanes"),
    "methyl": ("methyl", "methyls"),
    "imide": ("imide", "imides"),
    "hydrazine": ("hydrazine", "hydrazines"),
    "sulfonamide": ("sulfonamide", "sulfonamides", "sulphonamide", "sulphonamides"),
    "thioamide": ("thioamide", "thioamides"),
    "hydrazone": ("hydrazone", "hydrazones"),
    "azo": ("azo",),
    "sulfonic_acid": ("sulfonic acid", "sulfonic acids", "sulphonic acid", "sulphonic acids"),
    "enamine": ("enamine", "enamines"),
}

_ALL_NEW_PHRASES = sorted(
    [p.replace("α", "alpha").replace("β", "beta") for ps in NEW_HEAD_PHRASES.values() for p in ps],
    key=len,
    reverse=True,
)
_NEW_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(r"[\s_\-]+".join(re.escape(w) for w in p.split(" ")) for p in _ALL_NEW_PHRASES)
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)
_NEW_LOOKUP = {
    re.sub(r"\s+", " ", p.replace("_", " ").replace("-", " ").replace("α", "alpha").replace("β", "beta").lower()): lab
    for lab, ps in NEW_HEAD_PHRASES.items()
    for p in ps
}

# Confidence class rankings
CONFIDENCE_CLASSES = ("very_strong", "strong", "supported", "tentative", "overlap_limited", "artifact_limited", "local_possible", "band_match_only", "not_supported")
_STATUS_RANK = {s: i for i, s in enumerate(CONFIDENCE_CLASSES)}

# Regex patterns
_PROB_RE = re.compile(r"(?<![\d.])(0\.\d{1,4}|1\.0{1,4})(?![\d])")
_PCT_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,4})?)\s*%")
_HEDGE_OPEN_RE = re.compile(r"^\W*(no functional group|evidence .{0,40}insufficient|insufficient|there is no|none of)", re.IGNORECASE)
_CERTAINTY_RE = re.compile(r"\b(strong(ly)?|definite(ly)?|confirm(ed|s)?|certain(ly)?|clearly|definitely|proves?|establish(ed|es)?)\b", re.IGNORECASE)
_NEGATION_BEFORE_RE = re.compile(r"\b(not|no|cannot|isn't|aren't|doesn't|don't|never|unlikely|uncertain|unable)\s*$", re.IGNORECASE)
_CAVEAT_RE = re.compile(r"caveat|caution|however|although|though|phase|gas|condensed|overlap|saturat|baseline|crowding|crowded|moisture|limited|ontology|note that|but ", re.IGNORECASE)
_CONFIRM_RE = re.compile(r"confirm|next step|re-measure|remeasure|compare|record|inspect|check|NMR|orthogonal|acquire|collect", re.IGNORECASE)
_WN_RE = re.compile(r"(?<![\d.])((?:[4-9]\d{2}|[1-3]\d{3}|4000)(?:\.\d+)?)(?:\s*(?:cm(?:\^-1|⁻¹|-1)|/cm))?", re.IGNORECASE)
_PEAK_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
_STATUS_WORD_RE = re.compile(
    r"\b(strong(?:ly)?|supported|tentative|overlap[ -]limited|artifact[ -]limited|local[ -]possible|not[ -]supported)\b",
    re.IGNORECASE,
)
_STATUS_WORD_MAP = {
    "strong": "strong",
    "strongly": "strong",
    "supported": "supported",
    "tentative": "tentative",
    "overlap limited": "overlap_limited",
    "overlap-limited": "overlap_limited",
    "artifact limited": "artifact_limited",
    "artifact-limited": "artifact_limited",
    "local possible": "local_possible",
    "local-possible": "local_possible",
    "not supported": "not_supported",
    "not-supported": "not_supported",
}


def _disp(label: str) -> str:
    """Display-friendly label (underscores to spaces)."""
    return str(label).replace("_", " ")


def parse_peak_cm1(value: Any) -> float | None:
    """Parse a numeric wavenumber from a float, dict, or formatted peak string.

    Rule assignments store peaks as strings such as ``\"1451 cm⁻¹\"``. Unparseable
    entries return ``None`` so callers can skip them instead of raising.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        wn = float(value)
        return wn if wn == wn else None  # NaN check
    if isinstance(value, dict):
        for key in ("wn_cm1", "wavenumber", "wn", "center_cm1"):
            if value.get(key) is not None:
                return parse_peak_cm1(value.get(key))
        return None
    text = str(value).strip()
    if not text:
        return None
    match = _PEAK_NUM_RE.search(text)
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_peak_list_cm1(values: Any) -> list[float]:
    """Parse a sequence of peak values, skipping unparseable entries."""
    out: list[float] = []
    if values is None:
        return out
    if isinstance(values, (str, int, float, dict)):
        parsed = parse_peak_cm1(values)
        return [parsed] if parsed is not None else []
    if isinstance(values, (list, tuple)):
        for item in values:
            parsed = parse_peak_cm1(item)
            if parsed is not None:
                out.append(parsed)
    return out


def _student_head_count(pipeline: dict[str, Any], fam: dict[str, Any], spec: dict[str, Any]) -> int | None:
    """Derive the active student head count from pipeline/bundle metadata."""
    raw = pipeline.get("n_heads")
    if raw is not None:
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = 0
        if n > 0:
            return n
    ml = pipeline.get("ml_refinement") or {}
    for block in (ml.get("basic"), ml.get("subtle"), pipeline.get("basic_model"), pipeline.get("subtle_model")):
        if not isinstance(block, dict):
            continue
        meta = block.get("meta") if isinstance(block.get("meta"), dict) else {}
        for candidate in (block.get("n_heads"), meta.get("n_heads"), len(meta.get("label_names") or []) or None):
            if candidate:
                try:
                    n = int(candidate)
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    return n
        student = block.get("student_model")
        n_heads = getattr(student, "n_heads", None)
        if n_heads:
            return int(n_heads)
    counted = len(fam) + len(spec)
    return counted or None


def _phase_from_pipeline(pipeline: dict[str, Any]) -> str:
    """Map pipeline measurement/phase fields onto gas, condensed, or unknown."""
    meas = pipeline.get("measurement") if isinstance(pipeline.get("measurement"), dict) else {}
    evidence = pipeline.get("evidence") if isinstance(pipeline.get("evidence"), dict) else {}
    ev_meas = evidence.get("measurement") if isinstance(evidence.get("measurement"), dict) else {}
    md = pipeline.get("md") if isinstance(pipeline.get("md"), dict) else {}
    candidates = [
        pipeline.get("phase"),
        meas.get("phase"),
        meas.get("state"),
        meas.get("sample_state"),
        ev_meas.get("phase"),
        ev_meas.get("state"),
        md.get("phase"),
        md.get("state"),
        md.get("sample_state"),
        md.get("sample_type"),
    ]
    for val in candidates:
        if val is None:
            continue
        text = str(val).strip()
        if not text:
            continue
        classified = infer_phase_from_metadata({"phase": text, "state": text, "sample_state": text})
        if classified != "unknown":
            return classified
        if text.lower() in {"gas", "condensed", "unknown"}:
            return text.lower()
    inferred = infer_phase_from_metadata({**md, **meas, "measurement_mode": meas.get("mode") or md.get("measurement_mode")})
    if inferred != "unknown":
        return inferred
    if str(meas.get("mode") or "").strip().upper() == "ATR":
        return "condensed"
    return "unknown"


def _head_count_phrase(bundle: dict[str, Any]) -> str:
    """Return ``43-head`` / ``66-head`` (or ``student``) for narrative wording."""
    raw = bundle.get("n_heads")
    try:
        n = int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        n = 0
    if n > 0:
        return f"{n}-head"
    return "student"


def _load_family_children() -> dict[str, frozenset[str]]:
    """Load family -> children mapping from DAG edges."""
    base: dict[str, set[str]] = {
        "hydroxy_containing": {"alcohol", "phenol", "carboxylic_acid"},
        "carbonyl_containing": {
            "ketone", "aldehyde", "ester", "carboxylic_acid", "amide", "carbonate", "urethane",
            "alpha_beta_unsaturated_carbonyl", "aryl_conjugated_carbonyl",
            "lactam", "urea", "lactone", "acyl_halide", "anhydride", "imide",
        },
        "nitrogen_containing": {
            "primary_amine", "secondary_amine", "tertiary_amine", "aniline_like_amine",
            "aliphatic_amine", "amide", "pyrrole_like_NH", "cyclic_amine", "nitrile", "nitro",
            "urethane", "lactam", "urea", "hydrazine", "enamine",
        },
        "aromatic_system": {
            "aromatic", "heteroaromatic", "aryl_ether", "phenol",
            "aniline_like_amine", "aryl_conjugated_carbonyl", "pyridine_like_N",
        },
        "C_O_containing": {"alcohol", "phenol", "ester", "carboxylic_acid", "ether", "aryl_ether", "carbonate", "urethane", "epoxide", "anhydride"},
        "unsaturation_possible": {"alkene", "alkyne", "conjugated_diene", "aromatic", "aromatic_system"},
        "nitro_family": {"nitro"},
        "silicon_oxygen_family": {"siloxane", "silicone_or_silane"},
    }
    # Load additional edges from DAG file
    dag_edges = load_dag_edges_66h()
    for child, parent in dag_edges:
        parent_low = parent.lower()
        if parent_low in base:
            base[parent_low].add(child.lower())
    return {k: frozenset(v) for k, v in base.items()}


FAMILY_CHILDREN: dict[str, frozenset[str]] = _load_family_children()


def find_entity_mentions_66h(text: str) -> list[tuple[str, int, int, str]]:
    """Find all 66-head entity mentions in text with longest-first matching."""
    if not text:
        return []
    norm = text.replace("α", "alpha").replace("β", "beta")
    new_hits: list[tuple[str, int, int, str]] = []
    new_spans: list[tuple[int, int]] = []
    for m in _NEW_RE.finditer(norm):
        key = re.sub(r"[\s_\-]+", " ", m.group(0).lower())
        lab = _NEW_LOOKUP.get(key)
        if lab:
            new_hits.append((lab, m.start(), m.end(), m.group(0)))
            new_spans.append((m.start(), m.end()))
    # Sort by position
    new_hits.sort(key=lambda x: (x[1], x[2]))
    return new_hits


def _mentions(text: str, label: str) -> bool:
    """Check if label is mentioned in text."""
    low = (text or "").lower()
    disp = _disp(label).lower()
    if label.lower() in low or disp in low:
        return True
    for tl, _a, _b, _s in find_entity_mentions_66h(text or ""):
        if tl.lower() == label.lower():
            return True
    return False


def _first_sentence(summ: str) -> str:
    """Extract the first sentence from summary."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", summ) if x.strip()]
    return sentences[0] if sentences else ""


def _group_lookup(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build label -> group lookup from bundle."""
    d: dict[str, dict[str, Any]] = {}
    for g in bundle.get("functional_groups") or []:
        d.setdefault(str(g.get("label")).lower(), g)
    return d


def claim_status_for(bundle: dict[str, Any], label: str) -> str:
    """Get the allowed claim status for a label from the bundle."""
    g = _group_lookup(bundle).get(label.lower())
    if g is None:
        return "tentative"
    cc = g.get("confidence_class")
    if cc not in CONFIDENCE_CLASSES:
        return "not_supported"
    if g.get("agreement_status") == "ml_only_warning" and _STATUS_RANK.get(str(cc), 0) > _STATUS_RANK["tentative"]:
        return "tentative"
    if cc in CONFIDENCE_CLASSES:
        return str(cc)
    return "not_supported"


def _primary_sort_key(g: dict[str, Any]) -> tuple[int, float]:
    """Sort key for primary groups: discriminating first, then family, then background."""
    lab = str(g["label"])
    if lab in BACKGROUND_HEADS_66H:
        tier = 2
    elif g.get("head_block") == "family":
        tier = 1
    else:
        tier = 0
    return (tier, -float(g["calibrated_probability"]))


def split_primary(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split likely_functional_groups into primary, qualified, and contradicted.
    
    Primary = student above threshold and NOT contradicted by rules, when:
      - rule status is strong/supported, OR
      - rule status is None (ML-only head), OR
      - specific head with calibrated probability >= 0.50 (promoted into sentence 1!).
    Sorted discriminating-specific first, then family heads, then aliphatic background (alkane/methyl).
    Qualified = remaining student above threshold with limited rule status (prob < 0.50 or family head).
    Contradicted = student above threshold but rule status is not_supported.
    """
    primary, qualified, contradicted = [], [], []
    for g in bundle.get("likely_functional_groups") or []:
        rs = g.get("rule_confidence_class")
        agree = g.get("rule_student_agreement")
        p = float(g.get("calibrated_probability", 0))
        if agree == "student_above_threshold_rule_not_supported" or rs == "not_supported":
            contradicted.append(g)
        elif rs in ("very_strong", "strong", "supported") or rs is None:
            g2 = dict(g)
            g2["promoted_high_prob_specific"] = False
            primary.append(g2)
        elif g.get("head_block") != "family" and p >= HIGH_CONF_PROMOTE_PROB:
            g2 = dict(g)
            g2["promoted_high_prob_specific"] = True
            primary.append(g2)
        else:
            qualified.append(g)
    primary.sort(key=_primary_sort_key)
    return primary, qualified, contradicted


def required_leading_groups(bundle: dict[str, Any]) -> list[str]:
    """Top calibrated 66-head primary group(s) that must appear in the opening sentence.
    
    Returns the highest-probability discriminating specific primary group (else top family, else top background),
    plus every primary halogen / sulfonyl / phosphoryl call.
    """
    primary, _q, _c = split_primary(bundle)
    if not primary:
        return []
    req = [primary[0]["label"]]
    for g in primary:
        if g["label"] in KEY_HEADS and g["label"] not in req:
            req.append(g["label"])
    return req


def _leading_satisfied(bundle: dict[str, Any], first: str, label: str) -> bool:
    """Check if leading call requirement is satisfied in first sentence."""
    if _mentions(first, label):
        return True
    kids = FAMILY_CHILDREN.get(label.lower())
    if not kids:
        return False
    above = {
        str(g["label"]).lower()
        for g in bundle.get("likely_functional_groups") or []
        if g.get("rule_student_agreement") != "student_above_threshold_rule_not_supported"
        and g.get("rule_confidence_class") != "not_supported"
    }
    return any(k in above and _mentions(first, k) for k in kids)


def leading_call_violations(bundle: dict[str, Any], narrative: dict[str, Any] | str) -> list[dict[str, Any]]:
    """Check leading-call requirements against narrative."""
    if isinstance(narrative, str):
        narrative = {"summary": narrative}
    summ = narrative.get("summary") if isinstance(narrative.get("summary"), str) else ""
    first = _first_sentence(summ)
    out = []
    missing = [lab for lab in required_leading_groups(bundle) if not _leading_satisfied(bundle, first, lab)]
    if missing:
        out.append({
            "check": "leading_call",
            "type": "missing_leading_primary_group",
            "field": "summary",
            "value": missing,
            "detail": (
                "The opening sentence omits the top calibrated 66-head primary group(s): "
                + ", ".join(missing)
                + ". Name them in the first sentence with their calibrated probabilities."
            ),
        })
    primary_now, _qq, _cc = split_primary(bundle)
    if primary_now and _HEDGE_OPEN_RE.search(summ):
        out.append({
            "check": "leading_call",
            "type": "hedging_opening",
            "field": "summary",
            "value": summ[:80],
            "detail": "The summary opens with doubt instead of the most likely functional groups.",
        })
    return out


def _bundle_numbers(bundle: dict[str, Any]) -> set[float]:
    """Extract all numeric values from bundle for probability grounding."""
    vals: set[float] = set()

    def walk(o: Any) -> None:
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.add(round(float(o), 4))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    walk(bundle)
    return vals


def _prob_grounded(x: float, allowed: set[float]) -> bool:
    """Check if probability is grounded in allowed values."""
    for a in allowed:
        if abs(x - a) <= 5e-4 + 1e-9:
            return True
        if abs(x - round(a, 2)) <= 1e-9 or abs(x - round(a, 3)) <= 1e-9 or abs(x - round(a, 1)) <= 1e-9:
            return True
    return False


def _narrative_texts(narrative: dict[str, Any] | str) -> list[tuple[str, str]]:
    """Extract all text fields from narrative for verification."""
    if isinstance(narrative, str):
        return [("raw", narrative)]
    out: list[tuple[str, str]] = []
    for key in ("summary", "artifact_cautions", "confirmatory_next_steps"):
        v = narrative.get(key)
        if isinstance(v, str):
            out.append((key, v))
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, str):
                    out.append((f"{key}[{i}]", item))
    for i, claim in enumerate(narrative.get("claims") or []):
        if isinstance(claim, dict):
            for k, v in claim.items():
                if isinstance(v, str):
                    out.append((f"claims[{i}].{k}", v))
    return out


def _allowed_labels(bundle: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for key in ("functional_groups", "likely_functional_groups"):
        for g in bundle.get(key) or []:
            lab = str(g.get("label") or "").strip()
            if lab:
                labels.add(lab.lower())
    tb = bundle.get("tentative_or_borderline_groups") or {}
    for key in ("student_borderline", "rule_tentative"):
        for g in tb.get(key) or []:
            lab = str(g.get("label") or "").strip()
            if lab:
                labels.add(lab.lower())
    for b in bundle.get("matched_bands") or []:
        lab = str(b.get("label") or "").strip()
        if lab:
            labels.add(lab.lower())
    return labels


def _allowed_wavenumbers(bundle: dict[str, Any]) -> list[float]:
    wns: list[float] = []
    for p in bundle.get("matched_peaks") or []:
        parsed = parse_peak_cm1(p.get("wn_cm1") if isinstance(p, dict) else p)
        if parsed is not None:
            wns.append(parsed)
    for b in bundle.get("matched_bands") or []:
        wns.extend(parse_peak_list_cm1(b.get("matched_peak_wavenumbers_cm1") or []))
        for key in ("wn_low_cm1", "wn_high_cm1", "low_cm1", "high_cm1"):
            parsed = parse_peak_cm1(b.get(key))
            if parsed is not None:
                wns.append(parsed)
    for g in bundle.get("functional_groups") or []:
        wns.extend(parse_peak_list_cm1(g.get("supporting_peaks_cm1") or []))
    caution_texts = []
    artifacts = bundle.get("artifacts") or {}
    raw_cautions = artifacts.get("cautions")
    if isinstance(raw_cautions, str):
        caution_texts.append(raw_cautions)
    elif isinstance(raw_cautions, (list, tuple)):
        caution_texts.extend(str(x) for x in raw_cautions if x)
    for text in caution_texts:
        for match in _WN_RE.finditer(text):
            wns.append(float(match.group(1)))
        for match in _PEAK_NUM_RE.finditer(text):
            try:
                wn = float(match.group(0))
            except ValueError:
                continue
            if 400.0 <= wn <= 4000.0:
                wns.append(wn)
    return wns


def _wn_grounded(wn: float, allowed: list[float], bundle: dict[str, Any]) -> bool:
    if any(abs(wn - a) <= 1.0 for a in allowed):
        return True
    for b in bundle.get("matched_bands") or []:
        lo = b.get("wn_low_cm1", b.get("low_cm1"))
        hi = b.get("wn_high_cm1", b.get("high_cm1"))
        if lo is not None and hi is not None and float(lo) - 1.0 <= wn <= float(hi) + 1.0:
            return True
    return False


def _status_rank(status: str) -> int:
    key = str(status or "").strip().lower().replace(" ", "_").replace("-", "_")
    return int(_STATUS_RANK.get(key, -1))


def verify_narrative_66h(bundle: dict[str, Any], narrative: dict[str, Any] | str) -> dict[str, Any]:
    """4-layer verifier for 66-head narratives.

    Checks:
    1. Wavenumber fidelity (cited wavenumbers match peaks/bands)
    2. Entity mentions (labels exist in bundle)
    3. Status consistency (no upgrades from allowed status)
    4. Artifact/phase caution copy plus calibrated probability grounding
    5. Leading-call requirements
    """
    if isinstance(narrative, str):
        narrative = {"summary": narrative}
    violations: list[dict[str, Any]] = []
    allowed_nums = _bundle_numbers(bundle)
    allowed_labels = _allowed_labels(bundle)
    allowed_wns = _allowed_wavenumbers(bundle)

    bad_probs: list[tuple[str, str]] = []
    checked = 0
    for field, text in _narrative_texts(narrative):
        for m in _PROB_RE.finditer(text):
            x = float(m.group(1))
            checked += 1
            if not _prob_grounded(x, allowed_nums):
                bad_probs.append((field, m.group(1)))
        for m in _PCT_RE.finditer(text):
            x = float(m.group(1)) / 100.0
            checked += 1
            if not _prob_grounded(x, allowed_nums):
                bad_probs.append((field, m.group(0)))
        for m in _WN_RE.finditer(text):
            wn = float(m.group(1))
            if allowed_wns and not _wn_grounded(wn, allowed_wns, bundle):
                violations.append({
                    "check": "wavenumber_fidelity",
                    "type": "ungrounded_wavenumber",
                    "field": field,
                    "value": m.group(1),
                    "detail": f"Wavenumber {m.group(1)} does not appear in matched_peaks or matched_bands.",
                })
        for lab, _a, _b, surf in find_entity_mentions_66h(text):
            if lab.lower() not in allowed_labels and lab.lower() not in {x.lower() for x in TRAINABLE_66H_V4}:
                continue
            if lab.lower() not in allowed_labels:
                violations.append({
                    "check": "entity_fidelity",
                    "type": "unknown_entity",
                    "field": field,
                    "value": lab,
                    "detail": f"Label {surf!r} is not present in the evidence bundle.",
                })
        for lab in TRAINABLE_66H_V4:
            if lab.lower() in allowed_labels:
                continue
            if _mentions(text, lab):
                violations.append({
                    "check": "entity_fidelity",
                    "type": "unknown_entity",
                    "field": field,
                    "value": lab,
                    "detail": f"Label {lab!r} is not present in the evidence bundle.",
                })

    for field, val in bad_probs:
        violations.append({
            "check": "probability_fidelity",
            "type": "ungrounded_probability",
            "field": field,
            "value": val,
            "detail": f"Probability {val} does not match any value in the evidence bundle.",
        })

    claims = narrative.get("claims") if isinstance(narrative, dict) else None
    if isinstance(claims, list):
        for i, claim in enumerate(claims):
            if not isinstance(claim, dict):
                continue
            lab = str(claim.get("fg_label") or "")
            status = str(claim.get("status") or "")
            allowed = claim_status_for(bundle, lab) if lab else "tentative"
            if lab and lab.lower() not in allowed_labels:
                violations.append({
                    "check": "entity_fidelity",
                    "type": "unknown_entity",
                    "field": f"claims[{i}].fg_label",
                    "value": lab,
                    "detail": f"Claim label {lab!r} is not present in the evidence bundle.",
                })
            if 0 <= _status_rank(status) < _status_rank(allowed):
                violations.append({
                    "check": "status_consistency",
                    "type": "status_upgrade",
                    "field": f"claims[{i}].status",
                    "value": lab or status,
                    "detail": (
                        f"Claim status {status!r} upgrades {lab!r} above the allowed status {allowed!r}."
                    ),
                })
            for wn in claim.get("cited_wavenumbers_cm1") or []:
                if allowed_wns and not _wn_grounded(float(wn), allowed_wns, bundle):
                    violations.append({
                        "check": "wavenumber_fidelity",
                        "type": "ungrounded_wavenumber",
                        "field": f"claims[{i}].cited_wavenumbers_cm1",
                        "value": wn,
                        "detail": f"Cited wavenumber {wn} does not appear in matched_peaks or matched_bands.",
                    })

    summary = str(narrative.get("summary") or "")
    for lab in allowed_labels:
        allowed = claim_status_for(bundle, lab)
        if str(allowed) in {"very_strong", "strong"} or _status_rank(allowed) >= _status_rank("supported"):
            continue
        if not _mentions(summary, lab):
            continue
        for m in _CERTAINTY_RE.finditer(summary):
            if _NEGATION_BEFORE_RE.search(summary[: m.start()]):
                continue
            window = summary[max(0, m.start() - 80) : m.end() + 80]
            if _mentions(window, lab):
                violations.append({
                    "check": "status_consistency",
                    "type": "status_upgrade",
                    "field": "summary",
                    "value": lab,
                    "detail": (
                        f"Summary uses certainty wording around {lab!r}, whose allowed status is {allowed!r}."
                    ),
                })
                break
        for m in _STATUS_WORD_RE.finditer(summary):
            word = re.sub(r"\s+", " ", m.group(1).lower())
            claimed = _STATUS_WORD_MAP.get(word)
            if claimed is None:
                continue
            window = summary[max(0, m.start() - 80) : m.end() + 80]
            if _mentions(window, lab) and 0 <= _status_rank(claimed) < _status_rank(allowed):
                violations.append({
                    "check": "status_consistency",
                    "type": "status_upgrade",
                    "field": "summary",
                    "value": lab,
                    "detail": (
                        f"Summary describes {lab!r} as {claimed!r}, above the allowed status {allowed!r}."
                    ),
                })
                break

    expected_cautions = _str_list((bundle.get("artifacts") or {}).get("cautions"))
    got_cautions = _str_list(narrative.get("artifact_cautions"))
    for caution in expected_cautions:
        if caution and caution not in got_cautions and caution not in summary:
            violations.append({
                "check": "artifact_phase",
                "type": "missing_artifact_caution",
                "field": "artifact_cautions",
                "value": caution,
                "detail": "Narrative omitted an artifacts.cautions sentence from the evidence bundle.",
            })

    violations.extend(leading_call_violations(bundle, narrative))

    # Deduplicate identical violations while preserving order.
    uniq: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for v in violations:
        key = (v.get("check"), v.get("type"), v.get("field"), str(v.get("value")))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(v)
    violations = uniq

    prob_score = 1.0 if not bad_probs else max(0.0, 1.0 - len(bad_probs) / max(1, checked))
    leading_score = 1.0 if not any(v["check"] == "leading_call" for v in violations) else 0.0
    wn_score = 1.0 if not any(v["check"] == "wavenumber_fidelity" for v in violations) else 0.0
    entity_score = 1.0 if not any(v["check"] == "entity_fidelity" for v in violations) else 0.0
    status_score = 1.0 if not any(v["check"] == "status_consistency" for v in violations) else 0.0

    return {
        "passed": not violations,
        "violations": violations,
        "component_scores": {
            "wavenumber_fidelity": wn_score,
            "entity_fidelity": entity_score,
            "status_consistency": status_score,
            "probability_fidelity": prob_score,
            "leading_call": leading_score,
        },
    }


def split_foreground_background(primary: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split primary groups into foreground (discriminating) and background (alkane/methyl)."""
    fg = [g for g in primary if g["label"] not in BACKGROUND_HEADS_66H]
    bg = [g for g in primary if g["label"] in BACKGROUND_HEADS_66H]
    return fg, bg


def _fallback_primary_lists(primary: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (foreground_keep, background_keep): top 4 foreground primary groups plus any
    KEY_HEADS ranked lower; background (alkane/methyl) kept separately for concise backbone mention."""
    fg, bg = split_foreground_background(primary)
    if not fg:
        return list(bg[:2]), []
    keep = list(fg[:4])
    req = {fg[0]["label"]} | {g["label"] for g in fg if g["label"] in KEY_HEADS}
    for g in fg[4:]:
        if g["label"] in req:
            keep.append(g)
    return keep, list(bg[:2])


def _fmt_group(g: dict[str, Any]) -> str:
    """Format a group for display in narrative."""
    base = f"{_disp(g['label'])} (calibrated probability {float(g['calibrated_probability']):.4f}, threshold {float(g['threshold']):.3f}"
    if g.get("promoted_high_prob_specific") and g.get("rule_confidence_class"):
        rs = str(g["rule_confidence_class"]).replace("_", " ")
        return base + f", rule status {rs})"
    return base + ")"


def _str_list(v: Any) -> list[str]:
    """Convert value to list of strings."""
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x]
    return [str(v)]


def _claim(bundle: dict[str, Any], label: str) -> dict[str, Any]:
    """Build a claim object for a label."""
    g = _group_lookup(bundle).get(label.lower()) or {}
    bands = {str(b.get("band_id")) for b in bundle.get("matched_bands") or []}
    peaks = parse_peak_list_cm1(
        [p.get("wn_cm1") if isinstance(p, dict) else p for p in (bundle.get("matched_peaks") or [])]
    )
    wns = []
    for raw in g.get("supporting_peaks_cm1") or []:
        parsed = parse_peak_cm1(raw)
        if parsed is None:
            continue
        if any(abs(parsed - pk) <= 1.0 for pk in peaks):
            wns.append(parsed)
    return {
        "fg_label": g.get("label") or label,
        "status": claim_status_for(bundle, label),
        "cited_wavenumbers_cm1": sorted(set(wns), reverse=True)[:3],
        "band_ids": [b for b in g.get("supporting_band_ids") or [] if b in bands],
    }


def render_leading_fallback(bundle: dict[str, Any]) -> dict[str, Any]:
    """Deterministic 66-head leading-call narrative built only from bundle fields.
    
    This guarantees 100% verified output without any LLM generation.
    """
    primary, qualified, contradicted = split_primary(bundle)
    phase = bundle.get("phase") or {}
    state = str(phase.get("phase") or "unknown")
    state_detail = str(phase.get("state") or state)
    head_phrase = _head_count_phrase(bundle)
    sents: list[str] = []
    fg_keep, bg_keep = _fallback_primary_lists(primary)
    
    if fg_keep:
        s1 = (
            "The most likely functional groups in this " + state + " spectrum are "
            + ", ".join(_fmt_group(g) for g in fg_keep)
        )
        if bg_keep:
            s1 += ", alongside aliphatic backbone " + ", ".join(_fmt_group(g) for g in bg_keep)
        s1 += f", ranked by calibrated {head_phrase} student probability."
        sents.append(s1)
    elif qualified:
        sents.append("No functional group is both above its calibrated student threshold and supported by the rules in this " + state + " spectrum.")
    else:
        sents.append(
            f"No functional group reaches its calibrated {head_phrase} student threshold in this " + state + " spectrum."
        )
    
    if qualified:
        bits = []
        for g in qualified[:2]:
            rs = g.get("rule_confidence_class")
            rs_txt = "no rule confidence class" if rs is None else f"rule status {str(rs).replace('_', ' ')}"
            bits.append(f"{_disp(g['label'])} (calibrated probability {float(g['calibrated_probability']):.4f}), but {rs_txt}, so it stays limited")
        sents.append("The student also ranks above threshold " + ", ".join(bits) + ".")
    
    if contradicted:
        bits = [f"{_disp(g['label'])} (calibrated probability {float(g['calibrated_probability']):.4f}, not supported by the rules)" for g in contradicted[:3]]
        sents.append("The student ranks above threshold " + ", ".join(bits) + ".")
    
    tb = bundle.get("tentative_or_borderline_groups") or {}
    sec = []
    for g in (tb.get("student_borderline") or [])[:3]:
        sec.append(f"{_disp(g['label'])} (borderline, calibrated probability {float(g['calibrated_probability']):.4f}, threshold {float(g['threshold']):.3f})")
    prim_names = {g["label"].lower() for g in primary} | {g["label"].lower() for g in qualified} | {g["label"].lower() for g in tb.get("student_borderline") or []}
    n_rule = 0
    for g in (tb.get("rule_tentative") or []):
        if g["label"].lower() in prim_names or n_rule >= 2:
            continue
        sec.append(f"{_disp(g['label'])} (rule status {str(g.get('confidence_class')).replace('_', ' ')})")
        n_rule += 1
    if sec and len(" ".join(sents).split()) > 118:
        sec = sec[:2]
    if sec:
        sents.append("Secondary or tentative possibilities, kept separate from the primary call, are " + ", ".join(sec) + ".")
    
    cautions = _str_list((bundle.get("artifacts") or {}).get("cautions"))
    if cautions:
        sents.append(f"Caveat ({state_detail}): " + cautions[0])
    else:
        sents.append(f"Caveat: this is a single {state} FTIR spectrum, and overlapping bands can limit specificity.")
    
    # Next steps
    steps = ["confirm with an orthogonal method such as NMR or MS."]
    sents.append("Confirmatory check: " + steps[0])
    
    claims = [c for c in (_claim(bundle, g["label"]) for g in (fg_keep + bg_keep + qualified[:2])) if c["status"] != "not_supported"]
    return {
        "schema_version": NARRATIVE_SCHEMA_VERSION,
        "narrator": "deterministic_leading_fallback_66h",
        "spectrum_id": bundle.get("spectrum_id"),
        "summary": " ".join(sents),
        "claims": claims,
        "artifact_cautions": list(cautions),
        "confirmatory_next_steps": steps[:3],
    }


def compact_bundle_66h(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compact the bundle for LLM prompt (reduces token count)."""
    primary, qualified, contradicted = split_primary(bundle)
    groups = []
    for g in bundle.get("functional_groups") or []:
        cc = g.get("confidence_class")
        if cc == "not_supported" and g.get("agreement_status") != "ml_only_warning":
            if g.get("ontology_category") == "student_66h":
                continue
            if g.get("ml_probability_student_66h") is None:
                continue
        groups.append({
            "label": g.get("label"),
            "confidence_class": cc,
            "agreement_status": g.get("agreement_status"),
            "allowed_claim_status": claim_status_for(bundle, str(g.get("label"))),
            "supporting_band_ids": g.get("supporting_band_ids"),
            "supporting_peaks_cm1": g.get("supporting_peaks_cm1"),
            "student_66h_probability": g.get("ml_probability_student_66h"),
        })
    groups.sort(key=lambda d: (d["confidence_class"] == "not_supported", -(d["student_66h_probability"] or 0)))
    groups = [{k: v for k, v in d.items() if v not in (None, [], "")} for d in groups]
    
    tb = bundle.get("tentative_or_borderline_groups") or {}

    def _role(g: dict[str, Any]) -> str:
        if g["label"] in BACKGROUND_HEADS_66H:
            return "aliphatic_background"
        if g.get("head_block") == "family":
            return "family"
        return "discriminating"

    return {
        "spectrum_id": bundle.get("spectrum_id"),
        "phase": bundle.get("phase"),
        "primary_call": [
            {
                "label": g["label"],
                "role": _role(g),
                "calibrated_probability": g["calibrated_probability"],
                "threshold": g["threshold"],
                "rule_status": g.get("rule_confidence_class")
                or ("student_only" if g.get("rule_student_agreement") == "student_only_no_rule_entry" else None),
                **({"promoted_high_prob_specific": True} if g.get("promoted_high_prob_specific") else {}),
            }
            for g in primary
        ],
        "qualified_student_calls": [
            {
                "label": g["label"],
                "calibrated_probability": g["calibrated_probability"],
                "threshold": g["threshold"],
                "rule_status": g.get("rule_confidence_class"),
                "note": g.get("rule_student_agreement"),
            }
            for g in qualified
        ],
        "student_above_threshold_but_rule_not_supported": [
            {
                "label": g["label"],
                "calibrated_probability": g["calibrated_probability"],
                "threshold": g["threshold"],
                "rule_status": "not_supported",
                "instruction": "mention only as not supported by the rules",
            }
            for g in contradicted
        ],
        "tentative_or_borderline_groups": {
            "student_borderline": tb.get("student_borderline"),
            "rule_tentative": (tb.get("rule_tentative") or [])[:8],
        },
        "artifacts": bundle.get("artifacts"),
        "measurement": {k: v for k, v in (bundle.get("measurement") or {}).items() if k in ("mode",)},
        "matched_peaks": [
            {"wn_cm1": p.get("wn_cm1"), "rel_height": p.get("rel_height")}
            for p in (bundle.get("matched_peaks") or [])[:30]
        ],
        "matched_bands": [
            {k: b.get(k) for k in ("band_id", "label", "matched_peak_wavenumbers_cm1")}
            for b in bundle.get("matched_bands") or []
        ],
        "functional_groups": groups[:32],
    }


def retry_instruction_66h(bundle: dict[str, Any], compact_viol: list[dict[str, Any]]) -> str:
    """Build retry instruction with violation details and allowed wording."""
    primary, _q, _c = split_primary(bundle)
    allowed = []
    for g in primary:
        st = claim_status_for(bundle, g["label"])
        allowed.append({
            "label": g["label"],
            "calibrated_probability": g["calibrated_probability"],
            "allowed_claim_status": st if st != "not_supported" else "no structured claim (naming it as most likely in the summary is allowed)",
            "allowed_wording": (
                "most likely / likely by calibrated ML (name it with its calibrated probability; "
                "do not call it strongly supported, confirmed or definitely present)"
            ) if g.get("promoted_high_prob_specific") else "most likely (name it with its calibrated probability)",
        })
    req = required_leading_groups(bundle)
    return (
        "The deterministic verifier rejected that answer. Violations:\n"
        + json.dumps(compact_viol, ensure_ascii=False)
        + "\nRewrite the JSON so that none of these violations remain, using only the bundle. "
        "IMPORTANT: do NOT delete any functional group because it was flagged. Keep every primary_call group in the "
        "summary (discriminating groups first, aliphatic background alkane/methyl after), and keep these groups in the FIRST sentence: "
        + json.dumps(req)
        + ". If a group was flagged for status wording, keep the group and restate it at its allowed status instead "
        "of removing it. If a claim status was too high, lower it to the allowed_claim_status instead of dropping the claim. "
        "Allowed status and wording for the primary_call groups:\n"
        + json.dumps(allowed, ensure_ascii=False)
        + "\nStill lead the summary with 'The most likely functional groups', keep about 80-160 words, and return minified JSON only."
    )


def build_messages_66h(
    bundle: dict[str, Any],
    previous_output: str | None = None,
    violations: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for 66-head LLM narrator."""
    user = (
        "Evidence bundle (JSON):\n"
        + json.dumps(compact_bundle_66h(bundle), ensure_ascii=False, separators=(",", ":"))
        + "\n\nReturn one compact JSON object with keys summary, claims, artifact_cautions, "
        "confirmatory_next_steps. The summary must lead with 'The most likely functional groups' and the "
        "discriminating primary_call groups first (aliphatic background alkane/methyl after) with their "
        "calibrated probabilities, then separate tentative possibilities, then one caveat and one "
        "confirmatory check, about 80-160 words. Do not use markdown fences."
    )
    msgs = [{"role": "system", "content": SYSTEM_PROMPT_66H}, {"role": "user", "content": user}]
    if previous_output is not None and violations is not None:
        compact_viol = [{k: v.get(k) for k in ("check", "type", "value", "detail") if k in v} for v in violations]
        msgs.append({"role": "assistant", "content": (previous_output or "")[:4000]})
        msgs.append({"role": "user", "content": retry_instruction_66h(bundle, compact_viol)})
    return msgs


def leading_call_metrics(bundle: dict[str, Any], narrative: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics for leading-call compliance."""
    summ = str(narrative.get("summary") or "")
    wc = len(summ.split())
    first = _first_sentence(summ)
    primary, _q, _c = split_primary(bundle)
    req = required_leading_groups(bundle)
    top_label = primary[0]["label"] if primary else None
    leading_ok = (not _HEDGE_OPEN_RE.search(summ)) and all(_leading_satisfied(bundle, first, r) for r in req) if primary else True
    return {
        "word_count": wc,
        "in_80_160": 80 <= wc <= 160,
        "top_primary_label": top_label,
        "required_leading": req,
        "leading_call_ok": bool(leading_ok),
        "has_caveat": bool(_CAVEAT_RE.search(summ)),
        "has_confirmatory": bool(_CONFIRM_RE.search(summ)),
    }


def _rule_status_for_label(pipeline: dict[str, Any], label: str) -> str | None:
    assigns = ((pipeline.get("rule_assignments") or {}).get("assignments") or {})
    ent = assigns.get(label) or {}
    cc = ent.get("confidence_class")
    if cc:
        return str(cc)
    for key in ("subtle", "basic"):
        pl = (((pipeline.get("ml_refinement") or {}).get(key) or {}).get("per_label") or {}).get(label) or {}
        if pl.get("confidence"):
            return str(pl.get("confidence"))
    return None


def build_narration_bundle_66h(
    pipeline: dict[str, Any],
    *,
    spectrum_id: str | None = None,
    family_probs: dict[str, float] | None = None,
    specific_probs: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a narrator evidence bundle from a pipeline result."""
    ml = pipeline.get("ml_refinement") or {}
    fam = dict(family_probs or ((ml.get("basic") or {}).get("ml_probabilities") or {}))
    spec = dict(specific_probs or ((ml.get("subtle") or {}).get("ml_probabilities") or {}))
    thr = dict(thresholds or {})
    for key in ("basic", "subtle"):
        meta_thr = (((ml.get(key) or {}).get("per_label") or {}))
        for lab, ent in meta_thr.items():
            if lab not in thr and ent.get("ml_threshold") is not None:
                thr[lab] = float(ent["ml_threshold"])

    likely: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    preds: list[dict[str, Any]] = []
    borderline: list[dict[str, Any]] = []
    family_set = {x.lower() for x in TRAINABLE_FAMILY_V4}

    def _add(lab: str, prob: float, head_block: str) -> None:
        threshold = float(thr.get(lab, 0.5))
        rule_cc = _rule_status_for_label(pipeline, lab)
        above = prob >= threshold
        # Low 66-head thresholds (<= 0.07) would otherwise clamp threshold-0.08 to 0.0
        # and mark near-zero probabilities as borderline.
        near = (not above) and prob >= max(threshold - 0.08, 0.5 * threshold, 0.03)
        agree = None
        if above and rule_cc == "not_supported":
            agree = "student_above_threshold_rule_not_supported"
        elif above and rule_cc is None:
            agree = "student_only_no_rule_entry"
        item = {
            "label": lab,
            "calibrated_probability": round(float(prob), 4),
            "threshold": round(threshold, 4),
            "head_block": head_block,
            "rule_confidence_class": rule_cc,
            "rule_student_agreement": agree,
        }
        preds.append({
            "label": lab,
            "calibrated_probability": round(float(prob), 4),
            "threshold": round(threshold, 4),
            "above_threshold": above,
            "borderline": near,
        })
        assigns = ((pipeline.get("rule_assignments") or {}).get("assignments") or {}).get(lab) or {}
        band_ids = list(assigns.get("supporting_band_ids") or [])
        if not band_ids:
            band_ids = [
                str(b)
                for b in (assigns.get("supporting_bands") or [])
                if isinstance(b, str) and " " not in b and "cm" not in b.lower()
            ]
        groups.append({
            "label": lab,
            "confidence_class": rule_cc or ("tentative" if above else "not_supported"),
            "agreement_status": ((ml.get("subtle") or {}).get("per_label") or {}).get(lab, {}).get("agreement_status")
            or ((ml.get("basic") or {}).get("per_label") or {}).get(lab, {}).get("agreement_status"),
            "supporting_band_ids": band_ids,
            "supporting_peaks_cm1": parse_peak_list_cm1(assigns.get("supporting_peaks") or []),
            "ml_probability_student_66h": round(float(prob), 4),
            "ontology_category": "family" if head_block == "family" else "student_66h",
        })
        if above:
            likely.append(item)
        elif near:
            borderline.append(item)

    for lab, prob in fam.items():
        _add(str(lab), float(prob), "family" if str(lab).lower() in family_set else "specific")
    for lab, prob in spec.items():
        _add(str(lab), float(prob), "specific")

    evidence = pipeline.get("evidence") or {}
    peaks = []
    for p in evidence.get("peaks") or pipeline.get("peaks") or []:
        parsed = parse_peak_cm1(p)
        if parsed is None:
            continue
        rel_height = None
        if isinstance(p, dict):
            rel_height = p.get("rel_height") or p.get("height")
        peaks.append({"wn_cm1": parsed, "rel_height": rel_height})
    bands = []
    raw_bands = (
        evidence.get("band_matches")
        or evidence.get("band_hits")
        or evidence.get("matched_bands")
        or pipeline.get("band_matches")
        or []
    )
    for b in raw_bands:
        if not isinstance(b, dict):
            continue
        if "matched" in b and not b.get("matched"):
            continue
        peak_src = (
            b.get("matched_peak_wavenumbers_cm1")
            or b.get("peaks")
            or b.get("diagnostic_peaks_near")
            or b.get("peaks_near")
            or []
        )
        lo = b.get("wn_low_cm1")
        if lo is None:
            lo = b.get("region_min_cm1")
        if lo is None:
            lo = b.get("low")
        hi = b.get("wn_high_cm1")
        if hi is None:
            hi = b.get("region_max_cm1")
        if hi is None:
            hi = b.get("high")
        bands.append({
            "band_id": b.get("band_id") or b.get("id"),
            "label": b.get("label") or b.get("band_id"),
            "matched_peak_wavenumbers_cm1": parse_peak_list_cm1(peak_src),
            "wn_low_cm1": parse_peak_cm1(lo) if lo is not None else None,
            "wn_high_cm1": parse_peak_cm1(hi) if hi is not None else None,
        })
    artifacts = evidence.get("artifacts") or pipeline.get("artifacts") or {}
    meas = pipeline.get("measurement") or evidence.get("measurement") or {}
    phase_txt = _phase_from_pipeline(pipeline)
    n_heads = _student_head_count(pipeline, fam, spec)
    return {
        "spectrum_id": spectrum_id,
        "n_heads": n_heads,
        "phase": {"phase": phase_txt, "state": phase_txt},
        "likely_functional_groups": likely,
        "functional_groups": groups,
        "tentative_or_borderline_groups": {
            "student_borderline": borderline,
            "rule_tentative": [],
        },
        "student_66h": {"predictions": preds},
        "artifacts": {
            "cautions": list(artifacts.get("cautions") or []),
            "flags": artifacts.get("flags") or {},
        },
        "measurement": {"mode": (meas.get("mode") if isinstance(meas, dict) else None)},
        "matched_peaks": peaks,
        "matched_bands": bands,
    }


def narrate_66h(
    bundle: dict[str, Any],
    generator: Any,
    model_label: str,
    max_new_tokens: int = 1536,
) -> dict[str, Any]:
    """Run up to two generate/verify attempts, then deterministic leading-call fallback."""
    import time

    t0 = time.perf_counter()
    attempts: list[dict[str, Any]] = []
    prev_out: str | None = None
    prev_viol: list[dict[str, Any]] | None = None
    for idx in range(2):
        msgs = build_messages_66h(bundle, prev_out, prev_viol)
        raw, n_tok = generator(msgs)
        parsed = None
        if isinstance(raw, dict):
            parsed = raw
            raw = json.dumps(raw, ensure_ascii=False)
        else:
            text = str(raw or "").strip()
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                start = text.find("{")
                end = text.rfind("}")
                if start >= 0 and end > start:
                    try:
                        parsed = json.loads(text[start : end + 1])
                    except json.JSONDecodeError:
                        parsed = None
        if not isinstance(parsed, dict):
            ver = {
                "passed": False,
                "violations": [{
                    "check": "json_parse",
                    "type": "invalid_json",
                    "field": "raw",
                    "value": "",
                    "detail": "Output was not a valid JSON object.",
                }],
                "component_scores": {},
            }
            parsed = None
        else:
            ver = verify_narrative_66h(bundle, parsed)
        attempts.append({
            "attempt": idx + 1,
            "raw_output": raw,
            "parsed": parsed,
            "passed": bool(ver["passed"]),
            "violations": ver["violations"],
            "n_tokens": int(n_tok or 0),
        })
        if ver["passed"] and parsed is not None:
            out = dict(parsed)
            out["schema_version"] = NARRATIVE_SCHEMA_VERSION
            out["narrator"] = "llm_verified_66h"
            out["model"] = model_label
            out["spectrum_id"] = bundle.get("spectrum_id")
            out["fallback_used"] = False
            out["attempts"] = attempts
            out["latency_s"] = round(time.perf_counter() - t0, 2)
            return out
        prev_out = str(raw or "")
        prev_viol = ver["violations"]

    fb = render_leading_fallback(bundle)
    fb["model"] = model_label
    fb["fallback_used"] = True
    fb["attempts"] = attempts
    fb["latency_s"] = round(time.perf_counter() - t0, 2)
    return fb
