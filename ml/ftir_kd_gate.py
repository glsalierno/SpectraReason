"""Model-gated confidence tiers for band-evidence rule calls.

Knowledge distillation (KD) probabilities can raise a tier only when the rule
layer already found the group's key bands. The model never creates a call from
absent evidence, and it never overrides a chemically decisive exclusion.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from ml.ftir_confidence import (
    SUPPORTED_CONFIDENCE,
    VERY_STRONG,
    confidence_rank,
    is_supported_confidence,
)
from ml.ftir_ontology import TRAINABLE_66H_V4
from ml.ftir_rule_config import (
    KD_GATE_DEMOTION_MAX,
    KD_GATE_MODEL_SHA256,
    KD_GATE_STRONG_MIN,
    KD_GATE_TENTATIVE_MIN,
    KD_GATE_VERY_STRONG_MIN,
    resolve_kd_gate_variant,
)
from ml.ftir_rules import get_effective_fg_rules
from ml.student_onnx_infer import load_student_onnx_bundles, resolve_student_onnx_paths

# Chemically decisive exclusions. A KD promotion never overrides these.
HARD_EXCLUSION_MARKERS = (
    "not called amide",
    "acid call withdrawn",
)

_HEADS = frozenset(TRAINABLE_66H_V4)


def rule_labels() -> tuple[str, ...]:
    return tuple(get_effective_fg_rules({"ontology": "v4"}))


def label_to_kd_head() -> dict[str, str]:
    """Map each rule label to the 66-head KD label of the same name."""
    return {label: label for label in rule_labels() if label in _HEADS}


def labels_without_kd_head() -> tuple[str, ...]:
    mapped = label_to_kd_head()
    return tuple(label for label in rule_labels() if label not in mapped)


def _text_blob(ent: dict[str, Any]) -> str:
    parts = [str(ent.get("human_readable_summary") or "")]
    parts.extend(str(item) for item in (ent.get("caution_flags") or []))
    return " ".join(parts).lower()


def is_hard_exclusion(ent: dict[str, Any]) -> bool:
    if ent.get("hard_exclusion"):
        return True
    blob = _text_blob(ent)
    return any(marker in blob for marker in HARD_EXCLUSION_MARKERS)


def has_key_band_match(ent: dict[str, Any]) -> bool:
    """True when the rule recorded at least its minimum band match."""
    if ent.get("supporting_band_ids") or ent.get("supporting_bands") or ent.get("evidence"):
        return True
    confidence = str(ent.get("confidence_class") or "")
    score = float(ent.get("score", 0) or 0)
    if confidence in {"", "not_supported"} and score < 0.08:
        return False
    return score >= 0.08


def _floor_for_probability(probability: float) -> str | None:
    if probability >= KD_GATE_VERY_STRONG_MIN:
        return VERY_STRONG
    if probability >= KD_GATE_STRONG_MIN:
        return "strong"
    if probability >= KD_GATE_TENTATIVE_MIN:
        return "tentative"
    return None


def apply_kd_confidence_gate(
    assignments: dict[str, Any],
    probabilities: dict[str, float],
    *,
    variant: str,
) -> dict[str, Any]:
    """Apply variant A or B in place and return the gated assignments."""
    chosen = resolve_kd_gate_variant(variant)
    head_map = label_to_kd_head()
    for label, ent in assignments.items():
        if not isinstance(ent, dict):
            continue
        before = str(ent.get("confidence_class") or "not_supported")
        ent["rule_confidence_before_gate"] = before
        ent["kd_gate_variant"] = chosen
        ent["tier_source"] = "rule"
        head = head_map.get(str(label))
        probability = None if head is None else probabilities.get(head)
        if probability is not None:
            ent["kd_probability"] = round(float(probability), 6)
        if chosen == "none" or head is None or probability is None:
            continue
        if is_hard_exclusion(ent):
            ent["kd_gate_blocked"] = "hard_exclusion"
            continue
        probability = float(probability)
        # Tentative, overlap-limited, and supported rule calls may be promoted.
        # A rule call that is already strong may still become very strong.
        promotable = before in {"tentative", "overlap_limited", "supported"} or (
            before == "strong" and probability >= KD_GATE_VERY_STRONG_MIN
        )
        floor = (
            _floor_for_probability(probability)
            if promotable and has_key_band_match(ent)
            else None
        )
        current = before
        # A rule call that is already strong stays strong unless p >= 0.95.
        if current == "strong" and (floor is None or floor != VERY_STRONG):
            floor = None
        if floor is not None and confidence_rank(floor) < confidence_rank(current):
            ent["confidence_class"] = floor
            ent["tier_source"] = "model_promoted"
            if floor in SUPPORTED_CONFIDENCE:
                ent["evidence_completeness"] = "complete"
            current = floor
        if (
            chosen == "B"
            and before == "tentative"
            and probability <= KD_GATE_DEMOTION_MAX
            and not is_supported_confidence(before)
        ):
            ent["confidence_class"] = "band_match_only"
            ent["tier_source"] = "model_demoted"
            ent["evidence_completeness"] = "partial"
    return assignments


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_kd_probabilities(
    wn: np.ndarray,
    y: np.ndarray,
    *,
    md: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Return 66-head KD probabilities. Refuses a model whose hash does not match."""
    model_path, meta_path = resolve_student_onnx_paths(prefer_66h=True)
    digest = _sha256(model_path)
    if digest != KD_GATE_MODEL_SHA256:
        raise RuntimeError("KD gate requires the bundled 66-head model with the recorded SHA-256")
    _family, specific = load_student_onnx_bundles(model_path=model_path, meta_path=meta_path)
    phase_md = dict(md or {})
    family_probs, specific_probs = specific["student_model"].predict_split(
        np.asarray(wn, dtype=float),
        np.asarray(y, dtype=float),
        None,
        phase=str(phase_md.get("phase") or phase_md.get("state") or "unknown"),
        already_processed=bool(phase_md.get("_spectrum_is_processed", False)),
    )
    _ = evidence
    return {**family_probs, **specific_probs}


def probabilities_from_pipeline(pipeline: dict[str, Any]) -> dict[str, float]:
    refinement = pipeline.get("ml_refinement") or {}
    merged: dict[str, float] = {}
    for key in ("basic", "subtle"):
        block = refinement.get(key) or {}
        for label, value in (block.get("ml_probabilities") or {}).items():
            merged[str(label)] = float(value)
    return merged


def evaluate_spectrum_kd_gate(
    spectrum_path: str | Path,
    *,
    variant: str,
    state: str | None = None,
) -> dict[str, Any]:
    """Return rule calls before gating, KD probabilities, and gated calls."""
    from lib.spectrum import load_processed_spectrum
    from ml.ftir_pipeline import run_evidence_first_pipeline

    path = Path(spectrum_path)
    spectrum = load_processed_spectrum(path)
    metadata = {"state": state or "", "_spectrum_is_processed": True}
    baseline = run_evidence_first_pipeline(
        spectrum.wn,
        spectrum.y,
        md=metadata,
        ml_mode="both",
        ml_backend="onnx",
        student_heads=66,
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=path,
        spectrum_is_processed=True,
        kd_gate_variant="none",
    )
    before = copy.deepcopy((baseline.get("rule_assignments") or {}).get("assignments") or {})
    probabilities = probabilities_from_pipeline(baseline)
    if len(probabilities) < 66:
        probabilities = load_kd_probabilities(
            spectrum.wn,
            spectrum.y,
            md=metadata,
            evidence=baseline.get("evidence"),
        )
    gated = copy.deepcopy(before)
    apply_kd_confidence_gate(gated, probabilities, variant=variant)
    return {
        "variant": resolve_kd_gate_variant(variant),
        "rule_calls_before_gating": before,
        "kd_probabilities": probabilities,
        "gated_calls": gated,
        "label_to_kd_head": label_to_kd_head(),
        "labels_without_kd_head": list(labels_without_kd_head()),
    }
