"""Confidence-tier helpers shared by rules, reports, and evaluation."""

from __future__ import annotations

VERY_STRONG = "very_strong"
SUPPORTED_CONFIDENCE = frozenset({"supported", "strong", VERY_STRONG})
TENTATIVE_OR_BETTER = SUPPORTED_CONFIDENCE | {"tentative"}

# Lower rank sorts first.
CONFIDENCE_RANK = {
    VERY_STRONG: 0,
    "strong": 1,
    "supported": 2,
    "tentative": 3,
    "overlap_limited": 4,
    "local_possible": 5,
    "band_match_only": 6,
    "local_motif_only": 7,
    "artifact_limited": 8,
    "not_supported": 9,
}


def confidence_rank(confidence_class: object) -> int:
    return CONFIDENCE_RANK.get(str(confidence_class or ""), 9)


def is_supported_confidence(confidence_class: object) -> bool:
    """True for supported, strong, and very strong. Metrics count very strong as supported."""
    return str(confidence_class or "") in SUPPORTED_CONFIDENCE


def is_tentative_or_better(confidence_class: object) -> bool:
    return str(confidence_class or "") in TENTATIVE_OR_BETTER


def display_confidence(confidence_class: object) -> str:
    text = str(confidence_class or "")
    if text == VERY_STRONG:
        return "very strong"
    return text.replace("_", " ")
