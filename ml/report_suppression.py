"""Optional report suppression for labels that do not apply to a sample.

Both options are off by default. ``disabled_labels`` drops named rule labels.
``suppress_nitro_reporting`` is the nitro preset: it disables nitro and related
N–O labels and removes nitro prose from a finished pipeline result.
"""

from __future__ import annotations

import re
from typing import Any

NITRO_DISABLED_LABELS = frozenset(
    {
        "nitro",
        "nitro_family",
        "NO2_asym_region",
        "NO2_sym_region",
        "N_O_NO2_overlap",
        "n_oxide_confounded_region",
        "heterocyclic_N_O_region",
        "heterocyclic_N_oxide",
        "pyrrole_N_oxide_like",
    }
)

NITRO_DISABLED_BAND_IDS = frozenset({"nitro_asym", "nitro_sym"})

_NITRO_TEXT = re.compile(r"\bnitro\b|no[\u2082₂2]|nitro_asym|nitro_sym", re.I)


def nitro_reporting_suppressed(pipeline_or_config: dict[str, Any] | None) -> bool:
    if not pipeline_or_config:
        return False
    if pipeline_or_config.get("suppress_nitro_reporting"):
        return True
    report = pipeline_or_config.get("report_suppression") or {}
    return bool(report.get("nitro"))


def mentions_nitro_chemistry(text: str) -> bool:
    return bool(_NITRO_TEXT.search(str(text or "")))


def disabled_labels_from_config(config: dict[str, Any] | None) -> frozenset[str]:
    labels = set((config or {}).get("disabled_labels") or [])
    if nitro_reporting_suppressed(config):
        labels.update(NITRO_DISABLED_LABELS)
    return frozenset(str(label) for label in labels)


def filter_nitro_band_matches(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for match in matches:
        band_id = str(match.get("band_id") or "")
        if band_id in NITRO_DISABLED_BAND_IDS:
            continue
        if mentions_nitro_chemistry(str(match.get("label") or "")):
            continue
        kept.append(match)
    return kept


def _scrub_assignment_row(entry: dict[str, Any]) -> None:
    entry["caution_flags"] = [
        item for item in (entry.get("caution_flags") or []) if not mentions_nitro_chemistry(str(item))
    ]
    entry["evidence"] = [
        item for item in (entry.get("evidence") or []) if not mentions_nitro_chemistry(str(item))
    ]
    if mentions_nitro_chemistry(str(entry.get("human_readable_summary") or "")):
        entry["human_readable_summary"] = ""
    notes = entry.get("notes")
    if isinstance(notes, list):
        entry["notes"] = [item for item in notes if not mentions_nitro_chemistry(str(item))]


def apply_nitro_suppression(pipeline: dict[str, Any]) -> None:
    """Remove nitro-related labels, band matches, and prose from a finished pipeline."""
    evidence = pipeline.setdefault("evidence", {})
    evidence["band_matches"] = filter_nitro_band_matches(list(evidence.get("band_matches") or []))

    rule_assignments = pipeline.setdefault("rule_assignments", {})
    assignments = rule_assignments.setdefault("assignments", {})
    for label in list(assignments):
        if label in NITRO_DISABLED_LABELS:
            del assignments[label]
        elif isinstance(assignments.get(label), dict):
            _scrub_assignment_row(assignments[label])

    rule_assignments["ambiguity_labels"] = [
        item
        for item in (rule_assignments.get("ambiguity_labels") or [])
        if isinstance(item, dict) and not mentions_nitro_chemistry(str(item.get("title") or ""))
    ]

    consensus = pipeline.setdefault("consensus", {})
    per_label = consensus.setdefault("per_label", {})
    for label in list(per_label):
        if label in NITRO_DISABLED_LABELS:
            del per_label[label]
    consensus["top_labels"] = [
        (label, entry)
        for label, entry in (consensus.get("top_labels") or [])
        if label not in NITRO_DISABLED_LABELS
    ]

    refinement = pipeline.setdefault("ml_refinement", {})
    for key in ("basic", "subtle", "legacy"):
        block = refinement.get(key)
        if not isinstance(block, dict):
            continue
        per = block.get("per_label") or {}
        for label in list(per):
            if label in NITRO_DISABLED_LABELS:
                del per[label]

    pipeline["report_suppression"] = {"nitro": True}
    pipeline["suppress_nitro_reporting"] = True
