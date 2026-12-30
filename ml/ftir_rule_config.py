"""
Optional rule/evidence configuration: presets and JSON overrides.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

# Model-gated confidence tiers. Variant B is the default.
# The model may promote a rule call that is tentative, overlap-limited, or
# supported, and only when the key bands are present. With that match, the
# knowledge-distillation probability sets a floor:
# p >= 0.66 tentative, p >= 0.85 strong, p >= 0.95 very strong.
# A rule call that is already strong stays strong unless p >= 0.95.
# Variant B also drops a rule-only tentative call to band-match-only when
# the probability is at or below 0.05. Supported, strong, and very strong
# rule calls are never demoted by the model.
KD_GATE_TENTATIVE_MIN = 0.66
KD_GATE_STRONG_MIN = 0.85
KD_GATE_VERY_STRONG_MIN = 0.95
KD_GATE_DEMOTION_MAX = 0.05
KD_GATE_VARIANTS = ("none", "A", "B")
KD_GATE_ENV = "SPECTRAREASON_KD_GATE"
KD_GATE_MODEL_SHA256 = "c4e61e8b45934dc4fb6897fb3d4898994d9d966991f79689230dc5a4cf5ab258"


def resolve_kd_gate_variant(explicit: str | None = None) -> str:
    """Return none, A, or B. An explicit value wins over SPECTRAREASON_KD_GATE.

    With no flag and no environment value, the default is variant B.
    """
    raw = explicit if explicit is not None and str(explicit).strip() else os.environ.get(KD_GATE_ENV, "B")
    text = str(raw or "B").strip()
    if text.lower() in {"none", "off", "0"}:
        return "none"
    if text == "":
        return "B"
    upper = text.upper()
    if upper in {"A", "B"}:
        return upper
    raise ValueError(f"Unknown KD gate variant {raw!r}; expected none, A, or B")

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "configs" / "rule_presets"
_BUILTIN_PRESETS = ("conservative", "sensitive", "phenol_alcohol_strict")


def list_presets() -> list[str]:
    names = list(_BUILTIN_PRESETS)
    if _PRESETS_DIR.is_dir():
        for p in sorted(_PRESETS_DIR.glob("*.json")):
            if p.stem not in names:
                names.append(p.stem)
    return names


def load_rules_config(
    *,
    preset: str | None = None,
    config_path: str | Path | None = None,
    inline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Merge optional preset + JSON file + inline dict.

    Returns dict with keys: ``evidence``, ``label_overrides``, ``post_rules``, ``description``.
    """
    merged: dict[str, Any] = {
        "evidence": {},
        "label_overrides": {},
        "post_rules": {},
        "description": "",
    }
    if preset:
        p = _PRESETS_DIR / f"{preset}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Unknown rules preset: {preset!r} (expected {p})")
        merged = _deep_merge(merged, json.loads(p.read_text(encoding="utf-8")))
    if config_path:
        cp = Path(config_path)
        if not cp.is_file():
            raise FileNotFoundError(cp)
        merged = _deep_merge(merged, json.loads(cp.read_text(encoding="utf-8")))
    if inline:
        merged = _deep_merge(merged, inline)
    return merged


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def evidence_config_from_rules(rules_config: dict[str, Any] | None) -> dict[str, Any]:
    if not rules_config:
        return {}
    return dict(rules_config.get("evidence") or {})


def rules_assign_config_from_rules(rules_config: dict[str, Any] | None) -> dict[str, Any]:
    if not rules_config:
        return {}
    out: dict[str, Any] = {
        "label_overrides": dict(rules_config.get("label_overrides") or {}),
        "post_rules": dict(rules_config.get("post_rules") or {}),
    }
    if "ontology" in rules_config:
        out["ontology"] = str(rules_config.get("ontology") or "v3").lower()
    if rules_config.get("disabled_labels"):
        out["disabled_labels"] = list(rules_config.get("disabled_labels") or [])
    if rules_config.get("suppress_nitro_reporting"):
        out["suppress_nitro_reporting"] = True
    return out
