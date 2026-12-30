"""Confounder panel manifests stay public, complete, and path-clean."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "benchmarks" / "confounders"


def test_confounder_manifests_have_required_fields() -> None:
    index = json.loads((MANIFESTS / "index.json").read_text(encoding="utf-8"))
    assert index["source"] == "NIST Chemistry WebBook IR JCAMP"
    for name in index["panels"]:
        panel = json.loads((MANIFESTS / f"{name}.json").read_text(encoding="utf-8"))
        assert panel["name"] == name
        assert panel["expected_behavior"]
        assert panel["classes"]
        for klass in panel["classes"]:
            assert klass["minimum_count"] >= 1
            assert klass["compounds"]
            for compound in klass["compounds"]:
                assert compound["name"]
                assert compound["cas"]
                assert "sdbs" not in json.dumps(compound).lower()
                assert "sadtler" not in json.dumps(compound).lower()
