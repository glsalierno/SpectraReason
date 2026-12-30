"""Wilson intervals and the seed-13 molecule split used by the full NIST rule evaluation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "eval_full_nist_split.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_full_nist_split", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wilson_interval_matches_known_bounds() -> None:
    mod = _load()
    lo, hi = mod.wilson_interval(0, 100)
    assert lo is not None and lo < 1e-12
    assert hi is not None and 0.03 < hi < 0.04
    lo, hi = mod.wilson_interval(50, 100)
    assert lo is not None and hi is not None
    assert lo < 0.5 < hi
    assert mod.wilson_interval(0, 0) == (None, None)


def test_seed_13_split_keeps_a_molecule_on_one_side() -> None:
    mod = _load()
    groups = [f"mol-{i // 2}" for i in range(40)]
    mask = mod.assign_test_mask(groups, test_size=0.2, seed=13)
    assert any(mask) and not all(mask)
    by_group: dict[str, set[bool]] = {}
    for group, flag in zip(groups, mask):
        by_group.setdefault(group, set()).add(flag)
    assert all(len(flags) == 1 for flags in by_group.values())
    again = mod.assign_test_mask(groups, test_size=0.2, seed=13)
    assert again == mask


def test_panel_cas_reads_confounder_manifests() -> None:
    mod = _load()
    cas = mod.panel_cas_from_manifests(ROOT / "benchmarks" / "confounders")
    assert "108-95-2" in cas
    assert len(cas) >= 20


def test_phase_from_state() -> None:
    mod = _load()
    assert mod.phase_from_state("gas") == "gas"
    assert mod.phase_from_state("Vapor") == "gas"
    assert mod.phase_from_state("liquid") == "condensed"
    assert mod.phase_from_state("") == "condensed"
