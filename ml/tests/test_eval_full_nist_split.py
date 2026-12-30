"""Wilson intervals and spectrum-list checks for the NIST rule evaluation script."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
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


def test_spectrum_list_requires_id_and_file(tmp_path: Path) -> None:
    mod = _load()
    path = tmp_path / "spectra.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["spectrum_id", "file", "phase", "nitro"])
        writer.writeheader()
        writer.writerow({"spectrum_id": "nist-1", "file": "example.jdx", "phase": "gas", "nitro": "1"})
    rows = mod.load_spectrum_list(path)
    assert rows[0]["spectrum_id"] == "nist-1"
    assert mod.phase_from_state(rows[0]["phase"]) == "gas"


def test_tuning_manifest_excludes_matching_cas_and_index() -> None:
    mod = _load()
    ids, keys = mod.load_exclude_list(ROOT / "benchmarks" / "nist_rule_tuning_spectra.csv")
    assert not ids
    assert ("100-00-5", "0") in keys
    assert mod.row_is_excluded({"spectrum_id": "x", "cas": "100-00-5", "nist_index": "0"}, ids, keys)
    assert not mod.row_is_excluded({"spectrum_id": "x", "cas": "100-00-5", "nist_index": "99"}, ids, keys)


def test_output_inside_repository_is_refused() -> None:
    mod = _load()
    try:
        mod.refuse_inside_repo(ROOT / "rule_eval.json")
    except SystemExit as exc:
        assert "outside the repository" in str(exc)
    else:
        raise AssertionError("expected output inside the repository to be refused")


def test_excluded_rows_are_counted_separately_from_exclude_list_size(tmp_path: Path) -> None:
    mod = _load()
    spectrum_list = tmp_path / "spectrum_list.csv"
    exclude_list = tmp_path / "exclude.csv"
    out = tmp_path / "report.json"
    with spectrum_list.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["spectrum_id", "file", "cas", "nist_index", "phase", "smiles"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "spectrum_id": "keep",
                "file": "Benzoic acid - 65-85-0-IR.jdx",
                "cas": "65-85-0",
                "nist_index": "0",
                "phase": "condensed",
                "smiles": "O=C(O)c1ccccc1",
            }
        )
        writer.writerow(
            {
                "spectrum_id": "drop",
                "file": "Benzoic acid - 65-85-0-IR.jdx",
                "cas": "100-00-5",
                "nist_index": "0",
                "phase": "gas",
                "smiles": "c1ccccc1",
            }
        )
        writer.writerow(
            {
                "spectrum_id": "missing",
                "file": "missing.jdx",
                "cas": "50-00-0",
                "nist_index": "0",
                "phase": "gas",
                "smiles": "C=O",
            }
        )
    with exclude_list.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cas", "nist_index", "phase"])
        writer.writeheader()
        writer.writerow({"cas": "100-00-5", "nist_index": "0", "phase": "gas"})
        writer.writerow({"cas": "999-99-9", "nist_index": "0", "phase": "gas"})
    argv = [
        "eval_full_nist_split.py",
        "--spectra",
        str(ROOT / "examples" / "spectra"),
        "--spectrum-list",
        str(spectrum_list),
        "--exclude-list",
        str(exclude_list),
        "--out",
        str(out),
        "--rows-out",
        str(tmp_path / "rows.csv"),
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        mod.main()
    finally:
        sys.argv = old_argv
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_listed"] == 3
    assert report["n_scored"] == 1
    assert report["n_skipped"] == 1
    assert report["n_excluded"] == 1
    assert report["n_exclude_entries"] == 2
    assert report["n_listed"] == report["n_scored"] + report["n_skipped"] + report["n_excluded"]


def test_phase_from_state() -> None:
    mod = _load()
    assert mod.phase_from_state("gas") == "gas"
    assert mod.phase_from_state("Vapor") == "gas"
    assert mod.phase_from_state("liquid") == "condensed"
    assert mod.phase_from_state("") == "condensed"
