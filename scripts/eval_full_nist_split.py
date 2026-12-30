"""Score rule calls on an external NIST spectrum list.

The caller supplies the spectra directory and a CSV of spectrum IDs and labels.
Nothing is downloaded, and no spectrum path is hard-coded.

The CSV must contain ``spectrum_id`` and ``file``. ``file`` is resolved under
``--spectra``. Optional columns are ``phase``, ``cas``, and ``nist_index``.
Label columns use the v4 specific names (``nitro``, ``amide``, ...). If label
columns are absent, ``smiles`` is required and labels are assigned from SMARTS.

Reports per-group TP, FP, FN, recall, and false-call rate with Wilson 95%
intervals, separately for gas and condensed spectra, for supported calls and
for supported-or-tentative calls. Per-spectrum rows are written beside the
summary. Model-head scoring, when requested, is limited to rows marked
``test_split=1``.

``--spectrum-list`` is the evaluation set. ``--exclude-list`` removes rows from
that set. ``benchmarks/nist_rule_tuning_spectra.csv`` is an exclude list, not a
spectrum list: it has ``cas``, ``nist_index``, and ``phase``, and no ``file`` or
label columns. A tuning-manifest row excludes a spectrum-list row when ``cas``
and ``nist_index`` match. The spectrum list therefore needs those two columns
when that manifest is passed to ``--exclude-list``. ``--out`` and ``--rows-out``
must point outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from rdkit import Chem

from lib.spectrum import load_processed_spectrum
from ml.ftir_ontology import TRAINABLE_SPECIFIC_V4, infer_v4_specific_smarts
from ml.ftir_pipeline import run_evidence_first_pipeline

SUPPORTED = {"supported", "strong", "very_strong"}
TENTATIVE = {"supported", "strong", "very_strong", "tentative"}
Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return None, None
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def phase_from_state(state: str) -> str:
    low = state.lower()
    if any(token in low for token in ("gas", "vapor", "vapour")):
        return "gas"
    return "condensed"


def state_from_jcamp(path: Path) -> str:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:80]:
        if line.upper().startswith("##STATE="):
            return line.split("=", 1)[1].strip()
    return ""


def load_spectrum_list(path: Path) -> list[dict[str, str]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows or "spectrum_id" not in rows[0] or "file" not in rows[0]:
        raise SystemExit("spectrum list must contain spectrum_id and file columns")
    return rows


def labels_for_row(row: dict[str, str]) -> dict[str, int]:
    if all(label in row and str(row.get(label) or "") != "" for label in TRAINABLE_SPECIFIC_V4):
        return {label: int(row[label]) for label in TRAINABLE_SPECIFIC_V4}
    smiles = str(row.get("smiles") or "").strip()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        raise SystemExit(f"spectrum {row.get('spectrum_id')} needs label columns or a valid smiles value")
    labels = infer_v4_specific_smarts(mol, list(TRAINABLE_SPECIFIC_V4))
    return {label: int(labels.get(label, 0)) for label in TRAINABLE_SPECIFIC_V4}


def _called(confidence: str, mode: str) -> bool:
    if mode == "supported":
        return confidence in SUPPORTED
    return confidence in TENTATIVE


def score_counts(rows: list[dict[str, Any]], labels: tuple[str, ...], mode: str) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for phase in ("gas", "condensed"):
        phase_rows = [row for row in rows if row["phase"] == phase]
        phase_report: dict[str, Any] = {}
        for label in labels:
            tp = fp = fn = tn = 0
            for row in phase_rows:
                truth = bool(row["labels"].get(label))
                called = _called(str(row["calls"].get(label) or ""), mode)
                if truth and called:
                    tp += 1
                elif truth and not called:
                    fn += 1
                elif (not truth) and called:
                    fp += 1
                else:
                    tn += 1
            pos = tp + fn
            neg = fp + tn
            rec_lo, rec_hi = wilson_interval(tp, pos)
            fpr_lo, fpr_hi = wilson_interval(fp, neg)
            phase_report[label] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "n_pos": pos,
                "n_neg": neg,
                "recall": (tp / pos) if pos else None,
                "recall_wilson95": [rec_lo, rec_hi],
                "false_call_rate": (fp / neg) if neg else None,
                "false_call_wilson95": [fpr_lo, fpr_hi],
            }
        report[phase] = {"n": len(phase_rows), "groups": phase_report}
    return report


def run_rules(path: Path, *, phase: str, title: str, ml_mode: str) -> dict[str, str]:
    spectrum = load_processed_spectrum(path)
    result = run_evidence_first_pipeline(
        spectrum.wn,
        spectrum.y,
        md={"title": title, "state": phase},
        ml_mode=ml_mode,
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=path,
        spectrum_is_processed=True,
    )
    assignments = ((result.get("rule_assignments") or {}).get("assignments") or {})
    return {
        label: str((assignments.get(label) or {}).get("confidence_class") or "")
        for label in TRAINABLE_SPECIFIC_V4
    }


def refuse_inside_repo(path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    resolved = path.resolve()
    if resolved == repo or repo in resolved.parents:
        raise SystemExit("output path must be outside the repository")


def load_exclude_list(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    ids: set[str] = set()
    keys: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "spectrum_id" in fieldnames or ("cas" in fieldnames and "nist_index" in fieldnames):
            for row in reader:
                spectrum_id = str(row.get("spectrum_id") or "").strip()
                if spectrum_id:
                    ids.add(spectrum_id)
                cas = str(row.get("cas") or "").strip()
                nist_index = str(row.get("nist_index") or "").strip()
                if cas and nist_index:
                    keys.add((cas, nist_index))
        else:
            handle.seek(0)
            for line in handle:
                text = line.strip()
                if text and text != "spectrum_id":
                    ids.add(text)
    return ids, keys


def row_is_excluded(row: dict[str, str], ids: set[str], keys: set[tuple[str, str]]) -> bool:
    spectrum_id = str(row.get("spectrum_id") or "").strip()
    if spectrum_id and spectrum_id in ids:
        return True
    cas = str(row.get("cas") or "").strip()
    nist_index = str(row.get("nist_index") or "").strip()
    return bool(cas and nist_index and (cas, nist_index) in keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", required=True, help="Directory containing the JCAMP files")
    parser.add_argument("--spectrum-list", required=True, help="CSV of spectrum IDs, files, and labels")
    parser.add_argument("--out", required=True, help="JSON summary path")
    parser.add_argument("--rows-out", default="", help="Optional per-spectrum CSV path")
    parser.add_argument(
        "--exclude-list",
        default="",
        help="Optional CSV of spectrum_id values, or cas and nist_index pairs, to exclude",
    )
    parser.add_argument("--ml-mode", choices=("none", "both"), default="none")
    parser.add_argument("--require-n", type=int, default=0)
    args = parser.parse_args()

    refuse_inside_repo(Path(args.out))
    if args.rows_out:
        refuse_inside_repo(Path(args.rows_out))

    spectra_dir = Path(args.spectra)
    listed = load_spectrum_list(Path(args.spectrum_list))
    exclude_ids: set[str] = set()
    exclude_keys: set[tuple[str, str]] = set()
    if args.exclude_list:
        exclude_ids, exclude_keys = load_exclude_list(Path(args.exclude_list))
    scored: list[dict[str, Any]] = []
    skipped = 0
    excluded = 0
    for i, row in enumerate(listed, start=1):
        spectrum_id = str(row.get("spectrum_id") or "").strip()
        if row_is_excluded(row, exclude_ids, exclude_keys):
            excluded += 1
            continue
        path = spectra_dir / str(row["file"])
        if not path.is_file():
            skipped += 1
            continue
        state = str(row.get("phase") or row.get("state") or state_from_jcamp(path))
        phase = phase_from_state(state)
        test_split = str(row.get("test_split") or "").strip() in {"1", "true", "True"}
        use_ml = args.ml_mode == "both" and test_split
        try:
            calls = run_rules(
                path,
                phase=phase,
                title=str(row.get("title") or spectrum_id),
                ml_mode="both" if use_ml else "none",
            )
        except Exception:
            skipped += 1
            continue
        scored.append(
            {
                "spectrum_id": spectrum_id,
                "cas": str(row.get("cas") or ""),
                "nist_index": str(row.get("nist_index") or ""),
                "phase": phase,
                "test_split": test_split,
                "labels": labels_for_row(row),
                "calls": calls,
                "ml_applied": use_ml,
            }
        )
        if i % 200 == 0:
            print(f"read {i}/{len(listed)} scored {len(scored)}", flush=True)

    if args.require_n and len(scored) != args.require_n:
        raise SystemExit(
            f"required {args.require_n} spectra, scored {len(scored)}; refusing a different corpus"
        )

    test_rows = [row for row in scored if row["test_split"]]
    report = {
        "n_listed": len(listed),
        "n_scored": len(scored),
        "n_skipped": skipped,
        "n_excluded": excluded,
        "n_exclude_entries": len(exclude_ids) + len(exclude_keys),
        "n_test_split": len(test_rows),
        "ml_mode": args.ml_mode,
        "all": {
            "supported": score_counts(scored, TRAINABLE_SPECIFIC_V4, "supported"),
            "supported_or_tentative": score_counts(scored, TRAINABLE_SPECIFIC_V4, "tentative"),
        },
        "test_split": {
            "supported": score_counts(test_rows, TRAINABLE_SPECIFIC_V4, "supported"),
            "supported_or_tentative": score_counts(test_rows, TRAINABLE_SPECIFIC_V4, "tentative"),
        },
        "rows": [
            {
                "spectrum_id": row["spectrum_id"],
                "cas": row["cas"],
                "nist_index": row["nist_index"],
                "phase": row["phase"],
                "test_split": row["test_split"],
                "labels": row["labels"],
                "calls": row["calls"],
            }
            for row in scored
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows_out = Path(args.rows_out) if args.rows_out else out.with_suffix(".rows.csv")
    refuse_inside_repo(rows_out)
    with rows_out.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["spectrum_id", "cas", "nist_index", "phase", "test_split"]
        for label in TRAINABLE_SPECIFIC_V4:
            fieldnames.extend([f"label_{label}", f"call_{label}"])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in scored:
            flat = {
                "spectrum_id": row["spectrum_id"],
                "cas": row["cas"],
                "nist_index": row["nist_index"],
                "phase": row["phase"],
                "test_split": int(bool(row["test_split"])),
            }
            for label in TRAINABLE_SPECIFIC_V4:
                flat[f"label_{label}"] = row["labels"][label]
                flat[f"call_{label}"] = row["calls"][label]
            writer.writerow(flat)
    print(json.dumps({"n_scored": len(scored), "out": str(out), "rows_out": str(rows_out)}))


if __name__ == "__main__":
    main()
