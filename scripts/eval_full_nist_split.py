"""Score rule calls on a molecule-grouped NIST test split.

Spectra and the compound table stay outside the repository. The default split
is GroupShuffleSplit with test_size 0.2 and random_state 13, grouped by
InChIKey when present and otherwise by CAS.

Reports per-group TP, FP, FN, recall, and false-call rate with Wilson 95%
intervals, separately for gas and condensed spectra, for supported calls and
for supported-or-tentative calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from rdkit import Chem
from sklearn.model_selection import GroupShuffleSplit

from lib.spectrum import load_processed_spectrum
from ml.ftir_ontology import TRAINABLE_SPECIFIC_V4, infer_v4_specific_smarts
from ml.ftir_pipeline import run_evidence_first_pipeline

SUPPORTED = {"supported", "strong"}
TENTATIVE = {"supported", "strong", "tentative"}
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


def load_compounds(path: Path) -> dict[str, dict[str, str]]:
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        cas = str(row.get("cas") or "").strip()
        if cas:
            out[cas] = {
                "cas": cas,
                "title": str(row.get("title") or row.get("name") or cas),
                "smiles": str(row.get("smiles") or row.get("SMILES") or ""),
                "inchikey": str(row.get("inchikey") or row.get("INCHIKEY") or ""),
            }
    return out


def discover_spectra(spectra_dir: Path) -> list[dict[str, str]]:
    manifest = spectra_dir / "manifest.csv"
    rows: list[dict[str, str]] = []
    if manifest.is_file():
        for row in csv.DictReader(manifest.open(encoding="utf-8")):
            cas = str(row.get("cas") or "").strip()
            fname = str(row.get("file") or "").strip()
            if not cas or not fname:
                continue
            path = spectra_dir / "jdx" / fname
            if not path.is_file():
                path = spectra_dir / fname
            if path.is_file():
                rows.append({"cas": cas, "file": str(path), "state": str(row.get("state") or "")})
        return rows
    for path in sorted(spectra_dir.rglob("*.jdx")):
        stem = path.stem
        cas = stem.rsplit("_", 1)[0] if "_" in stem else stem
        rows.append({"cas": cas, "file": str(path), "state": state_from_jcamp(path)})
    return rows


def molecule_key(compound: dict[str, str]) -> str:
    return compound.get("inchikey") or compound["cas"]


def assign_test_mask(groups: list[str], *, test_size: float, seed: int) -> list[bool]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    index = list(range(len(groups)))
    _train, test = next(splitter.split(index, groups=groups))
    mask = [False] * len(groups)
    for i in test:
        mask[int(i)] = True
    return mask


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
    calls: dict[str, str] = {}
    for label in TRAINABLE_SPECIFIC_V4:
        entry = assignments.get(label) or {}
        calls[label] = str(entry.get("confidence_class") or "")
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", required=True, help="Directory of NIST JCAMP files")
    parser.add_argument("--compounds", required=True, help="JSON or CSV with cas, smiles, inchikey")
    parser.add_argument("--out", required=True, help="JSON report path")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--ml-mode", choices=("none", "both"), default="both")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    spectra_dir = Path(args.spectra)
    compounds = load_compounds(Path(args.compounds))
    discovered = discover_spectra(spectra_dir)
    prepared: list[dict[str, Any]] = []
    skipped = defaultdict(int)
    for item in discovered:
        compound = compounds.get(item["cas"])
        if compound is None or not compound.get("smiles"):
            skipped["no_structure"] += 1
            continue
        mol = Chem.MolFromSmiles(compound["smiles"])
        if mol is None:
            skipped["bad_structure"] += 1
            continue
        state = item.get("state") or state_from_jcamp(Path(item["file"]))
        phase = phase_from_state(state)
        labels = infer_v4_specific_smarts(mol, list(TRAINABLE_SPECIFIC_V4))
        prepared.append(
            {
                "cas": item["cas"],
                "file": item["file"],
                "phase": phase,
                "state": state,
                "title": compound["title"],
                "group": molecule_key(compound),
                "labels": {k: int(v) for k, v in labels.items()},
            }
        )
    prepared.sort(key=lambda row: (row["cas"], row["file"]))
    mask = assign_test_mask([row["group"] for row in prepared], test_size=args.test_size, seed=args.seed)
    if args.split == "test":
        selected = [row for row, keep in zip(prepared, mask) if keep]
    elif args.split == "train":
        selected = [row for row, keep in zip(prepared, mask) if not keep]
    else:
        selected = prepared
    if args.limit:
        selected = selected[: args.limit]

    scored: list[dict[str, Any]] = []
    for i, row in enumerate(selected, start=1):
        try:
            calls = run_rules(Path(row["file"]), phase=row["phase"], title=row["title"], ml_mode=args.ml_mode)
        except Exception:
            skipped["pipeline"] += 1
            continue
        scored.append({**row, "calls": calls})
        if i % 100 == 0:
            print(f"scored {i}/{len(selected)}", flush=True)

    report = {
        "seed": args.seed,
        "test_size": args.test_size,
        "split": args.split,
        "ml_mode": args.ml_mode,
        "n_corpus": len(prepared),
        "n_scored": len(scored),
        "skipped": dict(skipped),
        "supported": score_counts(scored, TRAINABLE_SPECIFIC_V4, "supported"),
        "supported_or_tentative": score_counts(scored, TRAINABLE_SPECIFIC_V4, "tentative"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"n_corpus": len(prepared), "n_scored": len(scored), "out": str(out)}))


if __name__ == "__main__":
    main()
