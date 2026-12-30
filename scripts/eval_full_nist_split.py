"""Score rule calls on a local NIST IR corpus and its seed-13 test split.

Spectra and the compound table stay outside the repository. The rule layer is
scored on every supplied spectrum. The seed-13 molecule-grouped test split
(GroupShuffleSplit, test_size 0.2, random_state 13) is reported separately.
Model-head metrics, when requested, are computed on that test split only.

Reports per-group TP, FP, FN, recall, and false-call rate with Wilson 95%
intervals, separately for gas and condensed spectra, for supported calls and
for supported-or-tentative calls. Panel CAS numbers can be flagged and
excluded in a sensitivity check.

The script does not download spectra and does not substitute a smaller corpus
when --require-n is set.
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


def panel_cas_from_manifests(manifest_dir: Path) -> set[str]:
    cas: set[str] = set()
    if not manifest_dir.is_dir():
        return cas
    for path in sorted(manifest_dir.glob("*.json")):
        if path.name == "index.json":
            continue
        panel = json.loads(path.read_text(encoding="utf-8"))
        for klass in panel.get("classes") or []:
            for item in klass.get("compounds") or []:
                if isinstance(item, dict) and item.get("cas"):
                    cas.add(str(item["cas"]).strip())
    return cas


def load_cas_list(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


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
    parser.add_argument("--split", choices=("test", "train", "all"), default="all")
    parser.add_argument("--ml-mode", choices=("none", "both"), default="none")
    parser.add_argument("--require-n", type=int, default=0, help="Exit unless this many spectra are scored")
    parser.add_argument("--panel-manifests", default="", help="Directory of tuning-panel JSON manifests")
    parser.add_argument("--panel-cas", default="", help="Optional extra CAS list used in tuning panels")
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
    for row, keep in zip(prepared, mask):
        row["test_split"] = bool(keep)
    panel_cas: set[str] = set()
    if args.panel_manifests:
        panel_cas |= panel_cas_from_manifests(Path(args.panel_manifests))
    if args.panel_cas:
        panel_cas |= load_cas_list(Path(args.panel_cas))
    for row in prepared:
        row["panel"] = row["cas"] in panel_cas

    if args.split == "test":
        selected = [row for row in prepared if row["test_split"]]
    elif args.split == "train":
        selected = [row for row in prepared if not row["test_split"]]
    else:
        selected = list(prepared)
    if args.limit:
        selected = selected[: args.limit]
    if args.require_n and len(selected) != args.require_n:
        raise SystemExit(
            f"required {args.require_n} spectra, found {len(selected)}; refusing to score a different corpus"
        )

    # Rule calls stay model-free on the full corpus. Model heads, if requested,
    # are applied only on the held-out test split.
    scored: list[dict[str, Any]] = []
    for i, row in enumerate(selected, start=1):
        use_ml = args.ml_mode == "both" and bool(row["test_split"])
        try:
            calls = run_rules(
                Path(row["file"]),
                phase=row["phase"],
                title=row["title"],
                ml_mode="both" if use_ml else "none",
            )
        except Exception:
            skipped["pipeline"] += 1
            continue
        scored.append({**row, "calls": calls, "ml_applied": use_ml})
        if i % 100 == 0:
            print(f"scored {i}/{len(selected)}", flush=True)

    test_rows = [row for row in scored if row["test_split"]]
    held_rows = [row for row in scored if not row["panel"]]
    report = {
        "seed": args.seed,
        "test_size": args.test_size,
        "split": args.split,
        "ml_mode": args.ml_mode,
        "n_corpus": len(prepared),
        "n_scored": len(scored),
        "n_test_split": len(test_rows),
        "n_panel_flagged": sum(1 for row in scored if row["panel"]),
        "panel_cas": sorted(panel_cas),
        "skipped": dict(skipped),
        "all": {
            "supported": score_counts(scored, TRAINABLE_SPECIFIC_V4, "supported"),
            "supported_or_tentative": score_counts(scored, TRAINABLE_SPECIFIC_V4, "tentative"),
        },
        "test_split": {
            "supported": score_counts(test_rows, TRAINABLE_SPECIFIC_V4, "supported"),
            "supported_or_tentative": score_counts(test_rows, TRAINABLE_SPECIFIC_V4, "tentative"),
        },
        "excluding_panel_spectra": {
            "supported": score_counts(held_rows, TRAINABLE_SPECIFIC_V4, "supported"),
            "supported_or_tentative": score_counts(held_rows, TRAINABLE_SPECIFIC_V4, "tentative"),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"n_corpus": len(prepared), "n_scored": len(scored), "out": str(out)}))


if __name__ == "__main__":
    main()
