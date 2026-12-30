"""Score confounder panels on downloaded NIST JCAMP files.

The spectrum directory must sit outside the repository. Writes a JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lib.spectrum import load_processed_spectrum
from ml.ftir_pipeline import run_evidence_first_pipeline

SUPPORTED = {"supported", "strong", "very_strong"}


def _state(path: Path) -> str:
    state = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.upper().startswith("##STATE"):
            state = line.split("=", 1)[-1].strip().lower()
            break
    if "atr" in state or "attenuated" in state:
        return "atr"
    if any(token in state for token in ("gas", "vapor", "vapour")):
        return "gas"
    return "condensed"


def _supported(assignments: dict, label: str) -> bool:
    entry = assignments.get(label) or {}
    return str(entry.get("confidence_class") or "") in SUPPORTED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True)
    parser.add_argument("--spectra", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration-cas", default="")
    args = parser.parse_args()
    spectra = Path(args.spectra)
    calibration = set()
    if args.calibration_cas:
        calibration = {
            line.strip()
            for line in Path(args.calibration_cas).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    summary = []
    for path in sorted(Path(args.manifests).glob("*.json")):
        if path.name == "index.json":
            continue
        panel = json.loads(path.read_text(encoding="utf-8"))
        problem = str(panel.get("problem") or "")
        classes = []
        for klass in panel.get("classes") or []:
            found = []
            parse_failures = []
            hits = []
            misses = []
            false_calls = []
            overlap = []
            for compound in klass.get("compounds") or []:
                cas = str(compound["cas"])
                spectrum_path = spectra / f"{cas}.jdx"
                if not spectrum_path.exists():
                    continue
                try:
                    spectrum = load_processed_spectrum(spectrum_path)
                except Exception:
                    parse_failures.append(compound["name"])
                    continue
                state = _state(spectrum_path)
                result = run_evidence_first_pipeline(
                    spectrum.wn,
                    spectrum.y,
                    md={"title": compound["name"], "state": "gas" if state == "gas" else "condensed"},
                    ml_mode="both",
                    ml_backend="auto",
                    guardrails_mode="v3",
                    rules_config={"ontology": "v4"},
                    spectrum_path=spectrum_path,
                    spectrum_is_processed=True,
                )
                assignments = result["rule_assignments"]["assignments"]
                label = {
                    "amide": "amide",
                    "nitro": "nitro",
                    "siloxane": "siloxane",
                    "phenol": "phenol",
                    "amine": "secondary_amine",
                }.get(problem)
                called = _supported(assignments, label) if label else False
                confidence = str((assignments.get(label) or {}).get("confidence_class") or "") if label else ""
                peaks = result["evidence"].get("peaks") or []
                fingerprint_peaks = sum(
                    1 for peak in peaks if 600.0 <= float(peak.get("wn_cm1") or 0) <= 1500.0
                )
                row = {
                    "name": compound["name"],
                    "cas": cas,
                    "state": state,
                    "called": called,
                    "confidence_class": confidence,
                    "fingerprint_peaks": fingerprint_peaks,
                    "calibration_overlap": cas in calibration,
                }
                found.append(row)
                if cas in calibration:
                    overlap.append(compound["name"])
                role = klass.get("role")
                if role == "true_positive":
                    (hits if called else misses).append(compound["name"])
                elif role == "hard_negative" and called:
                    false_calls.append(compound["name"])
            classes.append(
                {
                    "class_id": klass.get("class_id"),
                    "role": klass.get("role"),
                    "minimum_count": klass.get("minimum_count"),
                    "found": len(found),
                    "parse_failures": parse_failures,
                    "hits": hits,
                    "misses": misses,
                    "false_calls": false_calls,
                    "calibration_overlap": overlap,
                    "rows": found,
                }
            )
        summary.append({"panel": panel.get("name"), "classes": classes})
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
