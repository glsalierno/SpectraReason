"""Fetch public NIST WebBook IR JCAMP files for rule-band evaluation.

Spectra are evaluation data only and must not be committed. Many gas-phase
NIST records are Sadtler-origin. Write downloads outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import time
import urllib.request
from pathlib import Path


def _phase(state: str) -> str:
    low = state.lower()
    if any(token in low for token in ("gas", "vapor", "vapour")):
        return "gas"
    return "condensed" if state else ""


def fetch_one(cas: str, index: int) -> bytes:
    cid = "C" + cas.replace("-", "")
    url = f"https://webbook.nist.gov/cgi/cbook.cgi?JCAMP={cid}&Index={index}&Type=IR"
    req = urllib.request.Request(url, headers={"User-Agent": "SpectraReason-eval"})
    with urllib.request.urlopen(req, timeout=45) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compounds", required=True, help="CSV with columns group,name,cas")
    parser.add_argument("--out", required=True, help="Output directory outside the repository")
    args = parser.parse_args()
    out = Path(args.out)
    repo = Path(__file__).resolve().parents[1]
    resolved = out.resolve()
    if resolved == repo or repo in resolved.parents:
        raise SystemExit("output directory must be outside the repository")
    (out / "gas").mkdir(parents=True, exist_ok=True)
    (out / "condensed").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(Path(args.compounds).open(encoding="utf-8")))
    manifest: list[dict[str, str]] = []
    for row in rows:
        got = {"gas": False, "condensed": False}
        for index in range(0, 6):
            try:
                data = fetch_one(row["cas"], index)
            except Exception:
                break
            if b"##XYDATA" not in data and b"##TITLE" not in data:
                break
            text = data.decode("utf-8", "ignore")
            state = ""
            for line in text.splitlines()[:80]:
                if line.upper().startswith("##STATE="):
                    state = line.split("=", 1)[1].strip()
                    break
            phase = _phase(state)
            if phase and not got[phase]:
                fname = f"{row['name'].replace(' ', '_')}_{row['cas']}_{index}.jdx"
                (out / phase / fname).write_bytes(data)
                got[phase] = True
                manifest.append(
                    {
                        "group": row["group"],
                        "name": row["name"],
                        "cas": row["cas"],
                        "phase": phase,
                        "index": str(index),
                        "state": state,
                        "file": fname,
                    }
                )
            if got["gas"] and got["condensed"]:
                break
            time.sleep(0.15)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["group", "name", "cas", "phase", "index", "state", "file"]
        )
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
