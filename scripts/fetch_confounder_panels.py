"""Fetch public NIST WebBook IR spectra for confounder panels.

Downloads are evaluation data and must be written outside the repository.
Only NIST Chemistry WebBook JCAMP records are requested.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def fetch_one(cas: str, index: int) -> bytes:
    cid = "C" + cas.replace("-", "")
    url = f"https://webbook.nist.gov/cgi/cbook.cgi?JCAMP={cid}&Index={index}&Type=IR"
    request = urllib.request.Request(url, headers={"User-Agent": "SpectraReason-eval"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def panel_compounds(panel: dict) -> list[dict]:
    rows: list[dict] = []
    for klass in panel.get("classes") or []:
        for compound in klass.get("compounds") or []:
            rows.append(compound)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, help="Directory of panel JSON manifests")
    parser.add_argument("--out", required=True, help="Output directory outside the repository")
    args = parser.parse_args()
    out = Path(args.out)
    repo = Path(__file__).resolve().parents[1]
    resolved = out.resolve()
    if resolved == repo or repo in resolved.parents:
        raise SystemExit("output directory must be outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for path in sorted(Path(args.manifests).glob("*.json")):
        if path.name == "index.json":
            continue
        panel = json.loads(path.read_text(encoding="utf-8"))
        for compound in panel_compounds(panel):
            cas = str(compound["cas"])
            if cas in seen:
                continue
            seen.add(cas)
            dest = out / f"{cas}.jdx"
            if dest.exists() and dest.stat().st_size > 200:
                continue
            payload = b""
            for index in (0, 1, 2):
                try:
                    payload = fetch_one(cas, index)
                except Exception:
                    payload = b""
                if payload.startswith(b"##") or b"##TITLE" in payload[:200]:
                    break
                payload = b""
                time.sleep(0.2)
            if payload:
                dest.write_bytes(payload)
                print("saved", cas)
            else:
                print("missing", cas)
            time.sleep(0.25)


if __name__ == "__main__":
    main()
