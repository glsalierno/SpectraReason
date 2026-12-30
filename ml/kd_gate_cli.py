"""CLI for rule calls before KD gating, KD probabilities, and gated calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.ftir_kd_gate import evaluate_spectrum_kd_gate
from ml.ftir_rule_config import resolve_kd_gate_variant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score one spectrum with rule calls, KD probabilities, and gated tiers."
    )
    parser.add_argument("--spectrum", required=True, help="Spectrum file to score")
    parser.add_argument(
        "--variant",
        default=None,
        help="KD gate variant: none, off, A, or B. Defaults to SPECTRAREASON_KD_GATE, then B.",
    )
    parser.add_argument("--state", default="", help="Optional phase, for example gas")
    parser.add_argument("--out", default="", help="Optional JSON path outside the repository")
    args = parser.parse_args(argv)
    variant = resolve_kd_gate_variant(args.variant)
    result = evaluate_spectrum_kd_gate(Path(args.spectrum), variant=variant, state=args.state or None)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
