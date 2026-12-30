"""`spectrareason` command-line interface.

Thin wrapper around the existing entry points, so installed commands behave
exactly like the documented module and script invocations:

    spectrareason report batch ...   ->  python reports/structural_fg_svm_kronecker_report.py batch ...
    spectrareason svm <subcommand>   ->  python -m ml.structural_fg_svm <subcommand>
    spectrareason rules <subcommand> ->  python -m ml.calibrate_rules <subcommand>

Works after `pip install -e .` without setting `PYTHONPATH`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

_COMMANDS: dict[str, str] = {
    "report": "Build interactive HTML reports for one or more spectra (report `batch`).",
    "svm": "Advisory SVM utilities: build-dataset, train, evaluate, predict, explain, ...",
    "rules": "Rule presets: list-presets, batch.",
    "kd-gate": "Rule calls before KD gating, KD probabilities, and gated tiers.",
}


def _version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python >= 3.10 always has it
        return "unknown"
    try:
        return version("spectrareason")
    except PackageNotFoundError:
        return "unknown (package not installed)"


def _usage() -> str:
    lines = [
        "usage: spectrareason <command> [options]",
        "       spectrareason [--help | --version]",
        "",
        "Evidence-first, ambiguity-aware FTIR interpretation.",
        "",
        "commands:",
    ]
    width = max(len(k) for k in _COMMANDS)
    for name, help_text in _COMMANDS.items():
        lines.append(f"  {name:<{width}}  {help_text}")
    lines += [
        "",
        "Run `spectrareason <command> --help` (or `spectrareason report batch --help`)",
        "to see the options of a command.",
        "",
        "Bundled models are expected under `ml/runs/` in a repository checkout;",
        "install them with `bash scripts/setup_bundled_artifacts.sh`.",
    ]
    return "\n".join(lines)


def _delegate(prog: str, target: Callable[[], int | None], args: Sequence[str]) -> int:
    old_argv = sys.argv
    sys.argv = [prog, *args]
    try:
        result = target()
    except SystemExit as exc:  # argparse --help / usage errors
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    finally:
        sys.argv = old_argv
    return int(result or 0)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if args[0] in ("-V", "--version"):
        print(f"spectrareason {_version()}")
        return 0

    command, rest = args[0], args[1:]
    if command == "report":
        from reports.structural_fg_svm_kronecker_report import main as report_main

        return _delegate("spectrareason report", report_main, rest)
    if command == "svm":
        from ml.structural_fg_svm import main as svm_main

        return _delegate("spectrareason svm", svm_main, rest)
    if command == "rules":
        from ml.calibrate_rules import main as rules_main

        return _delegate("spectrareason rules", rules_main, rest)
    if command == "kd-gate":
        from ml.kd_gate_cli import main as kd_gate_main

        return _delegate("spectrareason kd-gate", kd_gate_main, rest)

    print(f"spectrareason: unknown command {command!r}\n", file=sys.stderr)
    print(_usage(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
