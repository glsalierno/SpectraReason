"""Tests for packaging metadata and the `spectrareason` console entry point."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _console_script() -> str | None:
    candidate = Path(sys.executable).with_name("spectrareason")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("spectrareason")


def test_packages_importable_without_pythonpath(tmp_path: Path) -> None:
    code = "import lib, ml, ml.cli, reports, reports.structural_fg_svm_kronecker_report"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,  # outside the repository, so the root is not implicitly on sys.path
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_help_and_version_in_process(capsys: pytest.CaptureFixture[str]) -> None:
    cli = importlib.import_module("ml.cli")
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "spectrareason <command>" in out
    assert "report" in out and "svm" in out

    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip().startswith("spectrareason ")

    assert cli.main([]) == 0
    assert cli.main(["no-such-command"]) == 2


def test_cli_delegates_help_to_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    cli = importlib.import_module("ml.cli")
    assert cli.main(["report", "batch", "--help"]) == 0
    assert "--inputs" in capsys.readouterr().out
    assert cli.main(["svm", "--help"]) == 0
    assert "predict" in capsys.readouterr().out
    # sys.argv must be restored after delegation.
    assert sys.argv[0] != "spectrareason report"


def test_console_script_help_and_version_without_pythonpath(tmp_path: Path) -> None:
    script = _console_script()
    if script is None:
        pytest.skip("spectrareason console script not installed (run: pip install -e .)")
    for flag in ("--help", "--version"):
        proc = subprocess.run(
            [script, flag], cwd=tmp_path, env=_clean_env(), capture_output=True, text=True, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        assert "spectrareason" in proc.stdout
    proc = subprocess.run(
        [script, "--version"], cwd=tmp_path, env=_clean_env(), capture_output=True, text=True, timeout=120
    )
    assert proc.stdout.strip() == "spectrareason 1.1.0"


def test_pyproject_declares_entry_point() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'spectrareason = "ml.cli:main"' in text
    assert 'requires-python = ">=3.10"' in text


def test_trapezoid_compat_matches_numpy() -> None:
    from ml._numpy_compat import trapezoid

    y = np.array([0.0, 1.0, 2.0, 1.0])
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert float(trapezoid(y, x)) == pytest.approx(3.5)
