"""Path-hygiene scanner rejects sandbox and temporary absolute paths."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / ".github" / "scripts" / "check_path_hygiene.py"


def _forbidden_samples() -> list[str]:
    # Build the patterns at runtime so this test file itself stays clean.
    return [
        "/" + "agent" + "/repos/example/report.txt",
        "/" + "opt" + "/cursor/artifacts/report.txt",
        "/" + "root" + "/secret.txt",
        "/" + "tmp" + "/scratch/report.txt",
    ]


def test_path_hygiene_rejects_sandbox_and_temp_paths(tmp_path: Path) -> None:
    for index, sample in enumerate(_forbidden_samples()):
        target = tmp_path / f"leak_{index}.txt"
        target.write_text(f"Re-run with: {sample}\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(CHECKER), "--hook", str(target)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, sample
        assert "path-hygiene" in proc.stdout


def test_path_hygiene_accepts_repo_relative_hint(tmp_path: Path) -> None:
    target = tmp_path / "clean.txt"
    target.write_text(
        "Re-run with: --interpretation-notes reports/reference_snapshots/front/INTERPRETATION_NOTES.txt\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(CHECKER), "--hook", str(target)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
