"""Tests for the agent skill file (skills/spectrareason-ftir/SKILL.md)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILL_PATH = ROOT / "skills" / "spectrareason-ftir" / "SKILL.md"


def test_skill_file_exists() -> None:
    """The skill file must exist at the expected location."""
    assert SKILL_PATH.is_file(), f"Skill file not found at {SKILL_PATH.relative_to(ROOT)}"


def test_skill_yaml_frontmatter_parses() -> None:
    """The skill file must have valid YAML frontmatter with name and description."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    assert content.startswith("---"), "Skill file must start with YAML frontmatter delimiter '---'"
    parts = content.split("---", 2)
    assert len(parts) >= 3, "Skill file must have opening and closing '---' delimiters for frontmatter"

    frontmatter_text = parts[1].strip()
    assert frontmatter_text, "YAML frontmatter must not be empty"

    try:
        import yaml

        frontmatter = yaml.safe_load(frontmatter_text)
    except ImportError:
        frontmatter = _parse_simple_yaml(frontmatter_text)

    assert isinstance(frontmatter, dict), "Frontmatter must parse to a dictionary"
    assert "name" in frontmatter, "Frontmatter must include 'name' field"
    assert "description" in frontmatter, "Frontmatter must include 'description' field"
    assert frontmatter["name"] == "spectrareason-ftir", f"Skill name should be 'spectrareason-ftir', got {frontmatter['name']!r}"
    assert len(frontmatter["description"]) > 20, "Description should be meaningful (>20 chars)"


def _parse_simple_yaml(text: str) -> dict[str, str]:
    """Minimal YAML parser for key: value pairs when PyYAML is not available."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            result[key.strip()] = value.strip()
    return result


def test_skill_references_valid_cli_flags() -> None:
    """Every CLI flag mentioned in the skill file must be accepted by the CLI parser."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    flag_pattern = re.compile(r"--([a-z][a-z0-9-]*)")
    mentioned_flags = set(flag_pattern.findall(content))

    assert mentioned_flags, "Skill file should reference at least some CLI flags"

    from reports.structural_fg_svm_kronecker_report import main as report_main
    import argparse
    import sys

    old_argv = sys.argv
    try:
        sys.argv = ["test", "batch", "--help"]
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd")
        p_b = sub.add_parser("batch")

        sys.argv = ["spectrareason", "report", "batch", "--help"]
        try:
            report_main()
        except SystemExit:
            pass
    finally:
        sys.argv = old_argv

    from io import StringIO
    import contextlib

    help_output = StringIO()
    old_argv = sys.argv
    try:
        sys.argv = ["test", "batch", "--help"]
        with contextlib.redirect_stdout(help_output):
            try:
                report_main()
            except SystemExit:
                pass
    finally:
        sys.argv = old_argv

    help_text = help_output.getvalue()

    accepted_flags = set(flag_pattern.findall(help_text))

    universal_flags = {"help", "version"}
    mentioned_flags -= universal_flags

    invalid_flags = mentioned_flags - accepted_flags
    assert not invalid_flags, (
        f"Skill file references CLI flags not accepted by the parser: {sorted(invalid_flags)}\n"
        f"Mentioned: {sorted(mentioned_flags)}\n"
        f"Accepted: {sorted(accepted_flags)}"
    )


def test_skill_has_required_sections() -> None:
    """The skill file must have key sections for agent usability."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    required_sections = [
        "When to Use",
        "Installation",
        "CLI Usage",
        "Output Schema",
        "Scientific Guardrails",
    ]

    for section in required_sections:
        assert section.lower() in content.lower(), f"Skill file should have a '{section}' section"


def test_skill_no_absolute_local_paths() -> None:
    """The skill file must not contain absolute local paths or machine-specific references."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    def _build_patterns() -> list[tuple[str, str]]:
        sep = "\\"
        return [
            (r"[A-Za-z]:" + sep + sep + "Users" + sep + sep, "Windows user path"),
            ("/" + "home" + "/[a-z]", "Linux home path"),
            ("/" + "Users" + "/[A-Za-z]", "macOS user path"),
            ("/" + "mnt" + "/", "Mount point"),
            ("/" + "media" + "/", "Media mount"),
            ("One" + "Drive", "Cloud sync folder"),
            ("Drop" + "box", "Cloud sync folder"),
            (r"@[a-z0-9-]+\." + "local" + r"\b", "Local hostname"),
        ]

    for pattern, description in _build_patterns():
        matches = re.findall(pattern, content, re.IGNORECASE)
        assert not matches, f"Skill file contains {description}: {matches}"


def test_skill_references_correct_file_formats() -> None:
    """The skill file should mention the supported file formats."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    assert ".jdx" in content.lower(), "Skill should mention .jdx (JCAMP-DX) format"
    assert ".csv" in content.lower(), "Skill should mention .csv format"
    assert "jcamp" in content.lower(), "Skill should mention JCAMP-DX"


def test_skill_mentions_key_output_fields() -> None:
    """The skill file should document key output fields."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    key_fields = [
        "confidence_class",
        "agreement_status",
        "rule_score",
        "final_score",
        "supported",
        "tentative",
    ]

    for field in key_fields:
        assert field in content, f"Skill should document '{field}' output field"


def test_skill_includes_negative_evidence_guidance() -> None:
    """The skill should include guidance on using absent bands to separate candidates."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    assert "absent" in content.lower(), "Skill should mention checking absent bands"
    assert "missing" in content.lower(), "Skill should mention missing expected bands"
    negative_evidence_terms = ["tie-break", "negative-evidence", "absent diagnostic"]
    assert any(term.lower() in content.lower() for term in negative_evidence_terms), (
        "Skill should include negative-evidence tie-breaking guidance"
    )


def test_skill_includes_scientific_guardrails() -> None:
    """The skill must include scientific guardrails about FTIR limitations."""
    content = SKILL_PATH.read_text(encoding="utf-8")

    guardrail_concepts = [
        "functional group",
        "not",
        "structure",
    ]
    for concept in guardrail_concepts:
        assert concept.lower() in content.lower(), f"Skill should discuss '{concept}' in guardrails"

    orthogonal_techniques = ["MS", "NMR", "mass spectrometry"]
    assert any(tech in content for tech in orthogonal_techniques), (
        "Skill should recommend orthogonal techniques for full structure elucidation"
    )
