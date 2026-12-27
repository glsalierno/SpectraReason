"""Offline tests for the 66-head narrator verifier, promotion, retry, and fallback."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from lib.spectrum import load_processed_spectrum
from ml.cli import main as cli_main
from ml.ftir_pipeline import run_evidence_first_pipeline
from ml.narrator_66h import (
    build_messages_66h,
    build_narration_bundle_66h,
    narrate_66h,
    parse_peak_cm1,
    render_leading_fallback,
    required_leading_groups,
    retry_instruction_66h,
    split_primary,
    verify_narrative_66h,
)
from ml.slm_narrator import (
    SLMNarrator,
    is_slm_available,
    narrate_with_fallback,
    reset_slm_narrator_cache,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "spectra"
BENZOIC_ACID = EXAMPLES / "Benzoic acid - 65-85-0-IR.jdx"
NIST_EXAMPLES = sorted(EXAMPLES.glob("*.jdx"))


def _bundle() -> dict:
    return {
        "spectrum_id": "example-ester",
        "phase": {"phase": "condensed", "state": "condensed"},
        "likely_functional_groups": [
            {
                "label": "alkane",
                "calibrated_probability": 0.9912,
                "threshold": 0.590,
                "head_block": "specific",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
            {
                "label": "methyl",
                "calibrated_probability": 0.9720,
                "threshold": 0.560,
                "head_block": "specific",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
            {
                "label": "ester",
                "calibrated_probability": 0.9968,
                "threshold": 0.460,
                "head_block": "specific",
                "rule_confidence_class": "tentative",
                "rule_student_agreement": None,
            },
            {
                "label": "organochlorine",
                "calibrated_probability": 0.8123,
                "threshold": 0.250,
                "head_block": "specific",
                "rule_confidence_class": "tentative",
                "rule_student_agreement": None,
            },
            {
                "label": "carbonyl_containing",
                "calibrated_probability": 0.9401,
                "threshold": 0.530,
                "head_block": "family",
                "rule_confidence_class": "supported",
                "rule_student_agreement": None,
            },
        ],
        "functional_groups": [
            {
                "label": "ester",
                "confidence_class": "tentative",
                "agreement_status": "ml_only_warning",
                "supporting_peaks_cm1": [1735.0],
                "supporting_band_ids": ["ester_co"],
            },
            {
                "label": "organochlorine",
                "confidence_class": "tentative",
                "agreement_status": "ml_only_warning",
                "supporting_peaks_cm1": [750.0],
                "supporting_band_ids": [],
            },
            {
                "label": "alkane",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [2920.0],
                "supporting_band_ids": [],
            },
            {
                "label": "methyl",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [1375.0],
                "supporting_band_ids": [],
            },
            {
                "label": "carbonyl_containing",
                "confidence_class": "supported",
                "supporting_peaks_cm1": [1735.0],
                "supporting_band_ids": ["ester_co"],
            },
        ],
        "tentative_or_borderline_groups": {"student_borderline": [], "rule_tentative": []},
        "matched_peaks": [
            {"wn_cm1": 1735.0, "rel_height": 1.0},
            {"wn_cm1": 2920.0, "rel_height": 0.6},
            {"wn_cm1": 1375.0, "rel_height": 0.4},
            {"wn_cm1": 750.0, "rel_height": 0.3},
        ],
        "matched_bands": [
            {
                "band_id": "ester_co",
                "label": "ester",
                "matched_peak_wavenumbers_cm1": [1735.0],
                "wn_low_cm1": 1715.0,
                "wn_high_cm1": 1750.0,
            }
        ],
        "artifacts": {"cautions": ["Possible baseline tilt in the fingerprint region."]},
        "measurement": {"mode": "ATR"},
    }


def test_high_confidence_specific_promotion_ranks_ahead_of_alkane_methyl() -> None:
    bundle = _bundle()
    primary, _qualified, _contradicted = split_primary(bundle)
    labels = [g["label"] for g in primary]
    assert labels[0] == "ester"
    assert labels.index("ester") < labels.index("alkane")
    assert labels.index("organochlorine") < labels.index("methyl")
    ester = next(g for g in primary if g["label"] == "ester")
    chloro = next(g for g in primary if g["label"] == "organochlorine")
    assert ester["promoted_high_prob_specific"] is True
    assert chloro["promoted_high_prob_specific"] is True
    req = required_leading_groups(bundle)
    assert req[0] == "ester"
    assert "organochlorine" in req


def test_fallback_leads_with_promoted_specific_and_passes_verifier() -> None:
    bundle = _bundle()
    narrative = render_leading_fallback(bundle)
    summary = narrative["summary"].lower()
    assert summary.startswith("the most likely functional groups")
    assert "ester" in summary
    assert summary.index("ester") < summary.index("alkane")
    ver = verify_narrative_66h(bundle, narrative)
    assert ver["passed"], ver["violations"]
    assert narrative["narrator"] == "deterministic_leading_fallback_66h"


def test_verifier_rejects_status_upgrade_and_ungrounded_probability() -> None:
    bundle = _bundle()
    bad = {
        "summary": (
            "The most likely functional groups are ester (calibrated probability 0.9968) "
            "and organochlorine. Ester is strongly supported."
        ),
        "claims": [
            {
                "fg_label": "ester",
                "status": "strong",
                "cited_wavenumbers_cm1": [1735.0],
                "band_ids": ["ester_co"],
            }
        ],
        "artifact_cautions": ["Possible baseline tilt in the fingerprint region."],
        "confirmatory_next_steps": ["Confirm with NMR."],
    }
    ver = verify_narrative_66h(bundle, bad)
    assert ver["passed"] is False
    types = {v["type"] for v in ver["violations"]}
    assert "status_upgrade" in types

    bad_prob = dict(bad)
    bad_prob["summary"] = (
        "The most likely functional groups are ester (calibrated probability 0.1234) "
        "and organochlorine, with alkane afterward."
    )
    bad_prob["claims"][0]["status"] = "tentative"
    ver2 = verify_narrative_66h(bundle, bad_prob)
    assert ver2["passed"] is False
    assert any(v["type"] == "ungrounded_probability" for v in ver2["violations"])


def test_retry_prompt_preserves_flagged_primary_groups() -> None:
    bundle = _bundle()
    text = retry_instruction_66h(
        bundle,
        [{"check": "status_consistency", "type": "status_upgrade", "value": "ester", "detail": "too high"}],
    )
    assert "do NOT delete any functional group" in text
    assert "ester" in text
    assert "organochlorine" in text
    assert "allowed_claim_status" in text
    msgs = build_messages_66h(bundle, previous_output='{"summary":"bad"}', violations=[{"type": "status_upgrade"}])
    assert msgs[-1]["role"] == "user"
    assert "do NOT delete any functional group" in msgs[-1]["content"]
    assert "ester" in msgs[-1]["content"]


def test_narrate_66h_falls_back_without_model_weights() -> None:
    bundle = _bundle()

    def _bad_generator(messages):
        return (
            '{"summary":"No functional group is present.","claims":[],'
            '"artifact_cautions":[],"confirmatory_next_steps":[]}',
            12,
        )

    out = narrate_66h(bundle, _bad_generator, model_label="offline-stub")
    assert out["fallback_used"] is True
    ver = verify_narrative_66h(bundle, out)
    assert ver["passed"], ver["violations"]
    assert "ester" in out["summary"].lower()

    det = narrate_with_fallback(bundle)
    assert det["fallback_used"] is True
    assert verify_narrative_66h(bundle, det)["passed"]
    # Core path must not require SLM weights.
    assert is_slm_available() in (True, False)


def test_parse_peak_cm1_reads_formatted_rule_strings() -> None:
    assert parse_peak_cm1("1451 cm⁻¹") == 1451.0
    assert parse_peak_cm1("1735.4 cm-1") == 1735.4
    assert parse_peak_cm1(1684) == 1684.0
    assert parse_peak_cm1({"wn_cm1": 750.0}) == 750.0
    assert parse_peak_cm1("not-a-peak") is None
    assert parse_peak_cm1("") is None


def _run_real_pipeline(path: Path, *, student_heads: int | str = 43) -> dict:
    ps = load_processed_spectrum(path)
    return run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": path.stem},
        ml_mode="both",
        ml_backend="onnx",
        student_heads=student_heads,
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=path,
        spectrum_is_processed=True,
    )


def test_benzoic_acid_real_spectrum_narration_bundle_verifies() -> None:
    pipeline = _run_real_pipeline(BENZOIC_ACID, student_heads=43)
    bundle = build_narration_bundle_66h(pipeline, spectrum_id=BENZOIC_ACID.name)
    assert bundle["matched_peaks"], "real spectrum should contribute parsed peaks"
    assert bundle["matched_bands"], "band_matches should populate matched_bands"
    assert all(isinstance(b.get("band_id"), str) and b["band_id"] for b in bundle["matched_bands"])
    parsed_support = [
        wn
        for g in bundle["functional_groups"]
        for wn in (g.get("supporting_peaks_cm1") or [])
    ]
    assert parsed_support, "supporting peaks should parse to numbers"
    assert all(isinstance(wn, float) for wn in parsed_support)
    assert bundle["phase"]["phase"] == "condensed"
    assert "unknown spectrum" not in str(bundle["phase"])
    assert bundle["n_heads"] == 43

    fallback = render_leading_fallback(bundle)
    assert "43-head" in fallback["summary"]
    assert "66-head" not in fallback["summary"]
    assert "unknown spectrum" not in fallback["summary"]
    ver = verify_narrative_66h(bundle, fallback)
    assert ver["passed"], ver["violations"]

    wrapped = narrate_with_fallback(bundle)
    assert wrapped["summary"]
    assert verify_narrative_66h(bundle, wrapped)["passed"], wrapped

    ps = load_processed_spectrum(BENZOIC_ACID)
    default_pipeline = run_evidence_first_pipeline(
        ps.wn,
        ps.y,
        md={"title": "Benzoic acid"},
        ml_mode="both",
        ml_backend="auto",
        fusion_mode="annotate",
        guardrails_mode="v3",
        rules_config={"ontology": "v4"},
        spectrum_path=BENZOIC_ACID,
        spectrum_is_processed=True,
    )
    assert default_pipeline["n_heads"] == 66
    default_bundle = build_narration_bundle_66h(default_pipeline, spectrum_id=BENZOIC_ACID.name)
    default_narrative = render_leading_fallback(default_bundle)
    assert "66-head" in default_narrative["summary"]
    assert verify_narrative_66h(default_bundle, default_narrative)["passed"]


_NARRATIVE_BORDERLINE_RE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9 /_-]*?) \(borderline, calibrated probability ([0-9.]+), threshold ([0-9.]+)\)"
)


def _assert_borderline_probability_floor(bundle: dict, narrative: dict) -> None:
    borderline = (bundle.get("tentative_or_borderline_groups") or {}).get("student_borderline") or []
    for group in borderline:
        prob = float(group["calibrated_probability"])
        threshold = float(group["threshold"])
        assert prob >= max(0.5 * threshold, 0.03), (group["label"], prob, threshold)
    for pred in (bundle.get("student_66h") or {}).get("predictions") or []:
        if pred.get("borderline"):
            prob = float(pred["calibrated_probability"])
            threshold = float(pred["threshold"])
            assert prob >= max(0.5 * threshold, 0.03), (pred["label"], prob, threshold)
    summary = str(narrative.get("summary") or "")
    for match in _NARRATIVE_BORDERLINE_RE.finditer(summary):
        label, prob_s, thr_s = match.group(1), match.group(2), match.group(3)
        prob = float(prob_s)
        threshold = float(thr_s)
        assert prob >= max(0.5 * threshold, 0.03), (label, prob, threshold)


def test_borderline_requires_meaningful_probability_floor() -> None:
    pipeline = {
        "ml_refinement": {
            "basic": {"ml_probabilities": {}, "per_label": {}},
            "subtle": {
                "ml_probabilities": {
                    "epoxide": 0.0001,
                    "thioamide": 0.0011,
                    "enamine": 0.0001,
                    "organobromine": 0.1746,
                    "heteroaromatic": 0.4418,
                },
                "per_label": {
                    "epoxide": {"ml_threshold": 0.07},
                    "thioamide": {"ml_threshold": 0.07},
                    "enamine": {"ml_threshold": 0.05},
                    "organobromine": {"ml_threshold": 0.24},
                    "heteroaromatic": {"ml_threshold": 0.45},
                },
            },
        }
    }
    bundle = build_narration_bundle_66h(pipeline, spectrum_id="synthetic-borderline")
    labels = [g["label"] for g in bundle["tentative_or_borderline_groups"]["student_borderline"]]
    assert "epoxide" not in labels
    assert "thioamide" not in labels
    assert "enamine" not in labels
    assert "organobromine" in labels
    assert "heteroaromatic" in labels
    narrative = render_leading_fallback(bundle)
    _assert_borderline_probability_floor(bundle, narrative)
    assert "epoxide" not in narrative["summary"].lower()
    assert "borderline" in narrative["summary"].lower()


@pytest.mark.parametrize("path", NIST_EXAMPLES, ids=lambda p: p.name)
def test_bundled_nist_examples_deterministic_narration(path: Path) -> None:
    pipeline = _run_real_pipeline(path, student_heads=43)
    bundle = build_narration_bundle_66h(pipeline, spectrum_id=path.name)
    assert bundle["matched_peaks"]
    assert bundle["matched_bands"]
    narrative = render_leading_fallback(bundle)
    ver = verify_narrative_66h(bundle, narrative)
    assert ver["passed"], ver["violations"]
    assert narrative["summary"]
    assert "unknown spectrum" not in narrative["summary"]
    _assert_borderline_probability_floor(bundle, narrative)


@pytest.mark.parametrize("path", NIST_EXAMPLES, ids=lambda p: p.name)
def test_bundled_nist_examples_66h_deterministic_narration(path: Path) -> None:
    pipeline = _run_real_pipeline(path, student_heads=66)
    bundle = build_narration_bundle_66h(pipeline, spectrum_id=path.name)
    assert bundle["n_heads"] == 66
    assert bundle["matched_peaks"]
    assert bundle["matched_bands"]
    narrative = render_leading_fallback(bundle)
    ver = verify_narrative_66h(bundle, narrative)
    assert ver["passed"], ver["violations"]
    assert narrative["summary"]
    assert "66-head" in narrative["summary"]
    assert "unknown spectrum" not in narrative["summary"]
    _assert_borderline_probability_floor(bundle, narrative)
    for group in (bundle.get("tentative_or_borderline_groups") or {}).get("student_borderline") or []:
        assert float(group["calibrated_probability"]) >= max(0.5 * float(group["threshold"]), 0.03)


def test_cli_report_batch_narrate_deterministic_on_benzoic_acid(tmp_path: Path) -> None:
    out = tmp_path / "REPORT.html"
    code = cli_main(
        [
            "report",
            "batch",
            "--inputs",
            str(BENZOIC_ACID),
            "--out",
            str(out),
            "--narrate",
            "deterministic",
        ]
    )
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert "Optional narrative" in html
    assert "The most likely functional groups" in html
    assert "deterministic_leading_fallback" in html
    assert "66-head" in html
    assert "unknown spectrum" not in html


def test_narrate_with_fallback_survives_runtime_slm_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_slm_narrator_cache()
    bundle = _bundle()

    monkeypatch.setattr("ml.slm_narrator.is_slm_available", lambda: True)

    def _boom(**_kwargs):
        raise RuntimeError("simulated model download / OOM failure")

    monkeypatch.setattr("ml.slm_narrator.get_cached_slm_narrator", _boom)
    out = narrate_with_fallback(bundle, model_id="offline-missing-model")
    assert out["fallback_used"] is True
    assert verify_narrative_66h(bundle, out)["passed"]
    reset_slm_narrator_cache()


def test_slm_narrator_cache_reuses_loaded_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_slm_narrator_cache()
    bundle = _bundle()
    loads = {"n": 0}

    class _StubNarrator:
        def narrate(self, _bundle):
            narrative = render_leading_fallback(_bundle)
            narrative["fallback_used"] = False
            narrative["model"] = "stub"
            return narrative

    def _create(**_kwargs):
        loads["n"] += 1
        return _StubNarrator()

    monkeypatch.setattr("ml.slm_narrator.is_slm_available", lambda: True)
    monkeypatch.setattr("ml.slm_narrator.create_slm_narrator", _create)
    first = narrate_with_fallback(bundle, model_id="stub-model")
    second = narrate_with_fallback(bundle, model_id="stub-model")
    assert loads["n"] == 1
    assert first["summary"] and second["summary"]
    reset_slm_narrator_cache()


def test_trust_remote_code_defaults_off() -> None:
    params = inspect.signature(SLMNarrator.__init__).parameters
    assert params["trust_remote_code"].default is False
    source = Path(__file__).resolve().parents[1] / "slm_narrator.py"
    text = source.read_text(encoding="utf-8")
    assert "trust_remote_code=True" not in text
    assert "trust_remote_code: bool = False" in text
