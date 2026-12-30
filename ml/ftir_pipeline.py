"""
Evidence-first FTIR functional-group pipeline orchestrator.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_ml_refinement import refine_assignments_with_ml
from ml.ftir_kd_gate import apply_kd_confidence_gate, load_kd_probabilities
from ml.ftir_rule_config import evidence_config_from_rules, resolve_kd_gate_variant, rules_assign_config_from_rules
from ml.ftir_guardrails import (
    attach_interpretation_strength_v4,
    demote_ketone_after_tertiary_amide,
    promote_tertiary_amide_with_ml,
)
from ml.report_suppression import (
    apply_nitro_suppression,
    filter_nitro_band_matches,
    nitro_reporting_suppressed,
)
from ml.ftir_rules import assign_functional_groups_from_evidence
from ml.student_onnx_infer import infer_phase_from_metadata

MlMode = Literal["none", "basic", "subtle", "both", "legacy"]
MlBackend = Literal["auto", "onnx", "student", "svm"]
FusionMode = Literal["annotate", "weighted", "gate", "ml_only"]


def run_evidence_first_pipeline(
    wn: np.ndarray,
    y: np.ndarray,
    *,
    md: dict[str, Any] | None = None,
    peaks: list[dict[str, Any]] | None = None,
    ml_mode: MlMode = "none",
    fusion_mode: FusionMode = "annotate",
    basic_model: dict[str, Any] | None = None,
    subtle_model: dict[str, Any] | None = None,
    legacy_model: dict[str, Any] | None = None,
    evidence_config: dict[str, Any] | None = None,
    rules_config: dict[str, Any] | None = None,
    guardrails_mode: str = "v2",
    ml_guardrails: Literal["strict", "moderate", "off"] = "strict",
    measurement_mode: str | None = None,
    atr_crystal: str | None = None,
    atr_aware: bool | None = None,
    spectrum_path: str | Path | None = None,
    ml_backend: MlBackend | None = None,
    student_model_path: str | Path | None = None,
    student_heads: int | str | None = None,
    spectrum_is_processed: bool = False,
    kd_gate_variant: str | None = None,
) -> dict[str, Any]:
    """
    Full pipeline: evidence → rules → optional ML → consensus.

    Returns structured dict suitable for reports and JSON export.
    """
    md = md or {}
    ev_cfg = {**evidence_config_from_rules(rules_config), **(evidence_config or {})}
    ru_cfg = rules_assign_config_from_rules(rules_config)
    if rules_config and rules_config.get("ontology") is not None:
        on = str(rules_config.get("ontology") or "v3").lower()
        ru_cfg["ontology"] = on
        ev_cfg.setdefault("ontology", on)
    if rules_config and rules_config.get("label_overrides"):
        ru_cfg["label_overrides"] = {
            **(ru_cfg.get("label_overrides") or {}),
            **rules_config["label_overrides"],
        }
    if rules_config and rules_config.get("post_rules"):
        ru_cfg["post_rules"] = rules_config["post_rules"]
    if rules_config and rules_config.get("disabled_labels"):
        ru_cfg["disabled_labels"] = list(rules_config.get("disabled_labels") or [])
    if rules_config and rules_config.get("suppress_nitro_reporting"):
        ru_cfg["suppress_nitro_reporting"] = True

    from ml.ftir_atr import merge_measurement_into_metadata, resolve_atr_context

    measurement = resolve_atr_context(
        path=spectrum_path,
        md=md,
        mode=measurement_mode or ev_cfg.get("measurement_mode"),
        atr_crystal=atr_crystal or ev_cfg.get("atr_crystal"),
        atr_aware=atr_aware if atr_aware is not None else ev_cfg.get("atr_aware"),
    )
    md = merge_measurement_into_metadata(md, measurement)
    evidence = extract_spectral_evidence(wn, y, peaks=peaks, config=ev_cfg, md=md)
    if nitro_reporting_suppressed(rules_config):
        evidence["band_matches"] = filter_nitro_band_matches(list(evidence.get("band_matches") or []))
    # Record phase for rule discriminators without changing band-library windows
    # (gas ester C=O shifts only when the caller already passed state/phase in md).
    if "phase" not in md or not str(md.get("phase") or "").strip():
        inferred = infer_phase_from_metadata(md, spectrum_path=spectrum_path)
        evidence["phase"] = inferred
        if inferred == "gas":
            evidence["gas_phase"] = True
    else:
        evidence["phase"] = str(md.get("phase"))
        if str(md.get("phase")).strip().lower() in {"gas", "vapor", "vapour", "gas_phase"}:
            evidence["gas_phase"] = True
    evidence["measurement"] = measurement
    try:
        from ml.ftir_artifacts import detect_spectral_artifacts

        evidence["artifacts"] = detect_spectral_artifacts(wn, y, evidence, measurement=measurement)
    except Exception:
        evidence["artifacts"] = {"flags": {}, "cautions": [], "summary": "none"}

    if ev_cfg.get("compute_deconv") or ev_cfg.get("include_deconv_for_guardrails"):
        try:
            from ml.ftir_deconvolution import deconv_to_evidence_dict, deconvolve_spectrum

            evidence["deconv"] = deconv_to_evidence_dict(deconvolve_spectrum(wn, y))
        except Exception:
            evidence.setdefault("deconv", {"regions": {}, "disclaimer": "deconv unavailable"})

    ru_cfg["guardrails_mode"] = str(guardrails_mode or "v2").lower()
    rule_result = assign_functional_groups_from_evidence(evidence, config=ru_cfg)

    ml_basic: dict[str, Any] | None = None
    ml_subtle: dict[str, Any] | None = None
    ml_legacy: dict[str, Any] | None = None
    warnings_list: list[str] = []

    effective_backend = "custom"
    if (
        ml_backend is not None
        and ml_mode != "none"
        and basic_model is None
        and subtle_model is None
        and legacy_model is None
    ):
        backend_req = str(ml_backend).strip().lower()
        from ml.student_onnx_infer import (
            is_onnxruntime_available,
            load_student_onnx_bundles,
            prefer_66h_student,
            resolve_auto_student_onnx_paths,
            resolve_bundled_svm_paths,
            resolve_student_onnx_paths,
            student_onnx_artifact_ready,
        )

        prefer_66h = prefer_66h_student(student_heads)
        if backend_req in ("onnx", "student"):
            mp, jp = resolve_student_onnx_paths(student_model_path, prefer_66h=prefer_66h)
            basic_model, subtle_model = load_student_onnx_bundles(model_path=mp, meta_path=jp)
            effective_backend = "student_onnx"
        elif backend_req == "auto":
            mp, jp, _width, fallback_warning = resolve_auto_student_onnx_paths(
                student_model_path,
                student_heads=student_heads,
            )
            if is_onnxruntime_available() and student_onnx_artifact_ready(mp, jp):
                basic_model, subtle_model = load_student_onnx_bundles(model_path=mp, meta_path=jp)
                effective_backend = "student_onnx"
                if fallback_warning:
                    warnings_list.append(fallback_warning)
            else:
                fam_p, spec_p = resolve_bundled_svm_paths()
                if fam_p or spec_p:
                    import joblib

                    basic_model = joblib.load(fam_p) if fam_p else None
                    subtle_model = joblib.load(spec_p) if spec_p else None
                    effective_backend = "svm_fallback"
                    warnings_list.append(
                        "onnxruntime or student ONNX artifact unavailable; using 577-D LinearSVC fallback."
                    )
        elif backend_req == "svm":
            fam_p, spec_p = resolve_bundled_svm_paths()
            if fam_p or spec_p:
                import joblib

                basic_model = joblib.load(fam_p) if fam_p else None
                subtle_model = joblib.load(spec_p) if spec_p else None
                effective_backend = "svm"

    md_ml = dict(md)
    if "phase" not in md_ml:
        md_ml["phase"] = infer_phase_from_metadata(md_ml, spectrum_path=spectrum_path)
    if spectrum_is_processed:
        md_ml["_spectrum_is_processed"] = True

    if ml_mode in ("basic", "both", "legacy") and basic_model is None and legacy_model is None:
        warnings_list.append("basic/legacy ML requested but no model loaded; evidence-only for ML refinement.")
    if ml_mode in ("subtle", "both") and subtle_model is None:
        warnings_list.append("subtle ML requested but no subtle model loaded; skipping subtle refinement.")

    basic_bundle = basic_model or (
        legacy_model if ml_mode in ("basic", "both") and basic_model is None else None
    )
    if basic_bundle is not None and basic_model is None and legacy_model is not None and ml_mode in ("basic", "both"):
        warnings_list.append(
            "Broad-label SVM: using legacy model bundle for basic ML refinement (same artifact as v7)."
        )

    basic_kind = str((basic_bundle or {}).get("model_kind") or (basic_bundle or {}).get("meta", {}).get("model_kind") or "basic")
    subtle_kind = str((subtle_model or {}).get("model_kind") or (subtle_model or {}).get("meta", {}).get("model_kind") or "subtle")

    if ml_mode in ("basic", "both") and basic_bundle is not None:
        ml_basic = refine_assignments_with_ml(
            rule_result,
            evidence,
            wn=wn,
            y=y,
            md=md_ml,
            model_bundle=basic_bundle,
            model_kind=basic_kind,
            fusion_mode=fusion_mode,
            ml_guardrails=ml_guardrails,
            ontology=str(rule_result.get("ontology") or "v3"),
        )
    elif ml_mode == "legacy" and legacy_model is not None:
        ml_legacy = refine_assignments_with_ml(
            rule_result,
            evidence,
            wn=wn,
            y=y,
            md=md_ml,
            model_bundle=legacy_model,
            model_kind="legacy",
            fusion_mode=fusion_mode,
            ml_guardrails=ml_guardrails,
            ontology=str(rule_result.get("ontology") or "v3"),
        )

    if ml_mode in ("subtle", "both") and subtle_model is not None:
        ml_subtle = refine_assignments_with_ml(
            rule_result,
            evidence,
            wn=wn,
            y=y,
            md=md_ml,
            model_bundle=subtle_model,
            model_kind=subtle_kind,
            fusion_mode=fusion_mode,
            ml_guardrails=ml_guardrails,
            ontology=str(rule_result.get("ontology") or "v3"),
        )

    amide_prob = None
    amide_thr = 0.49
    for block in (ml_subtle, ml_basic):
        if not isinstance(block, dict):
            continue
        probs = block.get("ml_probabilities") or {}
        if "amide" in probs:
            amide_prob = float(probs["amide"])
            per = (block.get("per_label") or {}).get("amide") or {}
            if per.get("ml_threshold") is not None:
                amide_thr = float(per["ml_threshold"])
            break
    promote_tertiary_amide_with_ml(
        (rule_result or {}).get("assignments") or {},
        amide_probability=amide_prob,
        amide_threshold=amide_thr,
    )
    demote_ketone_after_tertiary_amide((rule_result or {}).get("assignments") or {})
    gate_variant = resolve_kd_gate_variant(kd_gate_variant)
    assignments = (rule_result or {}).get("assignments") or {}
    if gate_variant != "none":
        gate_probs = {}
        for block in (ml_basic, ml_subtle):
            if isinstance(block, dict):
                gate_probs.update(
                    {str(k): float(v) for k, v in (block.get("ml_probabilities") or {}).items()}
                )
        if len(gate_probs) < 66:
            try:
                gate_probs = load_kd_probabilities(wn, y, md=md_ml, evidence=evidence)
            except Exception as exc:
                warnings_list.append(
                    "KD ONNX model could not be loaded; continuing with rules-only calls. "
                    f"KD gate skipped: {exc}"
                )
                gate_probs = {}
                gate_variant = "none"
        if gate_probs:
            apply_kd_confidence_gate(assignments, gate_probs, variant=gate_variant)
    attach_interpretation_strength_v4(
        (rule_result or {}).get("assignments") or {},
        ontology=str((rule_result or {}).get("ontology") or "v4"),
    )

    consensus = _build_consensus(rule_result, ml_basic, ml_subtle, ml_legacy, fusion_mode=fusion_mode)

    n_heads = None
    for bundle in (basic_bundle, subtle_model, basic_model):
        if not isinstance(bundle, dict):
            continue
        student = bundle.get("student_model")
        raw_heads = getattr(student, "n_heads", None) if student is not None else None
        if raw_heads is None:
            meta = bundle.get("meta") if isinstance(bundle.get("meta"), dict) else {}
            raw_heads = bundle.get("n_heads") or meta.get("n_heads")
        if raw_heads:
            n_heads = int(raw_heads)
            break
    if n_heads is None:
        fam_n = len((ml_basic or {}).get("ml_probabilities") or {})
        spec_n = len((ml_subtle or {}).get("ml_probabilities") or {})
        if fam_n or spec_n:
            n_heads = fam_n + spec_n

    phase = str(md_ml.get("phase") or "unknown")
    measurement = dict(measurement)
    measurement["phase"] = phase

    out = {
        "evidence": evidence,
        "rule_assignments": rule_result,
        "ml_refinement": {
            "basic": ml_basic,
            "subtle": ml_subtle,
            "legacy": ml_legacy,
        },
        "consensus": consensus,
        "ml_mode": ml_mode,
        "ml_backend": effective_backend if effective_backend != "custom" else ("student_onnx" if str((basic_bundle or subtle_model or {}).get("backend") or "") == "student_onnx" else ("svm" if (basic_bundle or subtle_model or legacy_model) else "none")),
        "fusion_mode": fusion_mode,
        "rules_config_description": (rules_config or {}).get("description", ""),
        "warnings": warnings_list,
        "guardrails_mode": guardrails_mode,
        "ml_guardrails": ml_guardrails,
        "ontology": str((rule_result or {}).get("ontology") or ru_cfg.get("ontology") or "v3").lower(),
        "measurement": measurement,
        "phase": phase,
        "n_heads": n_heads,
        "kd_gate_variant": gate_variant,
    }
    if nitro_reporting_suppressed(rules_config):
        apply_nitro_suppression(out)
    return out


def _build_consensus(
    rule_result: dict[str, Any],
    ml_basic: dict[str, Any] | None,
    ml_subtle: dict[str, Any] | None,
    ml_legacy: dict[str, Any] | None,
    *,
    fusion_mode: FusionMode,
) -> dict[str, Any]:
    labels: set[str] = set((rule_result.get("assignments") or {}).keys())
    for block in (ml_basic, ml_subtle, ml_legacy):
        if block:
            labels.update((block.get("per_label") or {}).keys())

    per_label: dict[str, Any] = {}
    for lab in labels:
        rule_score = float((rule_result.get("assignments") or {}).get(lab, {}).get("score", 0))
        ent_b = ((ml_basic or {}).get("per_label") or {}).get(lab) or {}
        ent_s = ((ml_subtle or {}).get("per_label") or {}).get(lab) or {}
        ent_l = ((ml_legacy or {}).get("per_label") or {}).get(lab) or {}
        ml_b = float(ent_b.get("ml_probability") if ent_b.get("ml_probability") is not None else (ent_b.get("ml_score") or 0))
        ml_s = float(ent_s.get("ml_probability") if ent_s.get("ml_probability") is not None else (ent_s.get("ml_score") or 0))
        ml_l = float(ent_l.get("ml_probability") if ent_l.get("ml_probability") is not None else (ent_l.get("ml_score") or 0))
        subtle_direct = lab in ((ml_subtle or {}).get("ml_probabilities") or {})
        basic_direct = lab in ((ml_basic or {}).get("ml_probabilities") or {})
        if subtle_direct:
            ml_max = ml_s
            ml_thr = float(ent_s.get("ml_threshold") or 0.45)
        elif basic_direct:
            ml_max = ml_b
            ml_thr = float(ent_b.get("ml_threshold") or 0.45)
        else:
            ml_max = max(ml_b, ml_s, ml_l)
            ml_thr = float(ent_s.get("ml_threshold") or ent_b.get("ml_threshold") or ent_l.get("ml_threshold") or 0.45)

        if fusion_mode == "ml_only" and ml_max > 0:
            final = ml_max
        elif fusion_mode == "weighted" and ml_max > 0:
            final = 0.65 * rule_score + 0.35 * ml_max
        else:
            ref = ml_basic or ml_legacy or ml_subtle
            if ref and lab in (ref.get("per_label") or {}):
                final = float(ref["per_label"][lab].get("final_score", rule_score))
            else:
                final = rule_score

        rent = (rule_result.get("assignments") or {}).get(lab, {}) or {}
        per_label[lab] = {
            "rule_score": rule_score,
            "ml_probability_basic": ml_b or None,
            "ml_probability_subtle": ml_s or None,
            "ml_probability_legacy": ml_l or None,
            "final_score": round(final, 4),
            "agreement_status": _consensus_agreement(rule_score, ml_max, ml_threshold=ml_thr),
            "confidence_class": rent.get("confidence_class"),
            "evidence_completeness": rent.get("evidence_completeness"),
            "assignment_type": rent.get("assignment_type"),
        }

    onto = str((rule_result or {}).get("ontology") or "v3").lower()

    def _rank_key(item: tuple[str, dict[str, Any]]) -> tuple[int, float]:
        lab, ent = item
        rent = (rule_result.get("assignments") or {}).get(lab, {}) or {}
        cat = str(rent.get("ontology_category") or rent.get("assignment_type") or "")
        if onto == "v4":
            from ml.ftir_ontology import NON_TRAINABLE_V4, TRAINABLE_SPECIFIC_V4

            if lab in NON_TRAINABLE_V4 or cat == "local_motif" or cat == "artifact":
                tier = 3
            elif cat == "specific_fg" or lab in TRAINABLE_SPECIFIC_V4:
                tier = 0
            elif cat in ("family", "fallback") or lab.endswith("_containing") or lab.endswith("_family"):
                tier = 1
            else:
                tier = 2
        else:
            tier = 1 if cat in ("fallback", "family") else 0
        return (tier, -float(ent.get("final_score", 0)))

    top_sorted = sorted(per_label.items(), key=_rank_key)[:12]
    return {
        "per_label": per_label,
        "top_labels": top_sorted,
    }


def _consensus_agreement(
    rule_score: float,
    ml_p: float,
    *,
    rule_threshold: float = 0.35,
    ml_threshold: float = 0.45,
) -> str:
    rule_pos = rule_score >= rule_threshold
    ml_pos = ml_p >= ml_threshold
    if rule_pos and ml_pos:
        return "rule_and_ml_agree"
    if (not rule_pos) and ml_pos:
        return "ml_only_warning" if rule_score < 0.15 else "conflict"
    if rule_pos and (not ml_pos):
        return "rule_only" if ml_p < min(0.2, ml_threshold * 0.5) else "conflict"
    return "insufficient_evidence"


def load_model_bundle(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        warnings.warn(f"Model not found (continuing evidence-only): {p}")
        return None
    import joblib

    return joblib.load(p)
