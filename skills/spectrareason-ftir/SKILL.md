---
name: spectrareason-ftir
description: Invoke SpectraReason to interpret experimental FTIR spectra with evidence-backed functional group assignments, calibrated probabilities, and explicit uncertainty reporting.
---

# SpectraReason FTIR Interpretation Skill

Use this skill when interpreting **experimental FTIR or IR spectra** to identify functional groups with evidence-backed reasoning. SpectraReason provides **supported vs. tentative calls**, calibrated ML probabilities, explicit ambiguity labels, and artifact warnings.

## When to Use

- Identifying functional groups from an experimental FTIR spectrum (`.jdx` or two-column `.csv` with wavenumber/intensity)
- Generating evidence-based interpretation with explicit uncertainty (supported vs. tentative vs. absent)
- Validating or cross-checking spectroscopist assignments
- Producing machine-readable JSON/CSV for downstream analysis

**Do NOT use** to:
- Determine exact molecular structure or isomer identity (FTIR detects local functional groups, not full connectivity)
- Replace expert spectroscopic confirmation for critical applications
- Analyze non-IR spectroscopy data (Raman, UV-Vis, NMR, MS)

## Installation

From a clone of the repository with Git LFS files pulled:

```bash
cd SpectraReason
git lfs pull
python3 -m pip install -e .
bash scripts/setup_bundled_artifacts.sh  # copies bundled models to ml/runs/
```

Verify installation:

```bash
spectrareason --version
spectrareason report batch --help
```

## Supported File Formats

| Format | Extension | Notes |
|--------|-----------|-------|
| JCAMP-DX | `.jdx` | Primary format; metadata parsed from `##` headers |
| Two-column CSV | `.csv` | Columns: wavenumber (cm⁻¹), intensity; duplicate x-values averaged |

## CLI Usage for Agents

### Generate a JSON-metadata report

The `spectrareason report batch` command writes an interactive HTML report and prints a JSON summary to stdout. For machine consumption, capture the JSON and optionally export CSV tables:

```bash
spectrareason report batch \
  --inputs /path/to/spectrum.jdx \
  --ontology v4 --guardrails v3 --ml-mode both \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --export-csv /path/to/output/csv \
  --out /path/to/output/REPORT.html
```

### Key CLI Flags

| Flag | Values | Default | Purpose |
|------|--------|---------|---------|
| `--inputs` | `PATH [PATH ...]` | required | Input spectrum files |
| `--out` | `PATH` | required | Output HTML path or directory |
| `--ontology` | `v3`, `v4` | `v3` | Rule ontology; **v4 recommended** for production |
| `--guardrails` | `none`, `v2`, `v3` | `v3` | Confidence control; **v3 recommended** |
| `--ml-mode` | `auto`, `none`, `basic`, `subtle`, `both`, `legacy` | `auto` | ML advisory layer |
| `--fusion-mode` | `annotate`, `weighted`, `gate`, `ml_only` | `annotate` | How ML combines with rules; **annotate keeps rules primary** |
| `--ml-guardrails` | `strict`, `moderate`, `off` | `strict` | ML + weak evidence handling |
| `--ml-backend` | `auto`, `onnx`, `student`, `svm` | `auto` | ML backend; auto prefers the 66-head ONNX student, then 43-head / LinearSVC fallback |
| `--export-csv` | `DIR` | — | Also write CSV tables for parsing |
| `--report-audience` | `front`, `debug` | `front` | `front` for clean reports; `debug` for full diagnostics |
| `--mode` | `ATR`, `transmission`, `unknown` | inferred | Measurement mode |
| `--atr-crystal` | `diamond`, `ZnSe`, `Ge`, `Si`, `unknown` | inferred | ATR crystal type (affects Si–O artifacts) |
| `--anonymize-metadata` | flag | off | Strip machine paths from output |

### Production Command Template

```bash
spectrareason report batch \
  --inputs /path/to/spectrum.jdx \
  --ontology v4 --guardrails v3 --ml-mode both \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --visual-theme matlab --show-region-ruler \
  --export-csv /path/to/output/csv \
  --out /path/to/output/REPORT.html
```

## ATR vs. Transmission Mode

Specify `--mode ATR` or `--mode transmission` when known. For ATR:
- Use `--atr-crystal diamond` (or `ZnSe`, `Ge`, `Si`) when known
- Si–O / siloxane bands from diamond ATR are automatically flagged as potential artifacts via `--atr-aware` (on by default for ATR)

## Output Schema

### JSON Summary (stdout)

```json
{
  "report": "/path/to/output/REPORT.html",
  "report_audience": "front",
  "export_csv_dir": "/path/to/output/csv"
}
```

### CSV Export Files

| File | Contents |
|------|----------|
| `consensus_longform.csv` | Per-label: `label`, `rule_score`, `ml_probability_basic`, `ml_probability_subtle`, `final_score`, `agreement_status`, `confidence_class`, `evidence_completeness`, `assignment_type` |
| `consensus_wide.csv` | One row per spectrum with top-N labels as columns |
| `rules_longform.csv` | Rule-only assignments with supporting/missing bands |
| `band_matches_longform.csv` | Matched library bands with region and support scores |

### Key JSON/CSV Fields

| Field | Values | Meaning |
|-------|--------|---------|
| `confidence_class` | `supported`, `tentative`, `overlap_limited`, `insufficient_evidence` | Assignment strength |
| `agreement_status` | `rule_and_ml_agree`, `ml_only_warning`, `rule_only`, `conflict`, `insufficient_evidence` | Rule/ML concordance |
| `rule_score` | 0.0–1.0 | Band-evidence score |
| `final_score` | 0.0–1.0 | Fused rule+ML score (fusion-mode dependent) |
| `ml_probability_basic` | 0.0–1.0 | Calibrated family-level ML probability |
| `ml_probability_subtle` | 0.0–1.0 | Calibrated specific-group ML probability |
| `evidence_completeness` | 0.0–1.0 | Fraction of expected diagnostic bands present |
| `missing_expected_bands` | list of band IDs | Absent bands that would strengthen assignment |
| `caution_flags` | list of strings | Artifact/overlap warnings |

## Interpreting Results

### Confidence Classes

1. **Supported**: Multiple diagnostic bands present; high rule score (≥0.5); strong evidence
2. **Tentative**: Some evidence present but incomplete; rule score 0.3–0.5; needs confirmation
3. **Overlap-limited**: Evidence present but overlapping with competing groups
4. **Insufficient evidence**: Low rule score (<0.3); assignment not reliable

### Negative-Evidence Tie-Breaking

When multiple functional groups have similar scores, check **absent diagnostic bands** to separate them:

| Competing Groups | Key Absent Bands to Check |
|------------------|---------------------------|
| Ester vs. Carboxylic acid | Broad O–H stretch (2500–3300 cm⁻¹) absent → ester |
| Ester vs. Amide | N–H stretch (3100–3500 cm⁻¹) absent → ester |
| Aldehyde vs. Ketone | Aldehyde C–H doublet (2700–2850 cm⁻¹) absent → ketone |
| Alcohol vs. Ether | Broad O–H stretch absent → ether |
| Primary vs. Tertiary amine | N–H stretch absent → tertiary amine |

**Agent workflow**: After getting top candidates, check `missing_expected_bands` and `caution_flags` for each. If a competing group is missing its characteristic diagnostic band while the other has it, prefer the one with the present band.

### Ambiguity Labels

When assignments cannot distinguish between specific groups, the output includes `ambiguity_labels`:

```json
{
  "id": "hydroxy_containing",
  "related_labels": ["phenol", "alcohol"]
}
```

This means the spectrum shows hydroxyl character but cannot determine phenol vs. aliphatic alcohol.

### Artifact Flags

Check `artifacts.summary` and `artifacts.flags` for:
- `water_vapor_or_moisture_like`: Atmospheric interference
- `co2_interference`: CO₂ contamination
- `possible_saturation`: Detector saturation
- `possible_baseline_artifact`: Baseline issues
- `fingerprint_crowding`: Overlapping fingerprint bands
- `siloxane_artifact_likely`: ATR diamond Si–O interference

## Scientific Guardrails

**CRITICAL**: FTIR identifies **functional group motifs**, not complete molecular structures.

1. **Never claim exact structure**: FTIR cannot distinguish isomers, determine connectivity, or identify the full molecule. Report functional groups only.

2. **Never hallucinate molecular formulas**: Unless the input metadata includes CAS or formula, do not invent them.

3. **Recommend orthogonal techniques** when full structure is needed:
   - Mass spectrometry (MS, MS/MS) for molecular weight and fragmentation
   - NMR for connectivity and stereochemistry
   - X-ray crystallography for absolute structure

4. **Report uncertainty honestly**:
   - Quote `confidence_class` and `agreement_status`
   - List `missing_expected_bands` and `caution_flags`
   - Note when multiple interpretations are plausible

5. **Distinguish evidence levels**:
   - "Supported" = high confidence, multiple diagnostic bands
   - "Tentative" = possible, needs confirmation
   - "Absent" = no evidence; not the same as "definitely absent in molecule"

## Example Agent Response Template

> **FTIR Interpretation (SpectraReason)**
>
> **Supported functional groups:**
> - Aromatic ring (confidence: supported, rule_score: 0.72, agreement: rule_and_ml_agree)
>   - Evidence: C=C stretch 1600 cm⁻¹, C–H out-of-plane 810 cm⁻¹
>
> **Tentative assignments:**
> - Phenol (confidence: tentative, rule_score: 0.48)
>   - O–H stretch present but broad; could also be carboxylic acid
>   - Missing: sharp phenolic O–H expected at ~3600 cm⁻¹
>
> **Ambiguity:**
> - Cannot distinguish phenol vs. alcohol from this spectrum alone
>
> **Artifacts/Cautions:**
> - Fingerprint region crowding detected
> - Possible water vapor interference
>
> **Recommendation:** For full structure elucidation, combine with MS for molecular weight and NMR for connectivity.

## Python API (Advanced)

For programmatic access without CLI:

```python
from pathlib import Path
from lib.spectrum import load_processed_spectrum
from ml.ftir_pipeline import run_evidence_first_pipeline

spec = load_processed_spectrum(Path("spectrum.jdx"))
result = run_evidence_first_pipeline(
    spec.wn, spec.y,
    md={"title": "sample", "xunits": "1/CM"},
    ml_mode="both",
    fusion_mode="annotate",
    rules_config={"ontology": "v4"},
    guardrails_mode="v3",
    ml_guardrails="strict",
)

# Access consensus results
for label, entry in result["consensus"]["top_labels"][:5]:
    print(f"{label}: {entry['confidence_class']} (score={entry['final_score']:.2f})")

# Check artifacts
print("Artifacts:", result["evidence"]["artifacts"]["summary"])

# Check ambiguity
for amb in result["rule_assignments"]["ambiguity_labels"]:
    print(f"Ambiguity: {amb['id']} -> {amb['related_labels']}")
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "onnxruntime not found" | Install with `pip install onnxruntime` or use `--ml-backend svm` |
| "Git LFS files not pulled" | Run `git lfs pull` from repository root |
| "Models not found" | Run `bash scripts/setup_bundled_artifacts.sh` |
| "No peaks detected" | Try `--peak-sensitivity sensitive` or `very_sensitive` |
| "All assignments tentative" | Check for artifacts; spectrum may be low quality |

## References

- Repository: [github.com/glsalierno/SpectraReason](https://github.com/glsalierno/SpectraReason)
- Methods: `METHODS.md` in repository
- API reference: `docs/API.md`
- Maintenance: `docs/MAINTENANCE.md`
