# SpectraReason API reference

This reference describes the public Python functions and command-line entry points of
SpectraReason at commit `edf8990` (release `v1.0.0`). Every signature below was copied
from the source at that commit. The module and script commands below are run from the
repository root with the root on `PYTHONPATH`; after `pip install -e .` the
`spectrareason` command (section 9.4) works without `PYTHONPATH`.

```bash
export PYTHONPATH="$(pwd)"    # Windows PowerShell: $env:PYTHONPATH = (Get-Location).Path
```

The examples assume the bundled models have been installed with
`bash scripts/setup_bundled_artifacts.sh` (Windows: `.\scripts\setup_bundled_artifacts.ps1`),
which copies them from `data/training/bundled/` into `ml/runs/`.

> **Resolved: the ML advisory layer at `edf8990` did not produce scores.** The bundled v4
> models have since been retrained on the 577-feature layout.
> See [Resolved issue: ML advisory inference](#resolved-issue-ml-advisory-inference-at-edf8990).
> The evidence, rule, guardrail, and report layers work.

---

## 1. Architecture overview

| Stage | Modules | Role |
|-------|---------|------|
| Ingestion and preprocessing | `lib/ftir_foundation.py`, `lib/spectrum.py` | Read JCAMP-DX (`.jdx`) or two-column CSV; detect transmittance vs absorbance; convert to absorbance; baseline-correct (moving minimum or ALS); Savitzky–Golay smoothing; optional [0, 1] scaling. |
| Peak detection | `ml/ftir_peak_picking.py`, `lib/peaks.py` | Sensitivity presets (`conservative`, `balanced`, `sensitive`, `very_sensitive`), peak quality classes, and diagnostic vs weak peak roles. |
| Band library | `ml/ftir_band_library.py` | Structured band definitions (40 entries at this commit) with label, subclass, region, mode, specificity, and importance. |
| Evidence extraction (evidence v2) | `ml/ftir_evidence.py`, `ml/ftir_evidence_features.py`, `ml/ftir_artifacts.py` | Peaks, region statistics, band matches, ratios, local motifs, and artifact flags; flattened into the evidence feature vectors used by the SVMs. |
| Ontology | `ml/ftir_ontology.py`, `ml/fg_smarts_library.py` | v4 functional-group ontology (families, specific groups, local motifs) and the SMARTS used for weak training labels. |
| Rule engine and v3 guardrails | `ml/ftir_rules.py`, `ml/ftir_guardrails.py`, `ml/ftir_rule_config.py`, `ml/ftir_atr.py` | Rule-based assignments from band evidence; v3 soft false-positive control (paired bands, overlap caps, competitor suppression); ambiguity/fallback labels; rule presets. |
| Advisory ML | `ml/student_onnx_infer.py`, `ml/structural_fg_svm.py`, `ml/ftir_ml_refinement.py`, `ml/atom_content_mask.py` | Default Stage B 4-channel 66-head ONNX student (`student_hybrid_cnn_4ch_stageb_clean_66h_wide`) with 43-head fallback (`student_hybrid_cnn_4ch_stageb_clean_43h`), plus one-vs-rest linear SVMs with sigmoid calibration (26-head 577-D fallback); fusion with rule scores (`annotate` keeps rules primary). |
| Orchestration | `ml/ftir_pipeline.py` | Runs evidence → rules (+ guardrails) → optional ML → consensus and returns one structured dictionary. |
| Reports | `reports/structural_fg_svm_kronecker_report.py` and helpers (`reports/product_v1_report.py`, `reports/front_facing_report.py`, `reports/front_consensus.py`, `reports/v4_evidence_report.py`, `reports/report_render.py`, `reports/reproducibility_meta.py`, …) | Interactive HTML reports (front and debug audiences), CSV export, static figures, and MATLAB export. |
| Export | `ml/ftir_export.py` | Long- and wide-format CSV tables of consensus, rules, and band matches. |

Production settings (`docs/PRODUCTION_DEFAULTS.md`): ontology `v4`, guardrails `v3`,
fusion `annotate`, ML guardrails `strict`, report style `product_v1`, audience `front`.

---

## 2. Preprocessing and input

### `lib.spectrum.load_processed_spectrum`

```python
load_processed_spectrum(path: Path) -> ProcessedSpectrum
```

Reads the file with `read_spectrum`, then calls `preprocess_spectrum` with default
settings and the intensity-mode hint from the file. `ProcessedSpectrum` is a frozen
dataclass with fields `name: str` (file name), `path: Path` (resolved), `wn: np.ndarray`,
and `y: np.ndarray`. This is the loader used by the report CLI.

### `lib.ftir_foundation`

```python
read_spectrum(filepath: str | Path) -> tuple[np.ndarray, np.ndarray, IntensityMode]
read_jdx_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray, str]
read_csv_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]
infer_intensity_mode(y: np.ndarray) -> IntensityMode
transmittance_to_absorbance(t: np.ndarray) -> np.ndarray
to_absorbance(y: np.ndarray, mode: IntensityMode = "auto") -> tuple[np.ndarray, IntensityMode]
baseline_movmin(y: np.ndarray, window: int = 151) -> np.ndarray
baseline_als(y: np.ndarray, lam: float = 100000.0, p: float = 0.001, niter: int = 10) -> np.ndarray

preprocess_spectrum(
    wavenumber: np.ndarray,
    intensity: np.ndarray,
    *,
    intensity_mode: IntensityMode = "auto",
    baseline: BaselineMode = "movmin",
    movmin_window: int = 151,
    als_lambda: float = 100000.0,
    als_p: float = 0.001,
    als_iters: int = 10,
    sg_window: int = 11,
    sg_poly: int = 2,
    normalize: bool = True,
    preprocess_backend: PreprocessBackend = "native",
    scp_derivative_order: int = 0,
    scp_resample_points: int | None = None,
    stash_pre_smooth: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]
```

- `IntensityMode = Literal["auto", "transmittance_percent", "transmittance_fraction", "absorbance"]`
- `BaselineMode = Literal["movmin", "als"]`
- `PreprocessBackend = Literal["native", "spectrochempy"]`
- `read_spectrum` returns `(wavenumber, raw_intensity, suggested_mode)`. CSV files always
  return `"auto"`; JCAMP-DX files may return `"absorbance"` or `"transmittance_percent"`
  from their metadata. Unsupported suffixes raise an error; missing files raise
  `FileNotFoundError`.
- CSV ingestion (`read_csv_spectrum`) collapses rows that repeat the exact same
  wavenumber by averaging their intensities, so duplicate x-values cannot create a zero
  step in downstream derivatives. CSVs without repeated wavenumbers are returned unchanged.
- `preprocess_spectrum` returns `(wn, y, info)`. `info` records the intensity mode,
  baseline, normalization range, and backend used.

---

## 3. Peak detection and band library

```python
# ml.ftir_peak_picking
pick_spectral_peaks(
    wavenumber_cm: np.ndarray,
    absorbance: np.ndarray,
    *,
    sensitivity: str | PeakSensitivity = "balanced",
    max_peaks: int = 80,
    peak_min_height: float | None = None,
    peak_min_prominence: float | None = None,
) -> list[dict[str, Any]]

# lib.peaks
find_peaks_simple(
    wavenumber_cm: np.ndarray,
    absorbance: np.ndarray,
    max_peaks: int = 40,
    *,
    sensitivity: str = "balanced",
) -> tuple[list[float], list[float]]

# ml.ftir_band_library
load_band_library(path: Path | None = None, *, prefer_python: bool = True) -> list[dict[str, Any]]
band_by_id(band_id: str) -> dict[str, Any] | None
bands_for_label(label: str) -> list[dict[str, Any]]
all_fg_labels() -> list[str]
```

`PeakSensitivity = Literal["conservative", "balanced", "sensitive", "very_sensitive"]`.
Each peak dictionary includes `wn_cm1`, `height`, `rel_height`, `local_prominence`,
`peak_quality`, `peak_role`, and quality descriptors. Band-library entries have the keys
`id`, `label`, `subclass`, `region_min_cm1`, `region_max_cm1`, `mode`, `specificity`,
`importance`, and `notes`.

---

## 4. Evidence extraction

```python
# ml.ftir_evidence
extract_spectral_evidence(
    wavenumber: np.ndarray,
    absorbance: np.ndarray,
    peaks: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]

# ml.ftir_evidence_features
evidence_feature_vector(
    evidence: dict[str, Any], *, version: str | None = None, feature_set: str | None = None
) -> tuple[list[float], list[str]]
stable_evidence_feature_names(*, version: str | None = None, feature_set: str | None = None) -> list[str]
evidence_feature_version_for_feature_set(feature_set: str | None) -> str

# ml.ftir_artifacts
detect_spectral_artifacts(
    wavenumber: np.ndarray,
    absorbance: np.ndarray,
    evidence: dict[str, Any],
    *,
    measurement: dict[str, Any] | None = None,
) -> dict[str, Any]
```

`extract_spectral_evidence` returns a JSON-serializable dictionary with the keys
`peaks`, `regions`, `band_matches`, `ratios`, `summary`, and `ontology`. With
`config={"ontology": "v4"}` it also adds `local_motifs`, `fg_evidence`, and
`ontology_artifacts`. `summary` includes `n_peaks`, `n_diagnostic_peaks`,
`n_weak_peaks`, `peak_sensitivity`, and `oh_nh_broadness`.

The pipeline attaches `evidence["artifacts"]` (keys `flags`, `cautions`, `summary`)
and `evidence["measurement"]`. Passing `feature_set="spectral+evidence_v2"` selects the
evidence-v2 layout.

---

## 5. Rule engine, presets, and v3 guardrails

```python
# ml.ftir_rules
assign_functional_groups_from_evidence(
    evidence: dict[str, Any],
    band_library: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]
get_effective_fg_rules(config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]

# ml.ftir_guardrails
apply_v3_guardrails(
    assignments: dict[str, Any],
    evidence: dict[str, Any],
    *,
    min_band_support: float = 0.08,
    ontology: str | None = None,
) -> dict[str, Any]

# ml.ftir_rule_config
list_presets() -> list[str]
load_rules_config(
    *,
    preset: str | None = None,
    config_path: str | Path | None = None,
    inline: dict[str, Any] | None = None,
) -> dict[str, Any]
```

- `assign_functional_groups_from_evidence` returns `assignments` (label → entry),
  `top_labels`, `ambiguity_labels`, `guardrails_diagnostics`, `guardrails_version`, and
  `ontology`. Each assignment entry carries `score`, `confidence`, `confidence_class`,
  `evidence_completeness`, `assignment_type`, `ontology_category`, `supporting_peaks`,
  `supporting_bands`, `supporting_band_ids`, `missing_expected_bands`,
  `conflicting_evidence`, `caution_flags`, and `human_readable_summary`.
- Guardrails are selected through `config["guardrails_mode"]` (`none`, `v2`, `v3`).
  With `v3`, `guardrails_version` is `"v3_guarded"`.
- `list_presets()` returns `["conservative", "sensitive", "phenol_alcohol_strict"]`
  (files in `configs/rule_presets/`). `load_rules_config` returns a dictionary with
  `evidence`, `label_overrides`, `post_rules`, and `description`.
- The ontology is chosen with `rules_config["ontology"]`; when it is absent the rules
  default to `"v3"`.

---

## 6. Pipeline orchestrator

### `ml.ftir_pipeline.run_evidence_first_pipeline`

```python
run_evidence_first_pipeline(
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
) -> dict[str, Any]
```

- `MlMode = Literal["none", "basic", "subtle", "both", "legacy"]`
- `FusionMode = Literal["annotate", "weighted", "gate", "ml_only"]`
- `wn` and `y` must already be preprocessed (for example by `load_processed_spectrum`).
- `basic_model` receives the v4 **family** bundle and `subtle_model` the v4 **specific**
  bundle (the CLI names `--family-model` and `--specific-model` are aliases).
- **Defaults differ from the CLI.** The Python default is `guardrails_mode="v2"`, while the
  report CLI defaults to `--guardrails v3`. With no `rules_config`, the ontology is `v3`.
  Pass `guardrails_mode="v3"` and `rules_config={"ontology": "v4"}` to match production.

Returned dictionary:

| Key | Contents |
|-----|----------|
| `evidence` | Output of `extract_spectral_evidence`, plus `measurement` and `artifacts`. |
| `rule_assignments` | Output of `assign_functional_groups_from_evidence` after guardrails. |
| `ml_refinement` | `{"basic": ..., "subtle": ..., "legacy": ...}`; unused entries are `None`. A successful block has `ml_probabilities`, `per_label`, `model_kind`, and `fusion_mode`; a failed block has `ml_error` and empty `ml_probabilities`/`per_label`. |
| `consensus` | `per_label` (label → `rule_score`, `ml_probability_basic`, `ml_probability_subtle`, `ml_probability_legacy`, `final_score`, `agreement_status`, `confidence_class`, `evidence_completeness`, `assignment_type`) and `top_labels` (ranked list of `(label, entry)`, up to 12). |
| `ml_mode`, `fusion_mode`, `guardrails_mode`, `ml_guardrails`, `ontology` | Settings actually used. |
| `warnings` | List of strings, e.g. when ML was requested but no model was loaded. |
| `measurement`, `rules_config_description` | ATR/transmission context and preset description. |

`agreement_status` is one of `rule_and_ml_agree`, `ml_only_warning`, `rule_only`,
`conflict`, or `insufficient_evidence`.

### `ml.ftir_pipeline.load_model_bundle`

```python
load_model_bundle(path: str | Path | None) -> dict[str, Any] | None
```

Loads a `.joblib` bundle. Returns `None` for an empty path, and returns `None` with a
`UserWarning` if the file does not exist (the pipeline then continues evidence-only).

---

## 7. Advisory SVM models

```python
# ml.structural_fg_svm
predict_proba_row(
    artifact: dict[str, Any], *, wn: np.ndarray, y: np.ndarray, md: dict[str, Any]
) -> dict[str, float]

# ml.ftir_ml_refinement
refine_assignments_with_ml(
    rule_assignments: dict[str, Any],
    evidence: dict[str, Any],
    *,
    wn: Any = None,
    y: Any = None,
    md: dict[str, Any] | None = None,
    model_bundle: dict[str, Any] | None = None,
    model_kind: str = "basic",
    fusion_mode: FusionMode = "annotate",
    alpha: float = 0.65,
    beta: float = 0.35,
    gate_min_rule_score: float = 0.15,
    ml_threshold: float = 0.45,
    agree_delta: float = 0.12,
    ml_guardrails: Literal["strict", "moderate", "off"] = "strict",
    ontology: str | None = None,
) -> dict[str, Any]
```

A model bundle (loaded `.joblib`) contains `model`, `scaler`, `labels`,
`feature_names`, `model_kind`, `calibration`, `ml_score_kind`, and `meta`
(including `feature_set`, `feature_dim`, `evidence_feature_names`, `ontology`,
`per_label_thresholds`, and `split`). The bundled v4 models use
`feature_set = "spectral+evidence_v2"` with `feature_dim = 577` (14 spectral window
statistics + 562 evidence-v2 columns + 1 structure flag). The family model has 8 heads and
the specific model has 26.

### Resolved issue: ML advisory inference at `edf8990`

At this commit the current `spectral+evidence_v2` layout produces **577** features
(14 + 562 evidence-v2 columns + 1), but the bundled v4 models were trained on **434**
(14 + 419 + 1). The 419 stored `evidence_feature_names` are a subset of the 562 columns
the current code generates. As a result:

- `predict_proba_row` and `python -m ml.structural_fg_svm predict` raise
  `ValueError: X has 577 features, but StandardScaler is expecting 434 features as input.`
- `run_evidence_first_pipeline(..., ml_mode="both")` does not raise; it stores that message
  in `ml_refinement["basic"]["ml_error"]` and `ml_refinement["subtle"]["ml_error"]` and
  leaves the ML probabilities empty.
- Reports are still written, but the "Calibrated ML probability" column shows "—" and
  "ML agreement" shows `rule_only`. Rules, evidence, and guardrails are unaffected.
- The test suite passes (`213 passed` with Git LFS files and the bundled models installed)
  because no test checks that the bundled models return probabilities.

This applied to outputs at `edf8990`. The bundled v4 models have since been retrained on
the 577-feature layout, so `predict_proba_row` and `run_evidence_first_pipeline(..., ml_mode="both")`
now return calibrated ML probabilities; `ml/tests/test_bundled_v4_models.py` checks that the
bundled models match the live feature dimension and return probabilities without `ml_error`.

---

### Distilled ONNX student (`ml.student_onnx_infer`)

```python
# ml.student_onnx_infer
is_onnxruntime_available() -> bool
build_4ch_from_channel0(channel0: np.ndarray, floor: float = 0.05) -> np.ndarray
prepare_spectrum_channels(wn: np.ndarray, y: np.ndarray, intensity_mode: str = "absorbance") -> np.ndarray
prepare_spectrum_channels_from_processed(wn: np.ndarray, y: np.ndarray) -> np.ndarray
phase_to_onehot(phase_str_or_int: Any) -> np.ndarray
infer_phase_from_metadata(md: dict[str, Any] | None = None, spectrum_path: str | Path | None = None) -> str
load_student_onnx_bundles(model_path: str | Path | None = None, meta_path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]
predict_student_onnx_bundle(bundle: dict[str, Any], *, wn: np.ndarray, y: np.ndarray, md: dict[str, Any] | None = None, evidence: dict[str, Any] | None = None) -> dict[str, float]
```

`StudentHybridCNNOnnx` loads `data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h.onnx`
(3.69 MiB FP32, 4-channel Fresnel+KK pseudo-ATR clean recursive-SMARTS student with `x_ev_raw = 0` pure-spectral passthrough, zero PyTorch at runtime) via `onnxruntime` and outputs calibrated 43-head
probabilities (8 `TRAINABLE_FAMILY_V4` + 26 `TRAINABLE_SPECIFIC_V4` core + 9 `TRAINABLE_SPECIFIC_NEW_V4`). `load_student_onnx_bundles()`
returns a `(family_bundle, specific_bundle)` pair compatible with `predict_proba_row`,
`refine_assignments_with_ml`, `run_evidence_first_pipeline(..., ml_backend="onnx"|"auto")`, and
`spectrareason report batch --ml-backend auto|onnx|student|svm`. Default `auto` prefers the
66-head student and falls back to the 43-head student if that LFS binary is unfetched. When
`onnxruntime` is absent, `ml_backend="auto"` falls back to the bundled 577-D LinearSVC
`.joblib` models; explicit `ml_backend="onnx"` raises `ImportError`.

---

## 8. Report generation and export

### `reports.structural_fg_svm_kronecker_report.run_batch`

```python
run_batch(
    *,
    input_paths: list[Path],
    model_path: Path | None,
    basic_model_path: Path | None,
    subtle_model_path: Path | None,
    out_path: Path,
    page_title: str,
    subtitle: str,
    max_peaks: int,
    hover_top_fg: int,
    ml_mode: str = "auto",
    fusion_mode: str = "annotate",
    include_evidence: bool = True,
    include_ml: bool = True,
    include_consensus: bool = True,
    include_robustness: bool = False,
    rules_config: dict[str, Any] | None = None,
    export_csv_dir: Path | None = None,
    guardrails_mode: str = "v3",
    ml_guardrails: str = "strict",
    report_density: str = "balanced",
    report_style: str = "product_v1",
    report_audience: str | None = None,
    peak_sensitivity: str = "balanced",
    visual_theme: str = "default",
    anonymize_metadata: bool = False,
    export_static_figures: bool = False,
    # ... further keyword-only display options (peak labels, shading, ruler,
    #     static export, deconvolution, ATR metadata); see the CLI flags below
) -> tuple[Path, list[dict[str, Any]]]
```

All parameters are keyword-only. The function returns `(report_path, pipeline_batch)`,
where each `pipeline_batch` item is `{"spectrum", "path", "pipeline"}`. For normal use,
prefer the CLI (`batch` subcommand), which maps its flags onto these parameters.

### `ml.ftir_export.export_pipeline_batch_csv`

```python
export_pipeline_batch_csv(
    batch: list[dict[str, Any]], out_dir: str | Path, *, prefix: str = ""
) -> dict[str, Path]
```

`batch` items are `{"spectrum", "path", "pipeline"}`. Writes
`consensus_longform.csv`, `rules_longform.csv`, `consensus_wide.csv`, and
`band_matches_longform.csv`. The report CLI calls this when `--export-csv DIR` is given.

---

## 9. Command-line entry points

### 9.1 HTML reports: `reports/structural_fg_svm_kronecker_report.py`

```text
python reports/structural_fg_svm_kronecker_report.py batch [options] --out OUT
```

Main options (run `... batch --help` for the full list):

| Option | Default | Meaning |
|--------|---------|---------|
| `--inputs PATH [PATH ...]` (alias `--input`) | — | One or more `.jdx` or `.csv` spectra. |
| `--out OUT` (aliases `--out-dir`, `--output`) | required | Output HTML path, or a directory (writes `REPORT.html` inside). |
| `--family-model`, `--specific-model` | — | v4 family/specific `.joblib` (aliases of `--basic-model`/`--subtle-model`). |
| `--model` | — | Legacy SVM `.joblib`. |
| `--ml-mode {auto,none,basic,subtle,both,legacy}` | `auto` | `auto` infers from the models supplied. |
| `--fusion-mode {annotate,weighted,gate,ml_only}` | `annotate` | How ML scores combine with rules. |
| `--ontology {v3,v4}` | rules default (`v3`) | Rule and evidence ontology. |
| `--guardrails {none,v2,v3}` | `v3` | Guardrail level. |
| `--ml-guardrails {strict,moderate,off}` | `strict` | How ML may combine with weak evidence. |
| `--rules-preset`, `--rules-config` | — | Preset name or JSON override. |
| `--report-style {legacy,product_v1}` | `product_v1` | Layout. |
| `--report-audience {front,debug}` | `front` for `product_v1` | Spectroscopist report vs full diagnostics. |
| `--visual-theme {default,matlab,dark}` | `default` | Styling. |
| `--peak-sensitivity {conservative,balanced,sensitive,very_sensitive}` | `balanced` | Peak-picking preset. |
| `--max-peaks` | `80` | Peak cap. |
| `--export-csv DIR` | — | Also write CSV tables. |
| `--anonymize-metadata` | off | Strip machine paths from HTML/CSV. |
| `--mode {ATR,transmission,unknown}`, `--atr-crystal`, `--atr-aware` | inferred | Measurement context. |
| `--export-static-figures`, `--static-format {png,svg,pdf}`, `--static-dpi` | off, `png`, `300` | Static figures (Plotly image export needs `kaleido`). |
| `--show-deconvolution` | off | Advisory deconvolution overlay. |

Production front report (README quickstart). No model flags are passed, so `--ml-backend auto` (the default) uses the 66-head ONNX student when `onnxruntime` is installed and the LFS binary is fetched, then falls back to the 43-head student or the bundled 577-D LinearSVC models otherwise:

```bash
python reports/structural_fg_svm_kronecker_report.py batch \
  --inputs examples/spectra/Catechol-120-80-9-IR.jdx \
  --ontology v4 --guardrails v3 --ml-mode both \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --visual-theme matlab --show-region-ruler \
  --out reports/demo_front/REPORT.html
```

Batch run with CSV export and anonymized paths (verified: writes `REPORT.html`,
`INTERPRETATION_NOTES.txt`, `report_consistency_audit.json`, and four CSV files):

```bash
python reports/structural_fg_svm_kronecker_report.py batch \
  --inputs examples/spectra/Catechol-120-80-9-IR.jdx "examples/spectra/Benzoic acid - 65-85-0-IR.jdx" \
  --ontology v4 --guardrails v3 --ml-mode both \
  --family-model ml/runs/struct_fg_family_v4_ontology_latest.joblib \
  --specific-model ml/runs/struct_fg_specific_v4_ontology_latest.joblib \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --export-csv reports/batch_demo/csv --anonymize-metadata \
  --out reports/batch_demo/REPORT.html
```

### 9.2 Model utilities: `python -m ml.structural_fg_svm`

```text
python -m ml.structural_fg_svm {build-dataset,pubchem-smoke,pubchem-resolve,train,evaluate,predict,explain} ...
```

| Subcommand | Purpose | Required options |
|------------|---------|------------------|
| `build-dataset` | Build NPZ + `.meta.json` from a NIST SQLite index. | `--nist-index`, `--out-prefix` |
| `train` | Train an OvR SVM on a built dataset. | `--dataset-prefix` |
| `evaluate` | Print labels, label counts, and feature count of a saved model as JSON. | `--model` |
| `predict` | Score one `.csv` or `.jdx` spectrum. | `--model`, `--spectrum` |
| `explain` | Per-label linear coefficients and spectral window reference. | `--model` |
| `pubchem-smoke`, `pubchem-resolve` | Check or preview PubChem structure resolution. | — |

`predict` also accepts `--title`, `--cas`, `--formula`, `--elements`, and
`--skip-atom-fg-mask`. `evaluate` works at `edf8990`; `predict` currently fails for
the bundled v4 models (see the known issue above).

### 9.3 Rule presets: `python -m ml.calibrate_rules`

```text
python -m ml.calibrate_rules {batch,list-presets}
```

### 9.4 `spectrareason` command

After `pip install -e .` (see `pyproject.toml`), the `spectrareason` console command is
available without setting `PYTHONPATH`:

| Command | Equivalent to |
|---------|---------------|
| `spectrareason report batch ...` | `python reports/structural_fg_svm_kronecker_report.py batch ...` (section 9.1) |
| `spectrareason svm <subcommand> ...` | `python -m ml.structural_fg_svm <subcommand> ...` (section 9.2) |
| `spectrareason rules <subcommand> ...` | `python -m ml.calibrate_rules <subcommand> ...` (section 9.3) |
| `spectrareason --help`, `spectrareason --version` | Show the command list and the installed version. |

Each command forwards its remaining arguments unchanged, so the options listed above apply.

---

## 10. Python examples

All examples were run from the repository root with `PYTHONPATH` set, on Python 3.11 with
the pinned dependencies from `requirements.txt`.

### Example 1: interpret one JCAMP-DX spectrum

```python
from pathlib import Path

from lib.spectrum import load_processed_spectrum
from ml.ftir_pipeline import load_model_bundle, run_evidence_first_pipeline

path = Path("examples/spectra/Catechol-120-80-9-IR.jdx")
ps = load_processed_spectrum(path)  # read .jdx/.csv, convert to absorbance, baseline, smooth, scale

family = load_model_bundle("ml/runs/struct_fg_family_v4_ontology_latest.joblib")
specific = load_model_bundle("ml/runs/struct_fg_specific_v4_ontology_latest.joblib")

result = run_evidence_first_pipeline(
    ps.wn,
    ps.y,
    md={"title": path.stem, "name": path.stem, "xunits": "1/CM"},
    ml_mode="both",
    fusion_mode="annotate",
    basic_model=family,      # --family-model on the CLI
    subtle_model=specific,   # --specific-model on the CLI
    rules_config={"ontology": "v4"},
    guardrails_mode="v3",
    ml_guardrails="strict",
    spectrum_path=path,
)

print("ontology:", result["ontology"], "| guardrails:", result["rule_assignments"]["guardrails_version"])
for label, entry in result["consensus"]["top_labels"][:6]:
    print(f"{label:24s} rule={entry['rule_score']:.3f} final={entry['final_score']:.3f} "
          f"{entry['confidence_class']} / {entry['agreement_status']}")

for amb in result["rule_assignments"]["ambiguity_labels"]:
    print("ambiguity:", amb["id"], "->", amb["related_labels"])
print("artifact summary:", result["evidence"]["artifacts"]["summary"])

for key in ("basic", "subtle"):
    block = result["ml_refinement"][key] or {}
    if block.get("ml_error"):
        print(f"ML ({key}) unavailable:", block["ml_error"])
```

Observed output at `edf8990`:

```text
ontology: v4 | guardrails: v3_guarded
alkene                   rule=0.627 final=0.627 supported / rule_only
aromatic                 rule=0.480 final=0.480 tentative / rule_only
alcohol                  rule=0.480 final=0.480 tentative / rule_only
phenol                   rule=0.480 final=0.480 tentative / rule_only
siloxane                 rule=0.350 final=0.350 tentative / rule_only
amide                    rule=0.320 final=0.320 overlap_limited / insufficient_evidence
ambiguity: hydroxy_containing -> ['phenol', 'alcohol']
ambiguity: fingerprint_C_O_or_Si_O_overlap -> ['siloxane', 'silicone_or_silane', 'ether', 'aryl_ether']
artifact summary: water_vapor_or_moisture_like, fingerprint_crowding, possible_baseline_artifact, possible_saturation
ML (basic) unavailable: X has 577 features, but StandardScaler is expecting 434 features as input.
ML (subtle) unavailable: X has 577 features, but StandardScaler is expecting 434 features as input.
```

The two ambiguity labels show how SpectraReason reports uncertainty: the hydroxy family is
supported, but alcohol vs phenol is not decided, and the fingerprint C–O / Si–O region is
flagged as overlapping.

### Example 2: preprocessing, peaks, and band evidence for a JCAMP-DX spectrum

```python
from pathlib import Path

from lib.ftir_foundation import preprocess_spectrum, read_spectrum
from ml.ftir_evidence import extract_spectral_evidence
from ml.ftir_peak_picking import pick_spectral_peaks

path = Path("examples/spectra/Benzoic acid - 65-85-0-IR.jdx")
wn_raw, intensity, hint = read_spectrum(path)          # hint from ##YUNITS for JDX; "auto" for CSV
wn, y, info = preprocess_spectrum(wn_raw, intensity, intensity_mode=hint)

peaks = pick_spectral_peaks(wn, y, sensitivity="sensitive")
evidence = extract_spectral_evidence(wn, y, config={"ontology": "v4"})

print(path.name, "points:", wn.size, "| intensity mode:", info["intensity_mode"])
print("picked peaks:", len(peaks))
print("evidence peaks:", evidence["summary"]["n_peaks"],
      "| diagnostic:", evidence["summary"]["n_diagnostic_peaks"])
matched = [m["band_id"] for m in evidence["band_matches"] if m["matched"]]
print("matched library bands:", len(matched), "of", len(evidence["band_matches"]))
```

Observed output:

```text
Benzoic acid - 65-85-0-IR.jdx points: 3364 | intensity mode: transmittance_percent
picked peaks: 21
evidence peaks: 21 | diagnostic: 17
matched library bands: 22 of 40
```

### Example 3: generate an HTML report

The report generator is normally used through its CLI (section 9.1). The same run can be
reproduced with the command shown there; the CLI prints a JSON summary containing the
report path.

---

## 11. Stability

SpectraReason does not yet declare a stable public Python API. Module paths and function
signatures may change between minor releases until a packaged `spectrareason` API is
published. Pin a release tag or commit when results must be reproducible, and record the
commit reported in each report's reproducibility metadata.
