# Methods

## NIST FTIR reference data and local indexing

Experimental and reference infrared spectra were sourced from the **NIST Chemistry WebBook** IR collection, distributed through the community **NistChemData** mirror (Chernyshov, 2024), which packages WebBook-extracted JCAMP-DX (`.jdx`) records and related archives. Raw archives were ingested without full extraction using a ZIP-native indexer (`nistchemdata.py`) that assigns each spectrum a stable `reference_id`, stores JCAMP metadata as JSON, and writes paired wavenumber and absorbance arrays (`wn_json`, `y_json`) into a local **SQLite** index (version 7 build: `nistchemdata_ir_index_v7_fresh.sqlite`).

At index time, each spectrum was read with a JCAMP/CSV reader and passed through a unified preprocessing pipeline (`ftir_foundation.preprocess_spectrum`): wavenumbers were sorted ascending; transmittance was converted to absorbance when needed; a **rolling-minimum baseline** (151-point window) was subtracted; **Savitzky–Golay** smoothing (window 11, polynomial order 2) was applied; and absorbance was scaled to **[0, 1]** on the processed grid. These stored arrays were used for training feature extraction unless noted otherwise.

For dataset construction, an additional **NIST FTIR cm⁻¹ guard** was applied: metadata `xunits` were inspected, micrometer axes were converted to wavenumbers (ν = 10⁴/λ), and spectra with fewer than 32 points or span &lt; 200 cm⁻¹ were excluded so band-based features remained on a consistent wavenumber scale.

## Structure enrichment (PubChem)

Where CAS registry numbers, compound names, or file-path hints were available in NIST metadata, structures were resolved through the **PubChem PUG REST** API (Kim et al., 2023), with results cached on disk (`pubchem_structure_cache_v7.json` / `ml/runs/pubchem_train_writable.json`) to limit repeated requests. Successful hits were **canonicalized with RDKit** (`MolToSmiles`, isomeric). Across the v7 build, approximately **92.3%** of rows received a network-resolved structure, **4.3%** were ambiguous, and **0.6%** were misses, with no persistent network errors logged in the build metadata. v4 ontology training sets used **`--require-structure`** so only structure-resolved rows entered the SMARTS weak-label matrices (~15.7k spectra per family/specific build).

---

## Legacy multi-label SVM (v7 baseline, 303 dimensions)

*Retained for backward compatibility; not the primary v4 production path.*

Each indexed spectrum contributed one training row with **303 features**:

1. **Spectral block (14-D)** — Global mean, standard deviation, max, and min of processed absorbance, plus mean and standard deviation within five fixed wavenumber windows (cm⁻¹): 2500–3700 (X–H), 1650–1820 (carbonyl), 1200–1700, 900–1400, and 650–900 (`featurize`).

2. **RDKit block (32-D)** — Two-dimensional scalar descriptors when a molecule was built from SMILES or InChI.

3. **Mordred block (256-D)** — A fixed subset of **256** two-dimensional Mordred descriptors (`ignore_3D=True`).

4. **Structure flag (1-D)** — Binary `has_structure`; RDKit/Mordred zero-filled when absent.

**Weak labels (v7):** Twelve binary functional groups from **metadata keyword rules** (`FG_RULES` in `ml/ftir_fg_svm.py`): alcohol, amine, carbonyl, carboxylic acid, ester, ether, aromatic, halide, nitrile, nitro, alkene, alkyne.

**Estimator:** z-scored features; **OvR linear SVM** + **Platt sigmoid** calibration (`CalibratedClassifierCV`, internal CV). Artifact: `data/training/bundled/v7_mordred/struct_fg_v7_pubchem_mordred.joblib` (18,157 rows in the historical full-matrix train).

---

## Evidence-first v4 ontology (current methodology)

### Ontology and assignment hierarchy

Functional groups are organized in **`ml/ftir_ontology.py`** into:

| Category | Role in reports | SVM training |
|----------|-----------------|--------------|
| **specific_fg** | Final interpretable assignments (phenol, amide, ether, …) | Specific model heads |
| **family** | Broad chemical families (hydroxy_containing, carbonyl_containing, …) | Family model heads |
| **local_motif** | Spectral windows (e.g. nitrile_alkyne_region) | Evidence only, not SVM *y* |
| **artifact** | Interference flags (moisture, CO₂, baseline drift, …) | Evidence only |
| **fallback** | Ambiguity buckets when evidence is incomplete | Rules only |

**Primary assignments** come from **spectral evidence and rule logic** (`ml/ftir_evidence.py`, `ml/ftir_rules.py`). Optional **machine learning refines advisory scores** but does not replace rules when `--fusion-mode annotate` is used (default for publication-style reports).

### Spectral evidence extraction

For each processed spectrum:

1. **Peaks** are detected (`find_peaks_simple`) and linked to a YAML **band library** (`ml/ftir_band_library.yaml`) with wavenumber windows, importance, and specificity.
2. **Regional statistics** are computed on fixed interpretable windows (`INTERPRETABLE_REGIONS` in `ml/ftir_interpretable_features.py`): OH/NH broad, C–H, carbonyl, C–O/fingerprint, aromatic C=C, nitrile/alkyne, Si–O overlap, etc.
3. **Ratios** (e.g. carbonyl-to-fingerprint, OH-to-fingerprint) summarize relative band strength.
4. **Artifact detectors** flag moisture-like OH, CO₂ spikes, baseline tilt, saturation, and fingerprint crowding.
5. Under **v4**, evidence is partitioned into **local motifs**, **family hints**, and **specific FG evidence** blocks for reporting.

### Rule-based assignment and v3 guardrails

Rules map band support scores to per-label confidences with required/supporting band groups (`ml/ftir_rules.py`). Optional **JSON presets** (`configs/rule_presets/`, e.g. `conservative`) tune thresholds.

**v3 guardrails** (`ml/ftir_guardrails.py`) apply **soft** false-positive control without deleting labels:

- **Paired-band requirements** (e.g. nitro: asymmetric + symmetric NO₂; amide: carbonyl + N–H or amide II; ester: C=O + C–O ester).
- **Single-band caps** and **competitor suppression** when a rival FG explains the same window better (e.g. siloxane vs ether/ester; phenol vs alcohol).
- **Artifact-aware down-weighting** when baseline instability or saturation is flagged.

Guardrails set `confidence_class` (e.g. `supported`, `tentative`, `local_possible`) and `evidence_completeness`; they are applied **before** ML refinement.

### ML advisory layer and soft gates

When enabled (`--ml-mode both`), two **independent OvR SVMs** provide calibrated probabilities:

| Model | Labels (examples) | Min positives at build |
|-------|-------------------|-------------------------|
| **Family** | hydroxy_containing, carbonyl_containing, nitrogen_containing, aromatic_system, C_O_containing, unsaturation_possible, nitro_family, silicon_oxygen_family | 20 |
| **Specific** | alcohol, phenol, amide, ester, ether, nitrile, nitro, siloxane, heteroaromatic, … (26 heads after the v1.0.1 SMARTS cleanup; `carboxylic_acid_OH` removed as a duplicate of `carboxylic_acid`) | 10 |

**Important:** **SMARTS substructure matching** is used only to construct weak binary **training labels** *y* when `--label-source smarts` and a parseable structure are available. **SMARTS are not included in the feature vector *X*** for v4 production models (`n_smarts = 0` in dataset metadata).

**ML soft gates** (`ml/ftir_ml_refinement.py`, `--ml-guardrails strict` default):

- If spectral evidence is absent or partial but ML probability is high → `ml_only_warning` and capped `final_score`.
- High-risk labels (phenol, amide, ester, siloxane, nitrile, nitro, …) require matching evidence tiers before ML can reinforce a supported call.
- Silicon assignments require multiple Si-related regions before promotion above tentative.

Fusion modes: `annotate` (rules primary), `weighted`, `gate`, `ml_only` — production reports use **`annotate`**.

---

## Feature representation for v4 SVM (`spectral+evidence_v2`, 577 dimensions)

Training feature set **`spectral+evidence_v2`** (`evidence_feature_version = evidence_v2`):

| Block | Dimensions | Content |
|-------|------------|---------|
| Spectral | 14 | Same five-window means/stds as legacy `featurize` |
| Evidence v2 | 562 | Band supports; regional means/integrals/std; per-band peak counts and nearest-peak stats; peak width/sharpness/isolation/SNR proxies; broadness; extra ratios; `art_*` artifact flags; local motif supports |
| Structure flag | 1 | `has_structure_flag` (1 if RDKit-parseable SMILES/InChI at build time) |

Legacy **`spectral+evidence`** (~64-D evidence block, `evidence_v1`) remains supported for older joblib bundles.

Features are extracted **per spectrum at dataset build time** from the same preprocessed trace used in reports (evidence recomputed consistently at inference via `build_feature_row_layout`).

---

## Machine learning: dual v4 multi-label SVMs

**Software:** Python 3, NumPy, SciPy, scikit-learn (Pedregosa et al., 2011), joblib, RDKit (Landrum et al., 2024).

**Task.** Multi-label classification with **structure-derived weak labels**; family and specific tasks trained separately.

**Estimator.** `StandardScaler` on *X*; **OvR `LinearSVC`** (`class_weight='balanced'`, `dual=False`, `max_iter` large); each head wrapped in **`CalibratedClassifierCV`** with **sigmoid** calibration. Reported scores use **`ml_score_kind = calibrated_probability`** when calibration succeeds.

**Train/test split.** **`--split molecule`** (structure-level holdout), **20%** test fraction, **`random_state = 13`**.

**Per-label thresholds.** After calibration, thresholds are tuned on a validation split (not fixed at 0.5); the bundled v1.0.1 benchmark tunes them on an internal molecule-grouped split of the training set. **High-risk labels** use a precision-biased objective. Thresholds and precision/recall/F1 are stored in joblib metadata and `*_threshold_summary.csv`.

**Hard-negative diagnostics.** For selected label pairs (e.g. phenol vs alcohol, siloxane vs ether), false-positive rates among hard-negative structures are logged at train time (`*_hard_negative_false_positives.csv`).

**Published artifacts (latest symlinks):**

- `ml/runs/struct_fg_family_v4_ontology_latest.joblib` — 8 heads; held-out test macro-F1 0.7499 (577-D, cleaned-SMARTS v1.0.1 models trained on commit `8449631`)  
- `ml/runs/struct_fg_specific_v4_ontology_latest.joblib` — 26 heads; held-out test macro-F1 0.5971 (577-D, cleaned-SMARTS v1.0.1 retrain on commit `8449631`)

These macro-F1 values are computed from the saved model bundles with the saved `StandardScaler`
(the transform used at inference), with per-label thresholds tuned on an internal molecule-grouped
validation split of the training set (per-label F1 objective); see
`data/training/bundled/v4_production/benchmarks/v4_v101_benchmark_summary.json`. With thresholds tuned
on the held-out test split (the protocol quoted in earlier releases), the same models score 0.7253
(family) and 0.5737 (specific). The previous bundled 577-D models (27 specific heads, commit `2ef15d6`)
were quoted at 0.7253 (family) and 0.5791 (specific) under that test-tuned protocol.

**Feature-dimension ablation (v1.0.1).** Same split and estimator, thresholds tuned on the internal validation split:

| Model | Features | Heads | Macro-F1 (0.5) | Macro-F1 (validation-tuned) | Micro-F1 (validation-tuned) | Macro PR-AUC | Macro ROC-AUC |
|-------|---------:|------:|---------------:|----------------------------:|----------------------------:|-------------:|--------------:|
| Family | 14-D (spectral only) | 8 | 0.4353 | 0.5209 | 0.6827 | 0.5639 | 0.8324 |
| Family | 434-D (v1.0.0 layout) | 8 | 0.6972 | 0.7585 | 0.8372 | 0.8122 | 0.9329 |
| Family | 577-D (bundled) | 8 | 0.7100 | 0.7499 | 0.8455 | 0.8263 | 0.9374 |
| Specific | 14-D (spectral only) | 26 | 0.1571 | 0.2612 | 0.5002 | 0.3092 | 0.8178 |
| Specific | 434-D (v1.0.0 layout) | 26 | 0.5392 | 0.5777 | 0.7018 | 0.5897 | 0.9158 |
| Specific | 577-D (bundled) | 26 | 0.5842 | 0.5971 | 0.7185 | 0.6236 | 0.9233 |

Full results, including the balanced-guarded threshold objective, are in
`data/training/bundled/v4_production/benchmarks/v4_v101_ablation_table.csv`.

### Stage B 4-channel distilled hybrid CNN student (`student_hybrid_cnn_4ch_stageb_clean_43h`, ONNX FP32)

In addition to the 577-D LinearSVC baseline, SpectraReason bundles the Stage B physics-informed 4-channel clean recursive-SMARTS distilled student (`data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h.onnx`, **3.69 MiB** FP32, 960,441 parameters, **zero PyTorch at runtime**, inference via `onnxruntime` in `ml/student_onnx_infer.py`). Training is strictly 100% NIST-only (`N_train = 14,770`, seed-13 molecule-grouped splits) using Fresnel + Kramers–Kronig pseudo-ATR augmentation and 33 ontology DAG consistency edges (dropping `nitro → nitrogen_containing` and `ester → C_O_containing`), with zero tuning on Chemotion ATR.

- **Inputs:**
  - `x_spec_4ch_raw (batch, 4, 901)` on 400–4000 cm⁻¹ (4 cm⁻¹ step):
    - Channel 0: global `[0, 1]`-normalized absorbance (rolling-min 151, SG 11/2).
    - Channel 1: Savitzky–Golay 1st derivative (`w=11, p=3, delta=4.0`, replicate/edge pad).
    - Channel 2: region-normalized absorbance across Fingerprint `[0:276]`, Double/Triple-bond `[276:526]`, and X–H `[526:901]` with denominator floor `0.05`.
    - Channel 3: Savitzky–Golay 2nd derivative (`w=11, p=3, delta=4.0`, replicate/edge pad).
  - `x_ev_raw (batch, 577)`: raw 577-D `spectral+evidence_v2` feature vector (standardized inside the ONNX graph; passing all zeros or `None` activates the baked-in pure-spectral passthrough).
  - `phase_oh (batch, 3)`: one-hot phase encoding `[gas, condensed, unknown]`.
- **Output & calibration:** `probs (batch, 43)` (8 `TRAINABLE_FAMILY_V4` + 26 `TRAINABLE_SPECIFIC_V4` core + 9 `TRAINABLE_SPECIFIC_NEW_V4` heads: `alpha_beta_unsaturated_carbonyl`, `aryl_conjugated_carbonyl`, `conjugated_diene`, `organofluorine`, `organochlorine`, `organobromine`, `organoiodine`, `sulfonyl`, `phosphoryl`), with CoordConv grid, hierarchical 8→35 skip connection, and per-head OOF temperature scaling baked into the ONNX graph.
- **Verification & latency:** ONNX-vs-PyTorch parity `max |p_torch - p_onnx| = 1.49e-6` on NIST test (3,183), `1.73e-6` on Chemotion ATR std (2,085), and `2.15e-6` on Chemotion ATR no-ev (2,085). CPU latency: **1.37 ms/spectrum** (batch 1, 4 threads; **0.77 ms/spec** at batch 64) and **2.81 ms/spectrum** (batch 1, 1 thread; **2.57 ms/spec** at batch 64).
- **Verified benchmark summary** (`data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/benchmarks/stageb_clean_43h_student_comparison.{csv,json}`):
  - **NIST held-out (3,183):** Family (8h) Val-F1 **0.9043** / PR-AUC **0.9535** / ROC-AUC **0.9819** / Micro ECE **0.0087**; Core Specific (26h) Val-F1 **0.7990** / PR-AUC **0.8631** / ROC-AUC **0.9764** / Micro ECE **0.0057**; Full Specific (35h) Val-F1 **0.7553** / PR-AUC **0.8105** / ROC-AUC **0.9690** / Micro ECE **0.0063**; New Specific (9h) Val-F1 **0.6289** / PR-AUC **0.6583** / ROC-AUC **0.9475** / Micro ECE **0.0090**; 33-edge DAG binary spectrum any-violation **1.04%**.
  - **Zero-shot Chemotion ATR (2,085, std):** Family (8h) Val-F1 **0.6168** / PR-AUC **0.7220** / Micro ECE **0.0522**; Core Specific (26h) Val-F1 **0.4431** / PR-AUC **0.5110** / Micro ECE **0.0324**; Full Specific (35h) Val-F1 **0.4121** / PR-AUC **0.4746** / Micro ECE **0.0310**; New Specific (9h) Val-F1 **0.3261** / PR-AUC **0.3733** / Micro ECE **0.0313**; 33-edge DAG binary spectrum any-violation **0.82%**.
  - **Zero-shot Chemotion ATR (2,085, pure-spectral `x_ev = 0`):** Family (8h) Val-F1 **0.6211** / PR-AUC **0.7202** / Micro ECE **0.0547**; Core Specific (26h) Val-F1 **0.4381** / PR-AUC **0.5041** / Micro ECE **0.0338**; Full Specific (35h) Val-F1 **0.4031** / PR-AUC **0.4666** / Micro ECE **0.0328**; 33-edge DAG binary spectrum any-violation **0.96%**.
- **KD confidence gate:** variant B is on by default. A knowledge-distillation probability may promote a rule call that is tentative, overlap-limited, or supported, and only when the key bands are present (`p >= 0.66` tentative, `p >= 0.85` strong, `p >= 0.95` very strong). A supported call becomes strong at `p >= 0.85` and very strong at `p >= 0.95`. Not-supported, local-possible, and band-match-only calls are never promoted. Variant B demotes a rule-only tentative call to band-match-only when `p <= 0.05`. Supported and strong calls are not demoted. `--kd-gate none` or `SPECTRAREASON_KD_GATE=none` disables the gate. If the 66-head ONNX model cannot be loaded, the pipeline keeps the rules-only calls and records a warning.
- **Fallback behavior:** `--ml-backend auto` prefers `student_hybrid_cnn_4ch_stageb_clean_66h_wide` whenever `onnxruntime` is installed and the 66-head Git LFS binary is fetched. If that artifact is missing or still an LFS pointer, `auto` falls back to `student_hybrid_cnn_4ch_stageb_clean_43h`, then to the bundled 26-head 577-D LinearSVC `.joblib` models when `onnxruntime` is absent (or when explicit `.joblib` paths / `--ml-backend svm` are specified). Pass `--student-heads 43` to keep the 43-head student.

---

## Application spectra (non-NIST samples)

Powder and laboratory **CSV/JDX** files use the **same preprocessing** as the indexer (rolling-minimum baseline, Savitzky–Golay smoothing, normalization to [0, 1]). File-derived titles and CAS/formula hints supply metadata for rule masks only. **PubChem is not queried at inference** unless structures are supplied manually. The v4 pipeline runs **evidence → rules (+ guardrails) → optional dual ML → consensus** via `ml/ftir_pipeline.py`.

---

## Visualization and reporting

**Deliverable:** a self-contained **interactive HTML interpretation product** (`reports/structural_fg_svm_kronecker_report.py`). The chemistry engine (evidence → rules → guardrails → optional ML) is identical across modalities; **presentation** is selected by `--report-audience`.

**Philosophy:** one spectrum → one visual story → one concise interpretation → full audit depth on demand. From 2026-05-17, two standard modalities are maintained in parallel:

| Modality | CLI | Default when | Reader |
|----------|-----|--------------|--------|
| **Front-facing** | `--report-audience front` (or `--front-facing`) | `--report-style product_v1` + `balanced` / `summary` | Spectroscopists, publication, lab review |
| **Debug / audit** | `--report-audience debug` | `--report-density audit` | Pipeline development, ontology/rules tuning, ML diagnostics |

Implementation: `reports/front_facing_report.py` (spectroscopist summary, curated key evidence, front summary table); `reports/product_v1_report.py` (interpretation panel, full key evidence, debug Details). Regression: `reports/REPORT_PRODUCT_CONTRACT.md`; tests in `ml/tests/test_front_facing_report.py`, `ml/tests/test_product_v1_report.py`.

### Report styles (layout engine)

| Style | CLI | Notes |
|-------|-----|-------|
| **`product_v1`** (default) | `--report-style product_v1` | Pair with `front` or `debug` audience |
| **`legacy`** | `--report-style legacy` | Table-first layout without product_v1 curation |

### Front-facing layout (`--report-audience front`)

**Per spectrum (main view only):**

1. **Title** — Spectrum name (no status/ML badge clutter in header row).
2. **Spectrum (Plotly, dominant)** — Processed absorbance vs wavenumber (cm⁻¹); ~74% row height when ruler enabled. **Local hover** at each wavenumber (bands, motifs, local assignments) — no global probability dump.
3. **FTIR region ruler** (`--show-region-ruler`, default on) — Stacked horizontal bars for tentative ranges (O–H/N–H, sp² C–H, sp³ C–H, aldehyde C–H, C≡N/C≡C, C=O, C=C / amide II, C–O / fingerprint); activity-tiered fill (`ml/ftir_region_ruler.py`).
4. **Peak labels** — Diamond markers on up to **`--front-max-peak-labels`** (default 10) diagnostic peaks; weak peaks may plot unlabeled. `--label-all-diagnostic-peaks` is ignored in front mode.
5. **Kronecker panel** — Reduced height (~16% row); lighter stems; titled “Picked peaks”.
6. **Spectroscopist summary** — 1–3 sentence prose (`build_spectroscopist_summary`): top supported chemistry and main caveat; no raw scores or ontology jargon.
7. **Key evidence table** — Columns: Assignment | Key spectral evidence | Interpretation | Confidence; ≤6 rows; human-readable band phrases (no malformed tuple dumps).
8. **Cautions** — Short aggregated list (moisture, Si–O overlap, saturation, fingerprint crowding).
9. **ML check line** — Single human-readable status (e.g. “Rules dominant; ML did not change interpretation”) — not “ML Mixed”.
10. **Technical details (collapsible)** — Band map, full assignments, ML probabilities, rule scores, diagnostics; metadata only if `--show-metadata`.

**Batch summary (front):** Spectrum | Main interpretation | Key evidence | Main caution | Confidence | Link. Model paths and long caution paragraphs omitted from header (run settings in collapsed appendix).

**Quality-limited spectra:** when evidence is weak or artifacts dominate, a compact quality card replaces empty tables.

### Debug / audit layout (`--report-audience debug`)

Retains the pre–front-facing **product_v1** development view:

1. Spectrum + ruler (full Kronecker panel).
2. **Interpretation panel** — chips for main chemistry, specific assignments, cautions, confidence.
3. **Peak-picking summary** — detected / plotted / labeled counts.
4. **Key evidence table** — full product_v1 columns (may include more rows).
5. **Details** — band evidence map, justification panels, full assignment table, consensus, diagnostics.
6. **Metadata** — `<details>` block (open when `--report-density audit`).

`--label-all-diagnostic-peaks` and higher `--max-peak-labels` apply in debug mode.

### Shared visual options

| Element | CLI | Notes |
|---------|-----|-------|
| Band shading | `--show-band-shading` | Tiered regions (`ml/ftir_shade_regions.py`); optional `--shade-min-activity`, `--shade-faint-min`, `--shade-sensitive` |
| Shading labels | `--label-band-shading` | Short labels on shaded windows |
| Region ruler | `--show-region-ruler` | Default on for `product_v1` |
| Peak sensitivity | `--peak-sensitivity` | `conservative` → `very_sensitive` |
| Weak peaks | `--show-weak-peaks` | Plot weak peaks (muted); labeling still capped in front |

**Siloxane / Si–O presentation:** without paired silicon-region evidence, reports show **“Si–O overlap”** or **“C–O / Si–O overlap”** rather than promoting siloxane as primary supported chemistry. ATR-aware guardrails when `--mode ATR` or inferred ATR.

Scores in tables are **evidence scores** (capped rule support), not probabilities.

### Report options (production defaults)

| Flag | Purpose |
|------|---------|
| `--report-style product_v1` | Product layout engine (default) |
| `--report-audience front` | Spectroscopist deliverable (default for balanced `product_v1`) |
| `--report-audience debug` | Full metadata/diagnostics |
| `--front-max-peak-labels N` | Cap labeled peaks in front mode (default 10) |
| `--show-metadata` | Expose metadata in front mode |
| `--ontology v4` | v4 ontology buckets |
| `--guardrails v3` | Soft FP guardrails on rules |
| `--ml-mode both` + family/specific models | Dual advisory SVMs |
| `--fusion-mode annotate` | Rules-primary scores |
| `--ml-guardrails strict` | Cap weak-evidence / strong-ML conflicts |
| `--report-density audit` | Implies debug audience default |
| `--anonymize-metadata` | Basenames only in HTML/CSV |
| `--visual-theme matlab` | Publication-style Plotly/HTML (white, MATLAB-blue spectrum); hover preserved |
| `--export-static-figures` | Matplotlib PNGs under `<report-dir>/presentation/figures/` (or `--static-out`) |
| `--static-format` / `--static-dpi` | `png`, `svg`, or `pdf` at print scale |
| `--static-peak-label-policy key\|all` | Cap static PNG labels (`key`, default 12) or match interactive (`all`) |
| `--static-label-layout-mode smart` | Collision-aware peak labels on static PNG (`annotation_layout.py`) |
| `--label-all-above-height` | Label every picked peak with normalized absorbance ≥ threshold (e.g. `0.05`–`0.1`) |
| `--fingerprint-cluster-distance 0` | Show individual fingerprint labels when many peaks are labeled |

**Example (front-facing batch):**

```bash
cd SpectraReason
export PYTHONPATH="$(pwd)"

python reports/structural_fg_svm_kronecker_report.py batch \
  --inputs examples/spectra/Benzotriazole_95-14-7-IR.jdx \
  --ontology v4 --guardrails v3 --ml-mode both \
  --family-model ml/runs/struct_fg_family_v4_ontology_latest.joblib \
  --specific-model ml/runs/struct_fg_specific_v4_ontology_latest.joblib \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --show-region-ruler --peak-sensitivity sensitive --show-weak-peaks \
  --front-max-peak-labels 10 \
  --out reports/demo_front/REPORT.html
```

**Example (debug/audit batch):** add `--report-audience debug --report-density audit --label-all-diagnostic-peaks --max-peak-labels 30 --out reports/product_v1_debug_demo/REPORT.html`.

Optional CSV export (`--export-csv`): consensus, rules long-form, band matches (full scientific record alongside HTML).

**Example (MATLAB-style + static export):** see `docs/COMMANDS.md`. Typical flags: `--visual-theme matlab --export-static-figures --label-all-above-height 0.05 --show-region-ruler`. Static export writes **separate** `{stem}_spectrum_peaks.png` and `{stem}_region_guide.png`. MATLAB: `cd` to `matlab_export` and run `make_figures`.

### Static figures and MATLAB post-processing

Full reference: **`reports/FIGURES_AND_EXPORT.md`**.

1. **Interactive HTML** — Plotly spectrum + ruler + capped or height-filtered labels; local hover only.
2. **Presentation PNGs** — `reports/static_figure_export.py`; smart label layout; optional `presentation/export_layout_audit.md`.
3. **MATLAB** — `matlab_export/make_figures.m` from `reports/matlab_visual_theme.py`; separate `_spectrum_peaks_matlab` / `_region_guide_matlab` panels; user-tuned `fontSpectrumPeakLabel` (default 14) and `fontSpectrumAxis` (default 18).

### Other report modes

1. **Static structural SVM report** (`structural_fg_svm_report.py`) — Matplotlib trace + OvR probability table (v7-oriented).

2. **Kronecker-only report** (`kronecker_spectrum_report.py`) — Spectrum + stems without full v4 pipeline tables.

3. **Robustness batch** (`structural_fg_svm_robustness_report.py`) — Perturbation stability (optional).

Batch outputs are self-contained HTML with sidebar navigation. Design audit: `reports/product_v1_design_audit.md`.

---

## Software availability

The v4 ontology pipeline, training scripts, trained family/specific models, and report generators are maintained in **SpectraReason** (this tree). Legacy v7 artifacts are bundled under `data/training/bundled/v7_mordred/`. See `docs/COMMANDS.md`, `docs/REPRODUCIBILITY.md`, and bundled reference snapshots under `reports/reference_snapshots/`. Lab-only powder spectra belong in `data/experimental/` (gitignored), not in the public repo.

---

## References (APA 7)

Chernyshov, I. (2024). *NistChemData* [Data set]. GitHub. https://github.com/IvanChernyshov/NistChemData

Eilers, P. H. C., & Boelens, H. F. M. (2005). Baseline correction with asymmetric least squares smoothing. *Leiden University Medical Centre Report*, *1*(1), 5.

Kim, S., Chen, J., Cheng, T., Gindulyte, A., He, J., He, S., Li, Q., Shoemaker, B. A., Thiessen, P. A., Yu, B., Zaslavsky, L., Zhang, J., & Bolton, E. E. (2023). PubChem 2023 update. *Nucleic Acids Research*, *51*(D1), D1373–D1380. https://doi.org/10.1093/nar/gkac956

Landrum, G., et al. (2024). *RDKit: Open-source cheminformatics* (Version 2024.03.1) [Computer software]. https://www.rdkit.org

Lamprecht, M.-S., & Lamprecht, T. (2022). *JCAMP-DX*. IUPAC. https://iupac.org/what-we-do/digital-standards/jcamp-dx/

Moriwaki, H., Tian, Y.-S., Kawashita, N., & Takagi, T. (2018). Mordred: A molecular descriptor calculator. *Journal of Cheminformatics*, *10*, 4. https://doi.org/10.1186/s13321-018-0258-y

National Institute of Standards and Technology. (n.d.). *NIST Chemistry WebBook*. NIST Standard Reference Database Number 69. https://doi.org/10.18434/T4D303

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.

Plotly Technologies Inc. (2015). *Collaborative data science* [Computer software]. https://plot.ly

Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, *36*(8), 1627–1639. https://doi.org/10.1021/ac60214a047

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., … SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, *17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2
