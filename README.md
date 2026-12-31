<p align="center"><img src="docs/assets/logo/logo_horizontal.svg" alt="SpectraReason logo" width="420"></p>

# SpectraReason

[![CI](https://github.com/glsalierno/SpectraReason/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/glsalierno/SpectraReason/actions/workflows/ci.yml)
[![path-hygiene](https://github.com/glsalierno/SpectraReason/actions/workflows/path-hygiene.yml/badge.svg?branch=main)](https://github.com/glsalierno/SpectraReason/actions/workflows/path-hygiene.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10–3.12-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21007593.svg)](https://doi.org/10.5281/zenodo.21007593)

**Evidence-first, ambiguity-aware FTIR interpretation** with explainable spectroscopy
reports and optional machine-learning advisory layers.

SpectraReason keeps every assignment traceable to spectral evidence. Rules and band
evidence drive supported vs tentative calls, and calibrated SVMs add **advisory**
scores alongside them (`fusion-mode annotate`).

> **Local motifs ≠ functional groups ≠ consensus interpretation**

---

## Start here

- **Project website:** [SpectraReason website](https://glsalierno.github.io/SpectraReason/), with the [example report](https://glsalierno.github.io/SpectraReason/reports/front/REPORT.html) available online.
- **Preview without installing:** [Open the example report file on GitHub](reports/reference_snapshots/front/REPORT.html), select **Download raw file**, then open the downloaded `REPORT.html` in your browser. The reference `REPORT.html` snapshots are stored in Git LFS; run `git lfs pull` if the checkout only has a pointer. For a quicker look, [see the screenshot](#screenshot).
- **Run one spectrum:** [Generate a report from the bundled catechol example](#quickstart-with-ml) on Windows, macOS, or Linux.
- **Use a tagged version:** [Browse releases](https://github.com/glsalierno/SpectraReason/releases). When citing a generated report, record the commit in its metadata.

---
## What you get out of the box

This repository includes **ready-to-use ML artifacts**, so inference and
retraining on the bundled data work directly from a fresh clone:
| Bundle | Location | Use |
|--------|----------|-----|
| **66-head ONNX student (default)** | `data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_66h_wide/student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx` | 9.25 MiB FP32 ONNX (8 family + 58 specific heads; `--ml-backend auto` / `--student-heads 66`) |
| **43-head ONNX student (fallback)** | `data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h.onnx` | 3.69 MiB FP32 ONNX (Stage B 43-head clean recursive-SMARTS; used when the 66-head LFS binary is unfetched, or with `--student-heads 43`) |
| **Production SVMs (fallback)** | `data/training/bundled/v4_production/*.joblib` | 577-D LinearSVC fallback (`--ml-backend svm` or when `onnxruntime` is absent) |
| **v4 training matrices** | `data/training/bundled/v4_production/*.npz` | ~15.6k NIST spectra, **577-D** `spectral+evidence_v2` |
| **PubChem cache** | `data/training/bundled/v4_production/pubchem_train_writable.json` | Structures used for SMARTS weak labels at build time |
| **Legacy v7 (Mordred)** | `data/training/bundled/v7_mordred/` | **303-D** spectral+RDKit+Mordred NPZ + v7 joblib |
**Kept outside git:** the NIST SQLite index (~GB), needed only for a full dataset rebuild. Optional local symlink: `data/external/nist_index.sqlite`.

Details: [`data/training/bundled/README.md`](data/training/bundled/README.md) · [`docs/ML_ARTIFACTS.md`](docs/ML_ARTIFACTS.md)

---
## Quickstart (with ML)

**Before cloning:** Install Git, [Git LFS](https://git-lfs.com/), and Python 3.10–3.12 (3.11 recommended; Python 3.13+ is not yet supported due to `mordred` dependency constraints). Use `git lfs pull` after cloning to fetch the actual bundled files, not just their pointers. The example uses the bundled 66-head ONNX student by default (`--ml-backend auto`; install it with `pip install -e ".[onnx]"` or `pip install onnxruntime`). If the 66-head Git LFS binary is not fetched, `auto` falls back to the 43-head student, then to the bundled 577-D LinearSVC models when `onnxruntime` is absent. The NIST index is needed only for a full dataset rebuild.

### Windows (PowerShell)

```powershell
git lfs install
git clone https://github.com/glsalierno/SpectraReason.git
cd SpectraReason
git lfs pull
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
.\scripts\setup_bundled_artifacts.ps1

.\.venv\Scripts\python.exe reports/structural_fg_svm_kronecker_report.py batch `
  --inputs examples/spectra/Catechol-120-80-9-IR.jdx `
  --ontology v4 --guardrails v3 --ml-mode both `
  --fusion-mode annotate --ml-guardrails strict `
  --report-style product_v1 --report-audience front `
  --visual-theme matlab --show-region-ruler `
  --out reports/demo_front/REPORT.html
```

### macOS or Linux (Bash)

```bash
git lfs install
git clone https://github.com/glsalierno/SpectraReason.git
cd SpectraReason
git lfs pull
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH="$(pwd)"
bash scripts/setup_bundled_artifacts.sh

.venv/bin/python reports/structural_fg_svm_kronecker_report.py batch \
  --inputs examples/spectra/Catechol-120-80-9-IR.jdx \
  --ontology v4 --guardrails v3 --ml-mode both \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --visual-theme matlab --show-region-ruler \
  --out reports/demo_front/REPORT.html
```

### LinearSVC fallback (explicit 577-D `.joblib` models)

Passing `--family-model` / `--specific-model` selects those explicit `.joblib` models, so `--ml-backend auto` does not use the ONNX student. Use this form (or `--ml-backend svm`) when you want the 577-D LinearSVC advisory models:

```bash
.venv/bin/python reports/structural_fg_svm_kronecker_report.py batch \
  --inputs examples/spectra/Catechol-120-80-9-IR.jdx \
  --ontology v4 --guardrails v3 --ml-mode both --ml-backend svm \
  --family-model ml/runs/struct_fg_family_v4_ontology_latest.joblib \
  --specific-model ml/runs/struct_fg_specific_v4_ontology_latest.joblib \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --visual-theme matlab --show-region-ruler \
  --out reports/demo_front_svm/REPORT.html
```

### Optional: install the `spectrareason` command

```bash
python -m pip install -e .        # Windows: .\.venv\Scripts\python.exe -m pip install -e .
spectrareason --help
spectrareason report batch --help   # same options as reports/structural_fg_svm_kronecker_report.py batch
spectrareason svm --help            # same subcommands as python -m ml.structural_fg_svm
```

The editable install puts the `lib`, `ml`, and `reports` packages on the import path, so `PYTHONPATH` is not needed for `spectrareason` or for `import ml` / `import reports`.

**Expected result:** Open `reports/demo_front/REPORT.html` in your browser. Look for the spectrum, its band evidence, and a consensus table that distinguishes supported from tentative assignments. In this example the ML scores are advisory.

---
## Benchmark results

Held-out performance of the bundled v4 advisory SVMs (structure-derived SMARTS weak
labels; OvR linear SVM with sigmoid calibration). Headline macro-F1 values are quoted
from the held-out benchmark of the bundled 577-D models
([`data/training/bundled/v4_production/benchmarks/`](data/training/bundled/v4_production/benchmarks/));
dataset and split sizes come from the metadata stored in the bundled artifacts under
`data/training/bundled/v4_production/`.

| Model | Label heads | Spectra in dataset | Held-out test spectra | Test macro-F1 |
|-------|------------:|-------------------:|----------------------:|--------------:|
| Family v4 LinearSVC (`struct_fg_family_v4_ontology_latest.joblib`) | 8 | 15,635 | 3,127 | 0.7499 |
| Specific v4 LinearSVC (`struct_fg_specific_v4_ontology_latest.joblib`) | 26 | 15,751 | 3,151 | 0.5971 |
| **Stage B 4-ch Student ONNX — Family** (`student_hybrid_cnn_4ch_stageb_clean_43h.onnx`) | 8 | 14,770 train | 3,183 | **0.9043** |
| **Stage B 4-ch Student ONNX — Specific (Core)** (`student_hybrid_cnn_4ch_stageb_clean_43h.onnx`) | 26 | 14,770 train | 3,183 | **0.7990** |
| **Stage B 4-ch Student ONNX — Specific (Full 35h)** (`student_hybrid_cnn_4ch_stageb_clean_43h.onnx`) | 35 | 14,770 train | 3,183 | **0.7553** |

- **Split:** molecule-level (structure) holdout, 20% test, `random_state = 13` (`METHODS.md`; `meta.split` in each bundled joblib).
- **Scope:** these scores measure the ML advisory layer against weak labels on NIST reference spectra. In production reports (`fusion-mode annotate`), rules and band evidence remain the primary basis for assignments, and the SVM scores are shown as advisory.
- **Metrics:** the headline macro-F1 uses per-label thresholds tuned on an internal molecule-grouped validation split of the training set (per-label F1 objective), so the held-out test set is not used to choose thresholds. Scores are computed from the saved model bundles with the saved `StandardScaler` (the transform used at inference). Earlier releases quoted macro-F1 with thresholds tuned on the held-out test split; under that legacy protocol the same bundled models score 0.7253 (family) and 0.5737 (specific). The previous bundled 577-D models (27 specific heads, before the SMARTS cleanup) were quoted at 0.7253 (family) and 0.5791 (specific) under that legacy protocol. Per-label metrics are in the `benchmarks/` folder next to the models.
- **Cleaned SMARTS labels (v1.0.1):** the specific model has 26 distinct heads. `carboxylic_acid_OH` duplicated `carboxylic_acid` and was dropped, and the `alcohol`, `aniline_like_amine`, `aliphatic_amine` and `tertiary_amine` SMARTS were tightened (see `ml/tests/test_specific_smarts_matrix.py`). Because the specific label definitions changed, specific-model scores are not directly comparable with the earlier 27-head model.

### Feature-dimension ablation (14-D / 434-D / 577-D)

Same molecule-level split and estimator for every row; 434-D is the v1.0.0 layout (14 spectral + 419 evidence-v1 + structure flag), 577-D is the bundled `spectral+evidence_v2` layout. Source: [`v4_v101_ablation_table.csv`](data/training/bundled/v4_production/benchmarks/v4_v101_ablation_table.csv).

| Model | Features | Heads | Macro-F1 (0.5) | Macro-F1 (validation-tuned) | Micro-F1 (validation-tuned) | Macro PR-AUC | Macro ROC-AUC |
|-------|---------:|------:|---------------:|----------------------------:|----------------------------:|-------------:|--------------:|
| Family | 14-D (spectral only) | 8 | 0.4353 | 0.5209 | 0.6827 | 0.5639 | 0.8324 |
| Family | 434-D (v1.0.0 layout) | 8 | 0.6972 | 0.7585 | 0.8372 | 0.8122 | 0.9329 |
| Family | 577-D (bundled) | 8 | 0.7100 | 0.7499 | 0.8455 | 0.8263 | 0.9374 |
| Specific | 14-D (spectral only) | 26 | 0.1571 | 0.2612 | 0.5002 | 0.3092 | 0.8178 |
| Specific | 434-D (v1.0.0 layout) | 26 | 0.5392 | 0.5777 | 0.7018 | 0.5897 | 0.9158 |
| Specific | 577-D (bundled) | 26 | 0.5842 | 0.5971 | 0.7185 | 0.6236 | 0.9233 |

Adding evidence features improves both models strongly over spectral features alone. From 434-D to 577-D, the specific model improves in every regime; the family model improves at the fixed 0.5 threshold and in PR-AUC/ROC-AUC, while its validation-tuned macro-F1 is slightly lower (0.7499 vs 0.7585).

### Stage B 4-channel distilled hybrid CNN student (`student_hybrid_cnn_4ch_stageb_clean_43h`, ONNX FP32)

For higher accuracy, improved calibration, and strong zero-shot ATR generalization without PyTorch at runtime, install the optional ONNX extra (`pip install -e ".[onnx]"` or `pip install onnxruntime`) and use the default `--ml-backend auto` (or `--ml-backend onnx`); when `onnxruntime` is absent, `auto` falls back seamlessly to the bundled 26-head 577-D LinearSVC models.

The self-contained **3.69 MiB** FP32 ONNX graph (960,441 parameters; trained strictly 100% NIST-only on `N_train = 14,770` with clean recursive-SMARTS **43-head** labels — 8 Family + 26 Core Specific + 9 New Specific — Fresnel + Kramers–Kronig physics-informed pseudo-ATR augmentation, and 33 ontology DAG consistency edges) takes 4 spectral channels `[global [0,1] abs, SG 1st deriv, region-norm FP/DT/X-H (floor=0.05), SG 2nd deriv]` plus 577-D evidence features (with automatic pure-spectral passthrough when `x_ev_raw = 0`) and phase one-hot. ONNX-vs-PyTorch parity is `max |p_torch - p_onnx| = 1.49e-6` on NIST test (3,183 spectra); CPU latency is **1.37 ms/spectrum** (batch 1, 4 threads; **0.77 ms/spec** at batch 64; 2.81 ms/spec at batch 1, 1 thread). Source: [`stageb_clean_43h_student_comparison.csv`](data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/benchmarks/stageb_clean_43h_student_comparison.csv) and [`stageb_clean_43h_student_comparison.json`](data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/benchmarks/stageb_clean_43h_student_comparison.json).

### Knowledge-distillation confidence gate

The rule layer runs variant B of the knowledge-distillation (KD) confidence gate by default. The model may promote a call the rules already marked tentative, overlap-limited, or supported, and only when the key bands are present: probability at least 0.66 stays or becomes tentative, at least 0.85 becomes strong, and at least 0.95 becomes very strong. A supported call becomes strong at 0.85 and very strong at 0.95. A not-supported, local-possible, or band-match-only call is never promoted. Variant B also drops a rule-only tentative call to band-match-only when the probability is at or below 0.05. Supported and strong rule calls are not demoted. A rule call that is already strong stays strong unless the probability is at least 0.95.

Pass `--kd-gate A` for promotion without demotion, or `--kd-gate none` to keep rules-only calls. The same choice can be set with `SPECTRAREASON_KD_GATE` (`none` or `off` disables the gate). If the 66-head KD ONNX model cannot be loaded, SpectraReason continues with rules-only calls and warns. `spectrareason kd-gate --spectrum PATH` returns the rule calls before gating, the KD probabilities, and the gated calls.

### Optional 66-head ONNX student, local narrator, and molecule feedback

Default `--ml-backend auto` loads the bundled **9.25 MiB** `student_hybrid_cnn_4ch_stageb_clean_66h_wide` ONNX student (2,417,926 parameters, 8 family + 58 specific heads, SHA-256 `c4e61e8b45934dc4fb6897fb3d4898994d9d966991f79689230dc5a4cf5ab258`). Pass `--student-heads 43` to keep the previous 43-head student. If the 66-head Git LFS binary is not fetched, `auto` falls back cleanly to the 43-head student, then to rules / 577-D LinearSVC if needed.

`--narrate deterministic` writes a verified 66-head leading-call narrative from the evidence bundle. `--narrate local-slm` optionally loads `mistralai/Ministral-3-3B-Instruct-2512` (Apache-2.0) and is **off by default**; core CLI/library use never requires `torch`, `transformers`, or a GPU. Pass a LoRA adapter with `--narrator-lora` or `SPECTRAREASON_NARRATOR_LORA_PATH`. If the local SLM is unavailable or fails verification, SpectraReason falls back to the deterministic narrative.

The HTML report can show an opt-in molecule-feedback button: *Was this right? Tell us what molecule you ran.* Set `SPECTRAREASON_FEEDBACK_FORM_URL` (and optional `SPECTRAREASON_FEEDBACK_ENTRY_*` field ids), or pass `--feedback-config configs/feedback.example.json` after replacing the placeholder URL. When unconfigured, the button is omitted.

| Benchmark | Group | Heads | Fixed-0.5 Macro-F1 | Val-tuned Macro-F1 | Val-tuned Micro-F1 | Macro PR-AUC | Macro ROC-AUC | Macro Brier | Micro ECE (15-bin) |
|-----------|-------|------:|-------------------:|-------------------:|-------------------:|-------------:|--------------:|------------:|-------------------:|
| NIST held-out (3,183) | Family | 8 | 0.9009 | **0.9043** | 0.9335 | 0.9535 | 0.9819 | 0.0286 | **0.0087** |
| NIST held-out (3,183) | Specific (Core) | 26 | 0.7713 | **0.7990** | 0.8572 | 0.8631 | 0.9764 | 0.0191 | **0.0057** |
| NIST held-out (3,183) | Specific (Full) | 35 | 0.7037 | **0.7553** | 0.8282 | 0.8105 | 0.9690 | 0.0204 | **0.0063** |
| NIST held-out (3,183) | Specific (New 9h) | 9 | 0.5084 | **0.6289** | 0.7008 | 0.6583 | 0.9475 | 0.0241 | **0.0090** |
| Zero-shot Chemotion ATR (2,085, std) | Family | 8 | 0.6153 | **0.6168** | 0.8290 | **0.7220** | 0.8986 | 0.0839 | **0.0522** |
| Zero-shot Chemotion ATR (2,085, std) | Specific (Core) | 26 | 0.4069 | **0.4431** | 0.6851 | **0.5110** | 0.8722 | 0.0540 | **0.0324** |
| Zero-shot Chemotion ATR (2,085, std) | Specific (Full) | 35 | 0.3722 | **0.4121** | 0.6395 | **0.4746** | 0.8513 | 0.0542 | **0.0310** |
| Zero-shot Chemotion ATR (2,085, std) | Specific (New 9h) | 9 | 0.2759 | **0.3261** | 0.4372 | **0.3733** | 0.7932 | 0.0546 | **0.0313** |
| Zero-shot Chemotion ATR (2,085, pure-spectral `x_ev=0`) | Family | 8 | 0.6103 | **0.6211** | 0.8280 | **0.7202** | 0.8961 | 0.0846 | **0.0547** |
| Zero-shot Chemotion ATR (2,085, pure-spectral `x_ev=0`) | Specific (Core) | 26 | 0.4103 | **0.4381** | 0.6812 | **0.5041** | 0.8688 | 0.0546 | **0.0338** |
| Zero-shot Chemotion ATR (2,085, pure-spectral `x_ev=0`) | Specific (Full) | 35 | 0.3665 | **0.4031** | 0.6341 | **0.4666** | 0.8489 | 0.0548 | **0.0328** |

Ontology DAG binary violations (33 specific→family edges at threshold 0.5) are **1.04%** of NIST test spectra (0.031% edge rate), **0.82%** on Chemotion ATR std (0.025% edge rate), and **0.96%** on Chemotion ATR pure-spectral (0.029% edge rate).

- **Provenance:** earlier macro-F1 figures and head counts, `METHODS.md` section "Machine learning: dual v4 multi-label SVMs"; dataset sizes, `n_rows` in `ds_v4_family_spectral_evidence_v2_nist.meta.json` and `ds_v4_specific_spectral_evidence_v2_nist.meta.json`; test sizes, `meta.split.n_test` in the bundled joblibs.

---
## Philosophy

| Layer | Role |
|-------|------|
| **Local motifs** | Regional spectral patterns (windows, not final FG calls) |
| **Functional groups** | Rule- and band-supported assignments |
| **Consensus** | Spectroscopist-facing summary with explicit ambiguity |
| **ML advisory** | Optional OvR SVM probabilities; **annotate** does not override rules |

Production defaults: ontology **v4**, guardrails **v3**, fusion **annotate**.  
See [`docs/PRODUCTION_DEFAULTS.md`](docs/PRODUCTION_DEFAULTS.md).

---

## Architecture

```mermaid
graph LR
  subgraph sg_ingest["Ingestion"]
    CSV["JDX/CSV spectrum"]
    PRE["Preprocess + peaks"]
  end
  subgraph sg_evidence["Evidence-first core"]
    BL["Band library YAML"]
    EV["Evidence v2 features"]
    RL["Rules + v3 guardrails"]
  end
  subgraph sg_ml["Bundled ML"]
    FAM["Family SVM joblib"]
    SPE["Specific SVM joblib"]
  end
  subgraph sg_reports["Reports"]
    FRONT["Front-facing HTML"]
  end
  CSV --> PRE --> EV
  BL --> EV --> RL
  EV --> FAM
  EV --> SPE
  RL --> FRONT
  FAM -.->|annotate| FRONT
  SPE -.->|annotate| FRONT
```

**v4 SVM inputs (577-D):** 14 spectral window stats + 562 evidence-v2 columns + structure flag.  
**v7 legacy (303-D):** adds RDKit + Mordred descriptor blocks — see `data/training/bundled/v7_mordred/`.

---

## Screenshot

![SpectraReason front-facing report](docs/assets/screenshots/front_report.png)

For the interactive version, [download the example HTML](#start-here) and open it locally.

---
## Repository layout

```
SpectraReason/
├── data/training/bundled/   # ★ joblibs, NPZ matrices, PubChem cache (in git)
├── ml/                     # ontology, evidence, rules, train/predict code
├── reports/                # HTML generators + reference_snapshots/
├── examples/spectra/       # demo spectra (public/literature)
├── configs/                # rule presets
├── docs/                   # commands, reproducibility, ML_ARTIFACTS
├── scripts/                # setup_bundled_artifacts.* 
└── ml/tests/
```

---

## Retrain on bundled data

```bash
python -m ml.structural_fg_svm train \
  --dataset-prefix data/training/bundled/v4_production/ds_v4_family_spectral_evidence_v2_nist \
  --ontology v4 --model-kind family --out ml/runs
```

Full NIST rebuild: [`docs/COMMANDS.md`](docs/COMMANDS.md) · [`docs/EXTERNAL_DATASETS.md`](docs/EXTERNAL_DATASETS.md)

---

## Documentation map

| Doc | Topic |
|-----|--------|
| [`docs/COLLABORATOR_QUICKSTART.md`](docs/COLLABORATOR_QUICKSTART.md) | Clone, setup, demo |
| [`docs/ML_ARTIFACTS.md`](docs/ML_ARTIFACTS.md) | Models, NPZ layouts, v4 vs v7 |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Hashes, frozen defaults |
| [`METHODS.md`](METHODS.md) | Methods text / feature dimensions |
| [`data/README_DATA.md`](data/README_DATA.md) | Data policy |
| [`docs/API.md`](docs/API.md) | Python API and command-line reference |
| [`docs/MAINTENANCE.md`](docs/MAINTENANCE.md) | Maintenance, support, and versioning |
| [`examples/README.md`](examples/README.md) | Example spectra and their NIST Chemistry WebBook provenance |

---

## Environment

| Item | Notes |
|------|--------|
| **Python** | 3.10–3.12 (3.11 recommended; `mordred` does not yet support 3.13+) |
| **RDKit** | Optional for report-only; required for SMARTS label rebuilds and v7 legacy models |
| **Plotly** | Interactive reports |
| **Git LFS** | Large `.npz` / PubChem JSON and the reference `REPORT.html` snapshots use LFS — run `git lfs install` after clone |

`requirements.txt` · optional `environment.yml`

---

## Maintenance and support

SpectraReason is maintained by Gabriel Salierno (TURI, University of Massachusetts Lowell) on a best-effort academic basis.
Supported: Python 3.10–3.12 on Windows, macOS, and Linux; CI runs tests and linting on Ubuntu with Python 3.11.
Releases follow semantic versioning and are archived on Zenodo (concept DOI [10.5281/zenodo.21007593](https://doi.org/10.5281/zenodo.21007593)).
Report bugs or request features in [GitHub Issues](https://github.com/glsalierno/SpectraReason/issues); see [CONTRIBUTING.md](CONTRIBUTING.md) to contribute and [SECURITY.md](SECURITY.md) for private vulnerability reports.
Results are advisory FTIR interpretations with explicit ambiguity and artifact flags, and do not replace expert spectroscopic confirmation.

Details: [`docs/MAINTENANCE.md`](docs/MAINTENANCE.md) · API reference: [`docs/API.md`](docs/API.md)

---

## Using SpectraReason with AI Agents (Agent Skill)

SpectraReason includes a drop-in **Agent Skill** for AI coding and science agents (Grok Bot, Cursor, Claude Code, etc.) to invoke FTIR interpretation reliably.

**Skill location:** [`skills/spectrareason-ftir/SKILL.md`](skills/spectrareason-ftir/SKILL.md)

**Setup for agents:**
1. Copy the `skills/spectrareason-ftir/` directory into your agent's skills folder
2. Ensure the agent can run `spectrareason report batch` from an installed clone
3. The skill covers CLI usage, JSON/CSV output parsing, confidence interpretation, and scientific guardrails

**What the skill provides:**
- Verified CLI flags and production command templates
- JSON/CSV output schema for machine parsing
- Confidence class interpretation (supported, tentative, overlap-limited, insufficient)
- Negative-evidence tie-breaking guidance (checking absent diagnostic bands)
- Scientific guardrails (FTIR detects functional groups, not full molecular structure)

See the full skill file for detailed usage instructions.

---

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Lab-only spectra stay in `data/experimental/` (gitignored).

---

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub shows it under **Cite this repository**. Also record the git commit from report metadata and `docs/PRODUCTION_DEFAULTS.md`. Methods: [`METHODS.md`](METHODS.md).
