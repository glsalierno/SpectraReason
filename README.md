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

- **Preview without installing:** [Open the example report file on GitHub](reports/reference_snapshots/front/REPORT.html), select **Download raw file**, then open the downloaded `REPORT.html` (about 21 MB) in your browser. For a quicker look, [see the screenshot](#screenshot).
- **Run one spectrum:** [Generate a report from the bundled catechol example](#quickstart-with-ml) on Windows, macOS, or Linux.
- **Use a tagged version:** [Browse releases](https://github.com/glsalierno/SpectraReason/releases). When citing a generated report, record the commit in its metadata.

---
## What you get out of the box

This repository includes **ready-to-use ML artifacts**, so inference and
retraining on the bundled data work directly from a fresh clone:
| Bundle | Location | Use |
|--------|----------|-----|
| **Production SVMs** | `data/training/bundled/v4_production/*.joblib` | Front/debug reports with `--ml-mode both` |
| **v4 training matrices** | `data/training/bundled/v4_production/*.npz` | ~15.6k NIST spectra, **577-D** `spectral+evidence_v2` |
| **PubChem cache** | `data/training/bundled/v4_production/pubchem_train_writable.json` | Structures used for SMARTS weak labels at build time |
| **Legacy v7 (Mordred)** | `data/training/bundled/v7_mordred/` | **303-D** spectral+RDKit+Mordred NPZ + v7 joblib |
**Kept outside git:** the NIST SQLite index (~GB), needed only for a full dataset rebuild. Optional local symlink: `data/external/nist_index.sqlite`.

Details: [`data/training/bundled/README.md`](data/training/bundled/README.md) · [`docs/ML_ARTIFACTS.md`](docs/ML_ARTIFACTS.md)

---
## Quickstart (with ML)

**Before cloning:** Install Git, [Git LFS](https://git-lfs.com/), and Python 3.10–3.12 (3.11 recommended; Python 3.13+ is not yet supported due to `mordred` dependency constraints). Use `git lfs pull` after cloning to fetch the actual bundled files, not just their pointers. The example uses the bundled production models, so the NIST index is needed only for a full dataset rebuild.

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
  --family-model ml/runs/struct_fg_family_v4_ontology_latest.joblib `
  --specific-model ml/runs/struct_fg_specific_v4_ontology_latest.joblib `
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
  --family-model ml/runs/struct_fg_family_v4_ontology_latest.joblib \
  --specific-model ml/runs/struct_fg_specific_v4_ontology_latest.joblib \
  --fusion-mode annotate --ml-guardrails strict \
  --report-style product_v1 --report-audience front \
  --visual-theme matlab --show-region-ruler \
  --out reports/demo_front/REPORT.html
```

### Optional: install the `spectrareason` command

```bash
python -m pip install -e .        # Windows: .\.venv\Scripts\python.exe -m pip install -e .
spectrareason --help
spectrareason report batch --help   # same options as reports/structural_fg_svm_kronecker_report.py batch
spectrareason svm --help            # same subcommands as python -m ml.structural_fg_svm
```

The editable install puts the `lib`, `ml`, and `reports` packages on the import path, so `PYTHONPATH` is not needed for `spectrareason` or for `import ml` / `import reports`.

**Expected result:** Open `reports/demo_front/REPORT.html` in your browser. Look for the spectrum, its band evidence, and a consensus table that distinguishes supported from tentative assignments. In this example the SVM scores are advisory.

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
| Family v4 (`struct_fg_family_v4_ontology_latest.joblib`) | 8 | 15,635 | 3,127 | 0.7253 |
| Specific v4 (`struct_fg_specific_v4_ontology_latest.joblib`) | 27 | 15,751 | 3,151 | 0.5791 |

- **Split:** molecule-level (structure) holdout, 20% test, `random_state = 13` (`METHODS.md`; `meta.split` in each bundled joblib).
- **Scope:** these scores measure the ML advisory layer against weak labels on NIST reference spectra. In production reports (`fusion-mode annotate`), rules and band evidence remain the primary basis for assignments, and the SVM scores are shown as advisory.
- **Metrics:** F1 uses per-label thresholds tuned on the held-out split; scores are computed from the saved model bundles with the saved `StandardScaler` (the transform used at inference). For the specific model the training log reports macro-F1 0.5871, because hard-negative row duplication refits the scaler after the test features were scaled; 0.5791 is the inference-consistent value. The previous 434-D models were quoted at ≈ 0.76 (family) and ≈ 0.54 (specific). Per-label metrics are in the `benchmarks/` folder next to the models.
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
| **Git LFS** | Large `.npz` / PubChem JSON use LFS — run `git lfs install` after clone |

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

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Lab-only spectra stay in `data/experimental/` (gitignored).

---

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub shows it under **Cite this repository**. Also record the git commit from report metadata and `docs/PRODUCTION_DEFAULTS.md`. Methods: [`METHODS.md`](METHODS.md).
