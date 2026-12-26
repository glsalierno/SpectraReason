# Bundled ML artifacts (ready to use)

Pre-built **NIST-homogenized** training matrices and **production SVM** models ship in this
folder so collaborators can run reports and retrain without rebuilding from SQLite.

**Total download (approx.):** ~95 MB (v4) + ~65 MB (v7 legacy) + ~44 MB (shared PubChem cache).

## v4 production (evidence-first reports)

Path: `data/training/bundled/v4_production/`

| File | Role |
|------|------|
| `struct_fg_family_v4_ontology_latest.joblib` | Family OvR SVM (8 heads), calibrated |
| `struct_fg_specific_v4_ontology_latest.joblib` | Specific OvR SVM (26 heads, cleaned SMARTS), calibrated |
| `ds_v4_family_spectral_evidence_v2_nist.npz` | Training matrix **X**, **Y** (family) |
| `ds_v4_specific_spectral_evidence_v2_nist.npz` | Training matrix **X**, **Y** (specific) |
| `*.meta.json` | Build provenance (15.6k rows, 577-D `spectral+evidence_v2`) |
| `pubchem_train_writable.json` | PubChem SMILES/InChI cache used at build time |
| `benchmarks/` | Held-out benchmark summary (`v4_v101_benchmark_summary.json`), 14-D / 434-D / 577-D ablation table (`v4_v101_ablation_table.csv`) and per-label metrics (CSV) for the bundled cleaned-SMARTS 577-D models |

**Feature vector (577-D):** 14 spectral window stats + 562 evidence-v2 columns + `has_structure` flag.  
**Not in X:** Mordred/RDKit descriptors (SMARTS weak labels only, via PubChem structures).

**Rows:** ~15,635 structure-resolved NIST spectra (see `n_rows` in meta).

## Stage B 4-channel distilled ONNX student (`student_hybrid_cnn_4ch_stageb_clean_43h`)

Path: `data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_43h/`

| File | Role |
|------|------|
| `student_hybrid_cnn_4ch_stageb_clean_43h.onnx` | Self-contained 3.69 MiB FP32 ONNX model (4-channel Fresnel+KK pseudo-ATR student, 43 calibrated heads: 8 family + 26 core specific + 9 new specific, automatic `x_ev=0` pure-spectral passthrough, zero PyTorch at runtime; Git LFS) |
| `student_hybrid_cnn_4ch_stageb_clean_43h_meta.json` | Label names, 4-channel spec, per-head OOF temperatures, validation-tuned thresholds, 33 ontology DAG edges |
| `benchmarks/stageb_clean_43h_student_comparison.csv` | Held-out NIST (3,183) + zero-shot Chemotion ATR (2,085, std & pure-spectral) summary table |
| `benchmarks/stageb_clean_43h_student_comparison.json` | Full metrics, ONNX parity (`max_diff = 1.49e-6`), CPU latency (1.37 ms/spec b1 4T, 0.77 ms/spec b64 4T), and DAG violation stats |

Requires `onnxruntime` (`pip install -e ".[onnx]"`). When `onnxruntime` is not installed, `--ml-backend auto` falls back seamlessly to the bundled 577-D LinearSVC models above.

## Stage B 4-channel distilled ONNX student (`student_hybrid_cnn_4ch_stageb_clean_66h_wide`)

Path: `data/training/bundled/student_hybrid_cnn_4ch_stageb_clean_66h_wide/`

| File | Role |
|------|------|
| `student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx` | Self-contained 9.25 MiB FP32 ONNX model (66 calibrated heads: 8 family + 58 specific, same 4-channel preprocessing as the 43-head student, zero PyTorch at runtime; Git LFS) |
| `student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json` | 66 head names, per-head calibration temperatures, Val-F1 thresholds, and model metadata |
| `dag_edges_clean_66h.json` | 60 verified parent-child functional-group DAG edges |

Select it with `--student-heads 66` (or `--student-model` pointing at the 66-head `.onnx`). The default `--ml-backend auto` path remains the 43-head student so existing report commands stay unchanged. Core SpectraReason stays CPU-instant and does not import PyTorch; the 66-head ONNX is an optional model bundle like the 43-head student.

## v7 legacy (spectral + RDKit + Mordred)

Path: `data/training/bundled/v7_mordred/`

| File | Role |
|------|------|
| `struct_fg_v7_pubchem_mordred.npz` | **303-D** matrix (14 + 32 RDKit + 256 Mordred + flag) |
| `struct_fg_v7_pubchem_mordred.meta.json` | Label names, column layout |
| `struct_fg_v7_pubchem_mordred.joblib` | Legacy 12-label OvR SVM |

Use for backward-compatible v7 reports (`--ml-mode legacy`).

## Shared PubChem cache

`data/training/bundled/pubchem_structure_cache_v7.json` — duplicate of the v4 build cache for convenience.

## Install paths expected by the code

After clone, run once:

```powershell
# Windows
.\scripts\setup_bundled_artifacts.ps1
```

```bash
# Linux/macOS
./scripts/setup_bundled_artifacts.sh
```

This copies/symlinks into `ml/runs/` where `docs/COMMANDS.md` and reports expect models.

## Rebuild from NIST (optional)

You still need a local NIST SQLite index (not in git). See `data/README_DATA.md` and
`docs/EXTERNAL_DATASETS.md`.
