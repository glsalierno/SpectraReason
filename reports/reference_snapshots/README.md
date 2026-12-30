# Reference snapshots (production defaults)

Bundled HTML examples for **SpectraReason** production settings. Open in a
browser without a server.

## Spectra

| ID | Relative path | Role |
|----|---------------|------|
| catechol | `examples/spectra/Catechol-120-80-9-IR.jdx` | canonical |
| benzoic_acid | `examples/spectra/Benzoic acid - 65-85-0-IR.jdx` | canonical |
| aminobenzoic_acid | `examples/spectra/2-Aminobenzoic acid-118-92-3-IR.jdx` | canonical |
| indol_5_ol | `examples/spectra/1H-Indol-5-ol-1953-54-4-IR.jdx` | canonical |
| benzimidazole | `examples/spectra/Benzimidazole_51-17-2-IR.jdx` | canonical |
| benzotriazole | `examples/spectra/Benzotriazole_95-14-7-IR.jdx` | canonical |

## Regenerate

```bash
export PYTHONPATH="$(pwd)"
python scripts/release_stabilize.py --snapshots-only
```

## Outputs

- Front: `reports/reference_snapshots/front/REPORT.html`
- Debug: `reports/reference_snapshots/debug/REPORT.html`
- Static figures: `reports/reference_snapshots/static_figures/`

The three `REPORT.html` snapshots are stored in Git LFS. Run `git lfs pull`
before opening them if a checkout only contains the pointer files.

## Expected qualitative behavior

- **Catechol / indol-5-ol:** aromatic + O–H/N–H; heteroaromatic cautions; no supported nitro from mid-region alone
- **Benzimidazole / benzotriazole / 2-aminobenzoic acid:** N–H and fingerprint overlap cards in front mode
- **Benzoic acid:** carboxylic C=O/O–H; not confused with nitro

## Known ambiguities

- 1450–1650 cm⁻¹: C=C vs amide II vs heterocyclic N–O (ruler + guardrails)
- ATR fingerprint: C–O vs Si–O overlap without siloxane call
- 2-Aminobenzoic acid: carboxylic acid with aromatic amine N–H overlap cards in front mode
