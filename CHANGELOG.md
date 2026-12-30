# Changelog

## [1.4.0] — 2026-12-30

### Changed

- Carboxylic acid, aldehyde, and nitrile rule bands are phase-aware.
- Supported amide and nitro calls require paired diagnostic bands. Imides are
  flagged overlap-limited.
- Phenol and aromatic rule evidence is improved.
- A tentative gas amide requires an N–H stretch.
- Ketone behavior is unchanged from v1.3.0.

### Added

- `scripts/eval_full_nist_split.py` scores an external NIST spectrum list and
  reports per-group rule metrics, gas and condensed separately.
- Public confounder manifests and fetch/evaluate scripts are included. Spectra
  are not committed.
- `benchmarks/nist_rule_tuning_spectra.csv` lists the spectra used for rule
  tuning, so later evaluation can exclude them.
- Opt-in `disabled_labels` and `suppress_nitro_reporting` rule options. Both are
  off by default and do not change assignments unless requested.

### Notes

- Knowledge distillation (KD) model heads are unchanged. This release adjusts
  rule and guardrail interpretation only.
