# Changelog

## [1.4.1] — draft

### Added

- Knowledge-distillation confidence gate for band-evidence rule calls. Variant B
  is the default. The model may promote a rule call that is tentative,
  overlap-limited, or supported, and only when the key bands are present:
  probability at least 0.66 is at least tentative, at least 0.85 is strong, and
  at least 0.95 is very strong. A supported call becomes strong at 0.85 and very
  strong at 0.95. Calls marked not supported, local possible, or band-match-only
  are never promoted. Variant B also drops a rule-only tentative call to
  band-match-only when the probability is at or below 0.05. Supported and strong
  rule calls are not demoted. A rule call that is already strong stays strong
  unless the probability is at least 0.95. Pass `--kd-gate none` or set
  `SPECTRAREASON_KD_GATE=none` to keep rules-only calls. If the KD ONNX model
  cannot be loaded, the pipeline continues with rules-only calls and a warning.
- `spectrareason kd-gate` returns rule calls before gating, KD probabilities, and
  gated calls. The variant is selected with `--variant` or `--kd-gate`, or with
  `SPECTRAREASON_KD_GATE`.
- Result numbers for the default variant B gate: TBD.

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
