# Changelog

## [1.4.1] — 2026-12-30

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
- Evaluation of the default variant B gate on the NIST corpus of 17,953 spectra,
  using a seed-13 molecule-grouped split. The held-out test split has 3,183
  spectra. The KD model was trained on the training split, so the test-split
  numbers are the out-of-sample ones. With the gate off, calls are identical to
  v1.4.0. Supported/strong recall on the test split, v1.4.0 to v1.4.1: gas nitro
  0.532 to 0.924, condensed aromatic 0.751 to 0.933, gas phenol 0.290 to 0.630,
  gas ester 0.358 to 0.840. Macro supported/strong recall over 23 specific labels:
  gas 0.219 to 0.364, condensed 0.207 to 0.402, with the macro false-call rate
  unchanged (gas 0.040, condensed about 0.067). With tentative calls included, the
  macro false-call rate falls from 0.168 to 0.046 (gas) and from 0.294 to 0.092
  (condensed). No label regresses with non-overlapping 95% Wilson intervals
  against v1.4.0. Rules-model agreement precision is unchanged (family 0.9445,
  specific 0.9092).

### Changed

- Example spectra with Sadtler/EPA vapor-phase origin were replaced by NIST Mass
  Spectrometry Data Center records (benzimidazole, benzotriazole, 2-aminobenzoic
  acid; test fixture ethyl formate). The large REPORT.html snapshots are in Git
  LFS, and path-hygiene checks were extended.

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
