# Changelog

## [Unreleased] — v1.3.1

### Added

- Opt-in `disabled_labels` and `suppress_nitro_reporting` rule options. Both are
  off by default and do not change assignments unless requested.

### Added

- `scripts/eval_full_nist_split.py` scores an external NIST spectrum list and
  reports per-group rule metrics with Wilson 95% intervals, gas and condensed
  separately, plus per-spectrum rows.

### Fixed

- Ketone calls are no longer withdrawn when an ester, amide, aldehyde, or acid
  call is also present. That withdrawal had dropped gas and condensed ketone
  recall below v1.3.0. A tentative gas amide now needs an N–H stretch; carbonyl
  alone stays overlap-limited.
- Condensed phenol supported calls now need O–H, phenolic C–O, and ring
  evidence. Condensed ketone calls were no longer withdrawn only because an acid
  or aldehyde call was also supported. Weak amide and urethane matches moved to
  overlap-limited rather than tentative. The free phenolic O–H promotion path
  was removed.
- Nitro, amide, aldehyde, and urethane supported calls were tightened after the
  broader NIST check. A supported nitro call now needs a strong
  asymmetric/symmetric pair. Supported amide and aldehyde calls need stronger
  phase-appropriate evidence, and weaker matches stay tentative. Supported
  urethane needs a phase-appropriate carbonyl plus N–H. Ketone demotion no
  longer treats a weak N–H band as an amide pair.

### Fixed

- Phenol, aromatic, and imide rule calls were retuned on the calibration split.
  Gas phenols can use the free O–H near 3650 cm⁻¹ with phenolic C–O and ring
  context. Aromatic calls need ring modes away from the nitro and CH₂ edges.
  Gas cyclic imides with a high carbonyl and little amide II are not called amide.

### Fixed

- Amide and nitro rule calls were systematically overlap-limited. Gas-phase amide I
  (about 1690–1775 cm⁻¹) now counts when an N–H stretch is also present, and the
  amide overlap cap is lifted only for that phase-correct carbonyl plus N–H pair.
  Aniline NH₂ bends, amino acids, esters, and phenolic O–H mimics stay capped.
- Nitro assignments with a diagnostic NO₂ pair are no longer capped by local motifs
  built from the same NO₂ bands. N-oxide and catechol ring-mode suppression is
  unchanged when that diagnostic pair is absent. Anilides are not called nitro.

### Notes

- Tertiary amides use a separate resonance path: phase-calibrated C=O, a C–N
  stretch near 1390–1432 cm⁻¹, and no N–H. The rule call stays tentative unless
  the calibrated amide head is above its threshold.
- Knowledge distillation (KD) model heads are unchanged; this release only adjusts
  rule and guardrail interpretation.
- Carboxylic acid calls are phase-aware: gas monomers need C=O near 1760–1805 cm⁻¹
  plus free O–H near 3580 cm⁻¹; condensed dimers need C=O near 1680–1725 cm⁻¹ plus
  broad O–H or O–H out-of-plane pairing. Ester, ketone, aldehyde, and anhydride
  patterns are rejected.
- Aldehyde calls require the aldehydic C–H Fermi doublet with the carbonyl, and
  nitrile calls accept a sharp C≡N band near 2210–2260 cm⁻¹ while rejecting
  alkyne C–H, CO₂, and higher-frequency isocyanate bands.
- Condensed carboxylic acid calls require the O–H out-of-plane band near
  900–960 cm⁻¹. Broad O–H support alone is not enough, because ketone and amide
  envelopes overlap that region.
- Ketone calls are demoted when aldehyde, amide, ester, or acid pairing explains
  the carbonyl. Condensed aldehyde calls can use a weak Fermi doublet below the
  peak-picking floor. Condensed acid carbonyls start at 1690 cm⁻¹ so
  alpha-diketones are not called acids.
