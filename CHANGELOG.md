# Changelog

## [Unreleased] — v1.3.1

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
