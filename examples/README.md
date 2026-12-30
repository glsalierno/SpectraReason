# Example spectra (collaborator-safe)

Files in `examples/spectra/` are **literature / reference** spectra (JCAMP-DX)
for demos, tests, and reference snapshots. **No lab powder libraries** are committed.

## Included chemistries

| File | Teaching point |
|------|----------------|
| `Catechol-120-80-9-IR.jdx` | Aromatic + phenolic O–H |
| `Benzoic acid - 65-85-0-IR.jdx` | Carboxylic acid (not nitro) |
| `1H-Indol-5-ol-1953-54-4-IR.jdx` | Heteroaromatic + O–H ambiguity |
| `Benzimidazole_51-17-2-IR.jdx` | Aromatic N–H region |
| `2-Aminobenzoic acid-118-92-3-IR.jdx` | Aromatic carboxylic acid with amine N–H |
| `Benzotriazole_95-14-7-IR.jdx` | Heteroaromatic baseline |
| `DopamineHCl_B6008951-IR.jdx` | Public-style reference JDX (not lab powder CSV) |

## Provenance of the example spectra

The JCAMP-DX files in `examples/spectra/` are reference infrared spectra distributed by the
**NIST Chemistry WebBook** (NIST Standard Reference Data Program). Every `.jdx` file keeps
its original header, including the line

    Collection (C) 2018 copyright by the U.S. Secretary of Commerce
    on behalf of the United States of America. All rights reserved.

Four files were specifically reviewed before publication and are kept with their
source and copyright headers unchanged:

| File | Header fields (verbatim) |
|------|--------------------------|
| `Benzimidazole_51-17-2-IR.jdx` | CAS 51-17-2; WebBook IR index 0; `##ORIGIN=NIST Mass Spectrometry Data Center`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |
| `Benzotriazole_95-14-7-IR.jdx` | CAS 95-14-7; WebBook IR index 0; `##ORIGIN=NIST Mass Spectrometry Data Center`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |
| `Benzoic acid - 65-85-0-IR.jdx` | `##CLASS=COBLENTZ III`; `##ORIGIN=DOW CHEMICAL COMPANY`; `##OWNER=COPYRIGHT (C) 1988 by COBLENTZ SOCIETY INC.`; `##SOURCE REFERENCE=COBLENTZ NO. 06267`; `##$NIST SOURCE=COBLENTZ` |
| `DopamineHCl_B6008951-IR.jdx` | `##TITLE=4-(2-Aminoethyl)catechol, hydrochloride`; `##CLASS=COBLENTZ II`; `##ORIGIN=DOW CHEMICAL COMPANY`; `##OWNER=COPYRIGHT (C) 1988 by COBLENTZ SOCIETY INC.`; `##SOURCE REFERENCE=COBLENTZ NO. 08951`; `##$NIST ID=B6008951`; `##$NIST SOURCE=COBLENTZ` |
| `ml/tests/fixtures/ethyl_formate_109_94_4_gas.jdx` | CAS 109-94-4; WebBook IR index 0; `##ORIGIN=NIST Mass Spectrometry Data Center`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |
| `2-Aminobenzoic acid-118-92-3-IR.jdx` | CAS 118-92-3; WebBook IR index 0; `##ORIGIN=NIST Mass Spectrometry Data Center`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |

- **Benzimidazole and benzotriazole** are NIST Mass Spectrometry Data Center gas-phase
  spectra. They replace the previous indole and pyrrole examples, whose only usable
  WebBook JCAMP records had a different origin. Both keep the aromatic N–H and
  heteroaromatic coverage.
- **Ethyl formate** is a NIST Mass Spectrometry Data Center gas-phase ester. It replaces the
  previous n-heptyl acetate fixture, whose only WebBook JCAMP record had a different origin.
- **2-Aminobenzoic acid** is a NIST Mass Spectrometry Data Center gas-phase spectrum. It
  replaces the previous pyrrole-2-carboxylic acid example, whose only WebBook JCAMP record
  had a different origin. It keeps an aromatic carboxylic acid with amine N–H coverage.
- **Benzoic acid and dopamine hydrochloride** are Coblentz Society spectra (Dow Chemical
  Company measurements, digitized by the Coblentz Society) whose headers carry the
  1988 Coblentz Society copyright statement.

The other `.jdx` examples also carry NIST Chemistry WebBook collection headers from the
Coblentz Society or the NIST Mass Spectrometry Data Center.

These files are included for demonstration, tests, and reference snapshots. Their original
headers are preserved, and the rights stated in those headers remain with the named
owners; the repository's MIT license covers the SpectraReason software, not these
third-party spectra. Please cite the NIST Chemistry WebBook when reusing them:

> National Institute of Standards and Technology. *NIST Chemistry WebBook*, NIST Standard
> Reference Database Number 69. https://doi.org/10.18434/T4D303

## Lab / proprietary data (not in git)

Place local FTIR powder measurements under `data/experimental/` (gitignored), e.g.:

- Custom polymer ATR or CSV exports
- Never commit local powder folders or vendor `.SPA` archives

## Screenshots

Pre-rendered report previews: `docs/assets/screenshots/`.
