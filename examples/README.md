# Example spectra (collaborator-safe)

Files in `examples/spectra/` are **literature / reference** spectra (JCAMP-DX and similar)
for demos, tests, and reference snapshots. **No lab powder libraries** are committed.

## Included chemistries

| File | Teaching point |
|------|----------------|
| `Catechol-120-80-9-IR.jdx` | Aromatic + phenolic O–H |
| `Benzoic acid - 65-85-0-IR.jdx` | Carboxylic acid (not nitro) |
| `1H-Indol-5-ol-1953-54-4-IR.jdx` | Heteroaromatic + O–H ambiguity |
| `Indole_120-72-9-IR.jdx` | Aromatic N–H region |
| `1H-Pyrrole-2-carboxylic acid-634-97-9-IR.jdx` | Amide / pyrrole overlap |
| `Pyrrole_109-97-7-IR.jdx` | Heteroaromatic baseline |
| `Nylon_T.CSV` | Amide I/II (generic nylon reference) |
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
| `Indole_120-72-9-IR.jdx` | `##ORIGIN=Sadtler Research Labs Under US-EPA Contract`; `##OWNER=NIST Standard Reference Data Program`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |
| `Pyrrole_109-97-7-IR.jdx` | `##ORIGIN=Sadtler Research Labs Under US-EPA Contract`; `##OWNER=NIST Standard Reference Data Program`; `##$NIST SOURCE=MSDC-IR`; `##STATE=gas` |
| `Benzoic acid - 65-85-0-IR.jdx` | `##CLASS=COBLENTZ III`; `##ORIGIN=DOW CHEMICAL COMPANY`; `##OWNER=COPYRIGHT (C) 1988 by COBLENTZ SOCIETY INC.`; `##SOURCE REFERENCE=COBLENTZ NO. 06267`; `##$NIST SOURCE=COBLENTZ` |
| `DopamineHCl_B6008951-IR.jdx` | `##TITLE=4-(2-Aminoethyl)catechol, hydrochloride`; `##CLASS=COBLENTZ II`; `##ORIGIN=DOW CHEMICAL COMPANY`; `##OWNER=COPYRIGHT (C) 1988 by COBLENTZ SOCIETY INC.`; `##SOURCE REFERENCE=COBLENTZ NO. 08951`; `##$NIST ID=B6008951`; `##$NIST SOURCE=COBLENTZ` |

- **Indole and Pyrrole** come from the Sadtler gas-phase collection measured under US-EPA
  contract and are owned, per the header, by the NIST Standard Reference Data Program.
- **Benzoic acid and dopamine hydrochloride** are Coblentz Society spectra (Dow Chemical
  Company measurements, digitized by the Coblentz Society) whose headers carry the
  1988 Coblentz Society copyright statement.

The other `.jdx` examples also carry NIST Chemistry WebBook collection headers from the
Coblentz Society, NIST Mass Spectrometry Data Center, or EPA vapor-phase collections.
`Nylon_T.CSV` is a generic two-column nylon reference with no embedded header.

These files are included for demonstration, tests, and reference snapshots. Their original
headers are preserved, and the rights stated in those headers remain with the named
owners; the repository's MIT license covers the SpectraReason software, not these
third-party spectra. Please cite the NIST Chemistry WebBook when reusing them:

> National Institute of Standards and Technology. *NIST Chemistry WebBook*, NIST Standard
> Reference Database Number 69. https://doi.org/10.18434/T4D303

## Lab / proprietary data (not in git)

Place local FTIR powder measurements under `data/experimental/` (gitignored), e.g.:

- PDA, polydopamine, or custom polymer ATR/CSV exports
- Never commit `FTIR_POWDER/` paths or vendor `.SPA` archives

## Screenshots

Pre-rendered report previews: `docs/assets/screenshots/`.
