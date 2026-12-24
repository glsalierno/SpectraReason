# Maintenance and support

This statement describes how SpectraReason is maintained, how users can get help or
contribute, and what users can expect from the project over time. It is written for users,
contributors, and reviewers (for example JOSS and ACS JCIM Application Note reviewers).

## Maintainer and institutional context

SpectraReason is developed and maintained by **Gabriel Salierno** (ORCID
[0000-0002-2903-0575](https://orcid.org/0000-0002-2903-0575)), Toxics Use Reduction
Institute (TURI), University of Massachusetts Lowell. The maintainer is currently the sole
author and decides on releases, fixes, and changes to production defaults.

- Source code: <https://github.com/glsalierno/SpectraReason>
- Issue tracker: <https://github.com/glsalierno/SpectraReason/issues>
- License: MIT (see [`LICENSE`](../LICENSE))

## Supported environments

| Item | Support |
|------|---------|
| Python | 3.10–3.12 (3.11 recommended). Python 3.13+ is not supported because the `mordred` dependency does not yet support it. |
| Operating systems | Windows, macOS, and Linux. The README gives setup commands for PowerShell and Bash. |
| Continuous integration | GitHub Actions runs the test suite (`python -m pytest -ra ml/tests`) and `ruff check` on `ubuntu-latest` with Python 3.11, plus a `path-hygiene` check. Windows and macOS are not currently exercised in CI. |
| Dependencies | Pinned in [`requirements.txt`](../requirements.txt) (for example `numpy<2`, `scikit-learn>=1.6.0,<1.7`); an optional Conda environment is in [`environment.yml`](../environment.yml). |
| Large files | Bundled models and training matrices are stored with Git LFS; run `git lfs pull` after cloning. The `v1.0.0` GitHub release also attaches these files as release assets. |
| Optional | RDKit (SMARTS label rebuilds and legacy v7 models), `kaleido` (static Plotly image export). |

## Versioning and archiving

- **Versioning.** Releases use semantic versioning (`MAJOR.MINOR.PATCH`). The current
  release is `v1.0.0` (December 23, 2026). An earlier pre-release tag, `vibe5`, predates
  this scheme.
- **Releases.** Each release is published as a GitHub Release with a tag, release notes,
  and the bundled model and data files attached as release assets.
- **Archiving.** Releases are archived on Zenodo. The concept DOI
  [10.5281/zenodo.21007593](https://doi.org/10.5281/zenodo.21007593) always resolves to the
  latest archived version; cite it for the software in general. For a specific version,
  cite its version DOI, for example
  [10.5281/zenodo.25577412](https://doi.org/10.5281/zenodo.25577412) for `v1.0.0`.
  Citation metadata is in [`CITATION.cff`](../CITATION.cff).
- **Reproducibility.** Reports embed reproducibility metadata (commit, model files, package
  versions, and settings). When reporting results, record the release or commit used.

## Support channels

- **Bugs and feature requests:** open a [GitHub issue](https://github.com/glsalierno/SpectraReason/issues).
  The bug report template asks for the release or commit, operating system, Python version,
  exact command, and reproducibility metadata. Do not attach licensed data, unpublished
  spectra, credentials, or private paths.
- **Questions about usage:** GitHub issues are the preferred channel so answers stay public
  and searchable.
- **Security issues:** do not open a public issue. Follow [`SECURITY.md`](../SECURITY.md),
  which points to GitHub private vulnerability reporting.
- **Contributions:** see [`CONTRIBUTING.md`](../CONTRIBUTING.md) for setup, the pull request
  checklist (tests, `ruff`, path hygiene), and code-style expectations. Contributions are
  reviewed by the maintainer before merging.

## Maintenance commitment

SpectraReason is maintained as an academic research project on a best-effort basis. The
maintainer aims to:

- review bug reports and pull requests and respond within a reasonable time, allowing for
  academic schedules;
- fix defects that affect correctness, reproducibility, installation, or security in the
  current release line;
- keep the supported Python versions and pinned dependencies working, and publish fixes as
  new tagged releases archived on Zenodo;
- keep production defaults, documentation, and the changelog consistent with each release.

There is no guaranteed response time or service-level agreement. If maintenance can no
longer be continued, the maintainer will note this in the README and, where possible, name
a successor maintainer. Because every release is archived on Zenodo and the code is MIT
licensed, existing versions remain available and can be forked.

## Scope and limitations

- SpectraReason provides **advisory** FTIR interpretation. Assignments are tied to spectral
  evidence and are labeled as supported, tentative, overlap-limited, or ambiguous, with
  explicit ambiguity/fallback labels and artifact flags (for example moisture-like broad
  O–H, fingerprint crowding, or baseline artifacts).
- Band overlaps are common in FTIR. Where the evidence cannot distinguish alternatives
  (for example alcohol vs phenol, or C–O vs Si–O in the fingerprint region), the software
  reports the ambiguity rather than forcing a single assignment.
- Machine-learning scores are advisory and, in the production `annotate` fusion mode, do
  not override rule- and evidence-based assignments. Trained models reflect their training
  data (NIST reference spectra with structure-derived weak labels) and may not generalize
  to other instruments, sampling modes, or sample types.
- **Resolved issue from `v1.0.0` (`edf8990`):** the bundled v4 advisory models do not return
  scores because the current evidence-v2 feature layout (577 features) does not match the
  layout the models were trained on (434 features). Reports still generate, but the
  calibrated ML probability column is empty. The bundled v4 models have since been
  retrained on the 577-feature layout, which resolves this. See [`API.md`](API.md#resolved-issue-ml-advisory-inference-at-edf8990).
- SpectraReason does **not** replace expert spectroscopic confirmation or complementary
  analytical evidence (for example NMR, mass spectrometry, or reference-standard
  comparison).
