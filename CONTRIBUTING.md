# Contributing to SpectraReason

Thank you for your interest in improving evidence-first FTIR interpretation. This project
prioritizes **explainability**, **reproducibility**, and **safe collaboration**.

## Before you start

1. Read `README.md` and `docs/COLLABORATOR_QUICKSTART.md`.
2. Keep proprietary spectra, licensed libraries, and absolute local paths out of
   commits.
3. Keep production defaults in `docs/PRODUCTION_DEFAULTS.md` unless you are
   running an explicit experiment under `ml/runs/experiments/` (local only).

## Development setup

```bash
git clone https://github.com/glsalierno/SpectraReason.git
cd SpectraReason
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
export PYTHONPATH="$(pwd)"   # Windows: $env:PYTHONPATH = (Get-Location).Path
```

## What to commit

| OK | Avoid |
|----|--------|
| Python source, tests, configs | `*.joblib`, `*.npz`, `*.sqlite` |
| `examples/spectra/` demo files | `data/experimental/` |
| `docs/`, report templates | Generated `reports/output_*` |
| `reports/reference_snapshots/*.html` | Personal cloud-sync folders or absolute local paths |
| Benchmark manifests (JSON/CSV) | Raw NIST or vendor libraries |

## Pull request checklist

- [ ] `python -m pytest ml/tests/ -q` passes
- [ ] `ruff check` passes
- [ ] `python .github/scripts/check_path_hygiene.py --hook <changed files>` passes
- [ ] Committed HTML and Markdown files use repository-relative paths and omit usernames and `file://` links
- [ ] Front-facing report smoke test if you touched `reports/` or `ml/ftir_*`
- [ ] Updated `docs/COMMANDS.md` if CLI flags changed
- [ ] Vulture findings reviewed (do not delete dynamic report hooks)

## Code style

- Match existing module layout (`ml/`, `reports/`, `lib/`).
- Prefer extending the ontology, rules, and ML layers separately, keeping ML scores
  alongside rule conclusions, since `fusion-mode annotate` is the production default.
- Comments only for non-obvious spectroscopy or guardrail rationale.

## Reporting issues

Open a [GitHub issue](https://github.com/glsalierno/SpectraReason/issues) and include
the spectrum format, an anonymized settings line, and whether the problem concerns
rules, guardrails, the ML advisory layer, or presentation. For security reports,
see [`SECURITY.md`](SECURITY.md).
