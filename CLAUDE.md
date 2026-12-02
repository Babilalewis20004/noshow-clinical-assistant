# CLAUDE.md

No-show risk prediction + clinical assistant (portfolio project). Decision support only; never diagnostic.
Backlog: `github-issues.md`. Work one sprint at a time; do not start later sprints unprompted.

## Setup
- Python 3.11 (`py -3.11 -m venv .venv`), then `pip install -e ".[dev]"`.
- Checks: `ruff check . && ruff format --check . && pytest`.
- Data: Kaggle "Medical Appointment No Shows" CSV in `data/raw/` (gitignored, never commit data).

## Conventions
- **Time-based split only.** Never random splits. Split by appointment date.
- **No leakage.** Prior no-show / appointment counts use only appointments whose date is strictly
  before the current row's scheduled date. Any new feature needs a leakage test.
- Fixed seed from `noshow.config.SEED`; dependencies pinned exactly in `pyproject.toml`.
- Type hints and Google-style docstrings on all public functions (ruff enforces).
- Logic lives in `src/noshow/`; notebooks only call it, never duplicate it.
- Metrics are written to JSON in `reports/metrics/`. README tables are filled from those files.
- **Never fabricate results.** Leave placeholders (`_X_`) until real metrics exist.
- Target `no_show`: 1 = patient missed the appointment, 0 = attended.
- Commits: one small commit per issue, `type(scope): message (#N)`.
- Tests use small synthetic frames; they must not need the real CSV.
