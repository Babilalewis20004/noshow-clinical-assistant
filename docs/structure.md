# Project structure

```
src/noshow/        importable package (data, features, split, models)
tests/             pytest suite (synthetic data only, no CSV required)
notebooks/         thin notebooks that call src/ code
data/raw/          Kaggle CSV goes here (gitignored)
data/processed/    cleaned features and splits (gitignored)
reports/metrics/   metrics JSON files (source of truth for README tables)
docs/              documentation and plots
app/               UI (Sprint 4)
.github/workflows/ CI (Sprint 3)
```

## Creating GitHub milestones, labels and issues

Needs the `gh` CLI (`gh auth login`). Run from the repo root after pushing:

```bash
for s in 1 2 3 4; do gh api repos/:owner/:repo/milestones -f title="Sprint $s"; done
for l in data ml api devops ui docs fairness rag stretch; do gh label create "$l"; done
```
