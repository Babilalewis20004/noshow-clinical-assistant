# Project structure

```
src/noshow/        importable package (data, features, split, models)
src/noshow/api/    FastAPI app, schemas, prediction log
src/noshow/monitoring/  PSI drift report, reference profile, simulated demo
src/noshow/rag/    guidance panel: sources list, ingest, ChromaDB store, guardrails, answers
tests/             pytest suite (synthetic data only, no CSV required)
notebooks/         thin notebooks that call src/ code
data/raw/          Kaggle CSV goes here (gitignored)
data/processed/    cleaned features and splits (gitignored)
reports/metrics/   metrics JSON files (source of truth for README tables)
docs/              documentation and plots (monitoring.md, model_card.md, ...)
reports/drift/     drift reports (simulated demo committed; real reports from logs)
logs/              prediction log (gitignored)
models/            model binary (gitignored) + committed metadata; mounted into Docker
Dockerfile, Dockerfile.ui, docker-compose.yml, .dockerignore   API and UI images (no model or data baked in)
app/               Streamlit UI (calls the API over HTTP); src/noshow/ui/ holds its helpers
.github/workflows/ CI: ruff, pytest with coverage, docker build
```

## Creating GitHub milestones, labels and issues

Needs the `gh` CLI (`gh auth login`). Run from the repo root after pushing:

```bash
for s in 1 2 3 4; do gh api repos/:owner/:repo/milestones -f title="Sprint $s"; done
for l in data ml api devops ui docs fairness rag stretch; do gh label create "$l"; done
```
