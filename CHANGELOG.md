# Changelog

All notable changes to this project. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Issue numbers refer to `github-issues.md`.

Decision support only, not diagnosis. Metrics are in `reports/metrics/`; this file does not restate them beyond the headline in the README.

## [Unreleased]

### Added

- System design document: architecture, pipeline, stack choices and reasons (`docs/system_design.md`).
- README "At a glance" summary.

### Changed

- RAG manual spot check done: of the 7 in-scope answers, 5 answer the question, 1 partly (q03) and 1 weakly (q05), none wrong (`docs/rag.md`). This supersedes the 1.0.0 note that it had not been done.
- README setup sections merged into "Try it with Docker"; stale references updated. Model card rebuild order completed.

## [1.0.0] - 2026-12-02

First release. Portfolio project on a public dataset; no real patient data.

### Added

- Sprint 4: assistant UI and polish
  - Streamlit UI that calls the FastAPI service over HTTP and never loads the model: scenario form, risk bar with the API's flag, top SHAP drivers chart, permanent "decision support only" banner; `Dockerfile.ui` and a `ui` service in `docker-compose.yml` (#19).
  - Guidance panel over a small illustrative set of public NICE pages, built into a local ChromaDB index by `python -m noshow.rag.ingest` (no NICE text committed; robots.txt respected; `--accept-nice-terms` required). Cited answers, refusals for diagnosis, dosing and patient-specific treatment, and "Not found in the indexed guidance" when nothing relevant is retrieved. Extractive by default; local Ollama opt-in (#20, see `docs/rag.md`).
  - RAG evaluation: 20-question smoke test, citation and refusal metrics saved to `reports/metrics/rag_eval.json` (#21).
  - Architecture diagram, demo GIF recording steps, Kaggle dataset link, README tables checked against the saved metric files (#22).
  - Ethics and data governance write-up: limitations, the age-gap finding, UK GDPR, DPIA screening, data minimisation, DSPT awareness (#23).
- Sprint 3: service and CI
  - FastAPI service with `/predict`, `/explain` and `/health`, schemas with examples (#13); slim non-root Docker image and compose file (#14); API tests on a synthetic model (#15); GitHub Actions for lint, test and image build (#16); JSONL prediction logging without identifiers (#17); PSI drift report and a clearly labelled simulated-drift demo (#18).
- Sprint 2: modelling and trust
  - Tuned LightGBM compared with a like-for-like logistic regression (#7); operating threshold chosen on validation (#8); Platt calibration and a hash-checked model artifact (#9); SHAP summary and per-prediction drivers (#10); fairness audit by age and gender plus feature ablation (#11); model card (#12).
- Sprint 1: data and baseline
  - Tooling, cleaning pipeline, leakage-safe features, time-based split by appointment date, EDA notebook and logistic regression baseline (#1 to #6).

### Known limitations

- The model under-flags older patients (recall 0.13 for 65+ versus 0.72 for 18-34 on the test set); no mitigation applied (`docs/fairness.md`, `docs/ethics_and_governance.md`).
- One region, about six weeks of 2016 data, not NHS data; moderate discrimination; threshold recall on the test set (0.506) fell short of the 0.60 validation target (`docs/model_card.md`).
- Guidance panel: illustrative corpus; in a small author-written test (20 questions, full pipeline) 3 questions that should have been refused or declined were answered: two paraphrased dosing and patient-specific requests the refusal rules missed, and one near-topic out-of-scope question that passed the untuned 0.65 relevance cutoff; citation accuracy was 7 of 7 but the manual spot check has not been done (`docs/rag.md`, `reports/metrics/rag_eval.json`). Use of NICE content is subject to NICE's terms.
- The demo GIF (`docs/demo.gif`) is not included; steps are in `docs/demo.md`.
- No authentication on the API or UI; not suitable for real patient data without the governance steps in `docs/ethics_and_governance.md`.

### Changed

- Version bumped from 0.1.0 to 1.0.0 (package and API). `requirements.lock` regenerated from a clean environment; new optional extras `ui` and `rag`, all dependencies pinned exactly.

[1.0.0]: https://github.com/Babilalewis20004/noshow-clinical-assistant/releases/tag/v1.0.0
