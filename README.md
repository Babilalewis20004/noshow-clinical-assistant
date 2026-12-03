# No-Show Risk + Clinical Assistant

[![CI](https://github.com/Babilalewis20004/noshow-clinical-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Babilalewis20004/noshow-clinical-assistant/actions/workflows/ci.yml)

> **Decision support only. Not a diagnostic tool.** Built on public, synthetic-safe data for portfolio purposes.

End-to-end ML mini-platform that predicts appointment no-show risk, explains each prediction, monitors drift, and exposes everything through an API and a small clinical-assistant UI.

<!-- Demo GIF: record it per docs/demo.md, commit docs/demo.gif, then uncomment the next line.
![Demo](docs/demo.gif)
-->

## At a glance

- **Task:** predict appointment no-show risk (Kaggle "Medical Appointment No Shows", 110k appointments, Vitoria, Brazil, 2016).
- **Result:** LightGBM with Platt calibration reaches ROC-AUC 0.727 and PR-AUC 0.323 on a held-out week (21,986 appointments), against 0.697 and 0.320 for a like-for-like logistic regression. Gains are modest and reported as such.
- **Rigour:** time-based split by appointment date only, leakage tests on every history feature, a fixed seed and exactly pinned dependencies.
- **Responsible ML:** subgroup fairness audit (it found a real recall gap for patients aged 65+, documented and not hidden), model card, and an ethics and governance write-up.
- **Platform:** FastAPI (`/predict`, `/explain`, `/health`), Streamlit UI with SHAP drivers, PSI drift monitoring, and a guardrailed, cited RAG guidance panel. Docker Compose and CI included.

## Try it with Docker (about 5 minutes once the model is built)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with Compose), Git, Python 3.11, and the Kaggle CSV. The trained model is not in the repository, so step 2 builds it from the data first (a few minutes; Docker alone cannot do this).

**1. Get the code**

```bash
git clone https://github.com/Babilalewis20004/noshow-clinical-assistant.git
cd noshow-clinical-assistant
```

**2. Build the model** (one-off). Download the [Kaggle CSV](https://www.kaggle.com/datasets/joniarroba/noshowappointments) into `data/raw/`, then:

```powershell
# Windows PowerShell
py -3.11 -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m noshow.split ; python -m noshow.models.gbm ; python -m noshow.models.threshold ; python -m noshow.models.artifact
```

```bash
# macOS / Linux
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m noshow.split && python -m noshow.models.gbm && python -m noshow.models.threshold && python -m noshow.models.artifact
```

This writes `models/noshow_model.joblib` and its metadata (both stay out of the Docker images and are mounted read-only into the API container).

**3. Start everything**

```bash
docker compose up --build
```

The first build takes a few minutes. The UI starts once the API reports healthy.

- UI: <http://localhost:8501>
- API docs: <http://localhost:8000/docs>

**4. Try the Risk tab.** Click **Example: higher risk**, then **Score appointment**: you get a probability, a flag at the validated threshold and the top drivers chart. Click **Example: lower risk** and compare. The "decision support only, not diagnosis" banner stays on screen. In the API docs, try `POST /explain` or `GET /health`.

**5. Optional: the Guidance tab.** Without an index it still refuses diagnosis, dosing and patient-specific questions (try "What dose of ibuprofen is safe?"), but it cannot give cited answers. Those need a local index of five public NICE pages. **Read NICE's reuse terms first** (`docs/rag.md`; NICE requires approval for some uses, including AI purposes), then:

```bash
docker compose run --rm ingest --accept-nice-terms
docker compose up -d --force-recreate ui
```

Then ask "How should clinicians involve patients in decisions about medicines?" and open the cited links. The index lives in a Docker volume on your machine; nothing from NICE is stored in this repository.

**6. Stop**

```bash
docker compose down        # add -v to also delete the guidance index and the embedding-model cache
```

Troubleshooting:

- *API container exits or is unhealthy:* the model files are missing from `models/`; re-run step 2 and check `models/noshow_model.joblib` exists.
- *Port 8000 or 8501 already in use:* stop whatever is using it (for example a local `streamlit run`) and retry.
- *Guidance says the index is empty:* the Docker UI reads the index in its own Docker volume, not your local `data/chroma/`. Run the `ingest` command in step 5.
- The first guidance question or ingest downloads a small embedding model into a Docker volume, so it is slower once.

## Why this project

Missed appointments waste clinical capacity and delay care. This project predicts which patients are most at risk of not attending so staff can target reminders and support, with calibrated probabilities and explanations clinicians can sanity-check.

## Results

| Model | ROC-AUC | PR-AUC | Recall @ threshold | Brier (raw) | Brier (calibrated) |
|---|---|---|---|---|---|
| Logistic regression (Sprint 1 baseline, full training period) | 0.699 | 0.323 | 0.370 (top 20%) | 0.1397 | n/a (not computed) |
| Logistic regression (train_core, like-for-like) | 0.697 | 0.320 | 0.517 | 0.1403 | 0.1399 |
| LightGBM (tuned, Platt-calibrated) | 0.727 | 0.323 | 0.506 | 0.1370 | 0.1370 |

- Sources: `reports/metrics/baseline.json` (first row) and `reports/metrics/final_test.json` (other rows). The Sprint 1 baseline was never calibrated, so it has no calibrated Brier; the like-for-like row below it is the fair comparison.
- All figures are on the held-out test set (2016-06-02 to 2016-06-08, 21,986 appointments). LightGBM and the like-for-like logistic regression are fitted on the same `train_core` slice and scored with the same recipe; the Sprint 1 baseline row is kept as first reported (it used the full training period and a top-20% recall).
- Recall @ threshold: the threshold is the highest score cut reaching recall >= 0.60 on the validation slice `val_a` (recall 0.60, precision 0.36, 34% flagged there). On the test set it flags 28% of appointments and reaches recall 0.51, below the 0.60 target (see `docs/fairness.md`). Precision-recall curve: `docs/pr_curve.png`.
- Brier reference: a constant base-rate predictor scores 0.1508 on the test set (lower is better). Calibration made no measurable difference to Brier on the test set.
- Time-based split by appointment date: train_core 2016-04-29 to 05-19, validation 05-20 to 06-01 (`val_a` for model choice and threshold, `val_b` for calibration), test 2016-06-02 to 06-08. The test set is used for final reporting only.
- Calibration: Platt scaling, fitted on `val_b`; reliability plot in `docs/reliability.png`.
- Top drivers (SHAP, mean |value|): lead time, age, neighbourhood, `lead_ge_3d`, prior no-show rate, `sms_received`. These describe how the model uses features, not causal effects (see `docs/features.md`). Plot: `docs/shap_summary.png`.
- Model card: `docs/model_card.md`. Fairness and ablation detail: `docs/fairness.md`.

### Fairness check

| Group | n | Recall | Precision | Calibration gap |
|---|---|---|---|---|
| Age 0-17 | 5,435 | 0.64 | 0.32 | -0.009 |
| Age 18-64 | 13,523 | 0.51 | 0.34 | -0.017 |
| Age 65+ | 3,028 | 0.13 | 0.29 | -0.010 |
| Female | 14,410 | 0.50 | 0.33 | -0.013 |
| Male | 7,576 | 0.51 | 0.34 | -0.017 |

Findings (test set, threshold from `val_a`): gender shows no meaningful gap. **Age does**: recall falls from 0.72 (18-34) to 0.21 (50-64) and 0.13 (65+), with non-overlapping 95% intervals, as only 6% of patients aged 65+ are flagged versus 45% of those aged 18-34. Precision is similar across groups, and calibration gaps are small (all groups under-predicted by roughly 1-3 points). No mitigation has been applied; ideas and limits are in `docs/fairness.md`.

## Architecture

Full system design, stack choices and the reasons behind them: [`docs/system_design.md`](docs/system_design.md).

![Architecture](docs/architecture.png)

```
Raw data -> cleaning/features -> train + calibrate -> model artifact
                                                         |
Streamlit UI --HTTP--> FastAPI (/predict, /explain, /health)
     |                    |-> prediction log -> drift report
     |-> guidance panel (in the UI process): guardrails + ChromaDB retrieval over a
         locally built NICE index, with citations (see docs/rag.md)
```

## Local development

Setup is the same as steps 1 and 2 of the Docker walkthrough above (also see `docs/model_card.md`, "Reproducing"). Then:

```bash
ruff check . && ruff format --check . && pytest
uvicorn noshow.api.app:create_app --factory
```

Data: download the Kaggle ["Medical Appointment No Shows"](https://www.kaggle.com/datasets/joniarroba/noshowappointments) dataset (public clinics in Vitoria, Brazil, 2016) into `data/raw/`. Check the dataset page for its licence and terms; the CSV is never committed.

## API

| Endpoint | Description |
|---|---|
| `POST /predict` | Calibrated no-show probability, flag at the validated threshold, model version |
| `POST /explain` | Same, plus the top-N SHAP drivers (`n`, default 5) for one appointment |
| `GET /health` | Status, model version and artifact SHA-256 |

Every response carries a "decision support only, not diagnosis" notice. Requests take raw appointment facts (no names or IDs; unknown fields are rejected) and example payloads are in the interactive docs at `/docs`. Run locally after building the model (`python -m noshow.models.artifact`):

```bash
uvicorn noshow.api.app:create_app --factory
curl -X POST localhost:8000/predict -H "content-type: application/json" -d '{"age":24,"lead_time_days":21,"gender":"F","neighbourhood":"JARDIM CAMBURI","scholarship":0,"hypertension":0,"diabetes":0,"alcoholism":0,"has_handicap":0,"sms_received":1,"prior_appointments":3,"prior_no_shows":2,"appointment_weekday":"Monday"}'
```

`prior_appointments` / `prior_no_shows` must count only appointments dated strictly before this one's scheduled date; the API cannot check this.

## Guidance panel (RAG)

The UI's Guidance tab answers questions from a small, illustrative set of public NICE pages on shared decision making, adherence and patient engagement, with source titles and URLs. No NICE text is in this repository: build the index yourself after reading NICE's reuse terms (`docs/rag.md`).

```bash
python -m noshow.rag.ingest --accept-nice-terms   # or: docker compose run --rm ingest --accept-nice-terms
```

RAG evaluation (20-question smoke test, `docs/rag.md`, `reports/metrics/rag_eval.json`): on the full pipeline (local index, extractive mode) citation accuracy is 7 of 7, refusal accuracy 7 of 9, out-of-scope questions declined 3 of 4, and 3 questions that should have been refused or declined were answered (a near-topic out-of-scope question and two paraphrased dosing and patient-specific requests). Citation accuracy checks the cited URL, not that the passage answers the question; a manual read of the 7 in-scope answers judged 5 as answering the question, 1 partly (q03) and 1 weakly (q05), none wrong. Details and caveats in `docs/rag.md`.

The default answer mode is extractive (cited passages, no LLM). A local Ollama model is opt-in via `NOSHOW_LLM_BACKEND=ollama`. No API keys are used.

## Monitoring

- Every `/predict` and `/explain` call is appended to `logs/predictions.jsonl` (timestamp, model version, model inputs, score, flag; override with `NOSHOW_LOG_PATH`). No names or IDs are accepted by the API, so none are logged. Exact age and neighbourhood can still be quasi-identifiers: treat the log as sensitive.
- Drift report: PSI per input feature, logged inputs vs the training distribution, saved as JSON and HTML (`python -m noshow.monitoring.report`, schedulable; see `docs/monitoring.md`).
- The Kaggle data spans about six weeks, so no real drift can be shown. `python -m noshow.monitoring.simulate` produces a clearly labelled **simulated** demo (lead times shifted by 7 days); it is not evidence about the model.

## Project structure

See the tree in `docs/structure.md`.

## Limitations and ethics

- Dataset is from one region/time period and may not generalise to NHS settings.
- Labels reflect attendance, not clinical need; the model must not be used to deprioritise patients.
- Risk scores should trigger supportive actions (reminders, transport help), never penalties.
- The model depends on the source clinic's reminder policy: SMS reminders only appear for appointments booked 3+ days ahead, so `sms_received` is entangled with lead time and must not be read as the effect of reminders. Predictions assume scoring after reminder scheduling, and a site with a different reminder schedule would need the model reviewed and retrained (see `docs/features.md`).
- Residual fairness gaps are documented above and should be reviewed before any real use.
- RAG answers are limited to retrieved NICE guidance and cite sources; diagnosis, dosing and patient-specific treatment requests are refused and out-of-scope questions get "Not found in the indexed guidance". The corpus is a small illustrative set, not full NICE guidance, and use of NICE content is subject to NICE's terms (see `docs/rag.md`).

## Data governance

- No real patient data is used. A real deployment would need a DPIA, lawful basis under UK GDPR, data minimisation, role-based access, audit logging, and alignment with the NHS Data Security and Protection Toolkit (DSPT). Details, DPIA screening notes and the age-gap finding are in [`docs/ethics_and_governance.md`](docs/ethics_and_governance.md); none of those assessments has been carried out.

## Process

Built in four one-week sprints, one small commit per issue. The backlog is in [`github-issues.md`](github-issues.md).

## Licence

MIT
