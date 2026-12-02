# No-Show Risk + Clinical Assistant

> **Decision support only. Not a diagnostic tool.** Built on public, synthetic-safe data for portfolio purposes.

End-to-end ML mini-platform that predicts appointment no-show risk, explains each prediction, monitors drift, and exposes everything through an API and a small clinical-assistant UI.

![Demo](docs/demo.gif)

## Why this project

Missed appointments waste clinical capacity and delay care. This project predicts which patients are most at risk of not attending so staff can target reminders and support, with calibrated probabilities and explanations clinicians can sanity-check.

## Results

| Model | ROC-AUC | PR-AUC | Recall @ threshold | Brier (raw) | Brier (calibrated) |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.699 | 0.323 | 0.370 | 0.1397 | _X_ |
| LightGBM / XGBoost | _X_ | _X_ | _X_ | _X_ | _X_ |

- Recall is measured at the top 20% of scores flagged, until Sprint 2 sets a validated threshold.
- Brier reference: a constant base-rate predictor scores 0.1508 (lower is better).
- Time-based split: train on appointments before `<date>`, test on after.
- Calibration: `<isotonic/Platt>`, reliability plot in `docs/`.
- Top drivers (SHAP): `<lead time, prior no-shows, SMS reminder, ...>`

### Fairness check

| Group | n | Recall | Precision | Calibration gap |
|---|---|---|---|---|
| Age 0-17 | | | | |
| Age 18-64 | | | | |
| Age 65+ | | | | |
| Female | | | | |
| Male | | | | |

Findings: `<short honest summary of any gaps>`

## Architecture

![Architecture](docs/architecture.png)

```
Raw data -> cleaning/features -> train + calibrate -> model artifact
                                                         |
Client/UI (Streamlit/React) <-> FastAPI (/predict, /explain, /health)
                                   |-> prediction log -> drift report
                                   |-> RAG (NICE guidelines, ChromaDB) with citations + guardrails
```

## Quick start

```bash
git clone https://github.com/Babilalewis20004/noshow-clinical-assistant.git
cd noshow-clinical-assistant
docker compose up --build
# API:  http://localhost:8000/docs
# UI:   http://localhost:8501
```

Local development:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Data: download the Kaggle "Medical Appointment No Shows" dataset into `data/raw/`.

## API

| Endpoint | Description |
|---|---|
| `POST /predict` | Returns calibrated no-show probability |
| `POST /explain` | Returns top SHAP drivers for one appointment |
| `GET /health` | Liveness and model version |

## Monitoring

- Every prediction is logged (inputs, score, model version, timestamp).
- Scheduled drift report (PSI / Evidently) compares live inputs to training data.

## Project structure

See the tree in `docs/structure.md`.

## Limitations and ethics

- Dataset is from one region/time period and may not generalise to NHS settings.
- Labels reflect attendance, not clinical need; the model must not be used to deprioritise patients.
- Risk scores should trigger supportive actions (reminders, transport help), never penalties.
- The model depends on the source clinic's reminder policy: SMS reminders only appear for appointments booked 3+ days ahead, so `sms_received` is entangled with lead time and must not be read as the effect of reminders. Predictions assume scoring after reminder scheduling, and a site with a different reminder schedule would need the model reviewed and retrained (see `docs/features.md`).
- Residual fairness gaps are documented above and should be reviewed before any real use.
- RAG answers are limited to retrieved NICE guidance and cite sources; out-of-scope questions are refused.

## Data governance

- No real patient data is used. A real deployment would need a DPIA, lawful basis under UK GDPR, data minimisation, role-based access, audit logging, and alignment with the NHS Data Security and Protection Toolkit (DSPT).

## Process

Built in four one-week sprints with issues and a project board: [Project board](link).

## Licence

MIT
