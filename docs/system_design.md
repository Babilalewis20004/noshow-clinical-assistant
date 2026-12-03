# System design

As of 2026-12-03 (v1.0.0). Decision support only; never diagnostic.

## Overview

The system predicts how likely a patient is to miss a booked appointment, explains each prediction, and serves both through an API and a small clinical-assistant UI. It is decision support only: a high score should trigger supportive action such as a reminder or transport help, never a penalty or a lower priority, and the system never diagnoses.

- **Data:** the public Kaggle "Medical Appointment No Shows" dataset (110,521 appointments after cleaning, public clinics in Vitoria, Brazil, April to June 2016). No real patient data from any UK service is used.
- **Users it is designed for:** clinic or booking staff who decide where to spend reminder and support effort.
- **Outputs:** a calibrated no-show probability, a yes/no flag at a validated threshold, the top drivers behind the score, and cited answers to general questions about patient engagement from a small set of NICE pages.
- **Built as:** a portfolio project in four one-week sprints, v1.0.0, one small commit per backlog issue.

## Architecture

The system has three parts: an offline build that turns the CSV into a hash-checked model file, a serving layer where only the API loads that file, and a guidance panel that runs inside the UI with its own local index.

![Architecture](architecture.png)

The model file is mounted read-only into the API container; the UI sends appointment details to the API over HTTP and never touches the model. Every API call is logged, and the drift report reads that log. A guidance question passes the guardrails first; only then is the index searched, and the answer returns to the UI with citations.

## ML pipeline

Every step is a module in `src/noshow/` run with `python -m`, and each writes its numbers to `reports/metrics/*.json`. The README and model card are filled from those files, never typed by hand.

1. **Load and clean** (`data/load.py`, `data/clean.py`). The target is encoded explicitly (`no_show` = 1 means missed) because the source column `No-show = "Yes"` is easy to invert. Rows with invalid ages (outside 0 to 115) or negative lead times are dropped.
2. **Features** (`features/build.py`). Demographics, condition flags, lead time, weekday, `sms_received`, `lead_ge_3d`, and patient history (prior appointments, prior no-shows and their rate). Full definitions are in `docs/features.md`.
3. **Leakage rule.** A past appointment counts towards history only if its date is strictly before the current row's scheduled date. History is computed before splitting, because it only looks backwards. Tests in `tests/test_features.py` check this, for example that flipping a later outcome leaves earlier rows unchanged.
4. **Time-based split** (`split.py`). Whole appointment days, never random rows: `train_core` (Apr 29 to May 19), validation May 20 to Jun 1 split into `val_a` and `val_b`, and test Jun 2 to Jun 8 (21,986 appointments).
5. **Baseline** (`models/baseline.py`). Scikit-learn logistic regression with one-hot encoding and scaling, to give a floor every later model must beat.
6. **LightGBM** (`models/gbm.py`). 20 seeded configurations sampled from a small grid, scored by expanding-window cross-validation over whole days inside `train_core`, then compared with the baseline on `val_a`.
7. **Calibration** (`models/calibrate.py`). Platt and isotonic scaling are compared on `val_b`; ties go to Platt, which has fewer parameters. Platt won.
8. **Threshold** (`models/threshold.py`). The highest cut on the raw score that reaches recall of at least 0.60 on `val_a`. Calibration is monotone, so the same cut holds after calibration.
9. **Artifact** (`models/artifact.py`). Model, calibrator, threshold and feature list are saved together in one joblib file, with a committed metadata JSON holding its SHA-256 hash. Loading refuses a file whose hash does not match.
10. **Explain** (`explain.py`). SHAP TreeExplainer gives global importance and the top drivers for a single appointment, in log-odds of the raw score. They describe how the model uses features, not causal effects.
11. **Final evaluation** (`final_eval.py`). Run once on the test set, after everything above is frozen. A like-for-like logistic regression gets the same threshold and calibration recipe so the comparison is fair.

| Model (test set) | ROC-AUC | PR-AUC | Recall at threshold | Brier (calibrated) |
|---|---|---|---|---|
| LightGBM, Platt-calibrated | 0.727 | 0.323 | 0.506 | 0.1370 |
| Logistic regression, like-for-like | 0.697 | 0.320 | 0.517 | 0.1399 |

Source: `reports/metrics/final_test.json`. A constant base-rate predictor scores 0.1508 Brier. LightGBM ranks patients better, but the gain in PR-AUC is small, and the threshold reaches recall 0.51 on test, below its 0.60 target on validation.

## Serving: API and UI

The model is served by one FastAPI service, and the Streamlit UI is a separate process that only talks to it over HTTP. The UI never loads the model, so the API is the single place where scoring happens and gets logged.

**API** (`src/noshow/api/`), started with `uvicorn noshow.api.app:create_app --factory`:

| Endpoint | Returns |
|---|---|
| `POST /predict` | Calibrated probability, flag at the validated threshold, model version, a note on what the threshold means |
| `POST /explain` | The same, plus the top `n` SHAP drivers (default 5), each with a direction |
| `GET /health` | Status, model version and the artifact's SHA-256 |

- **Startup:** the app factory loads the artifact once and checks its hash against the committed metadata. A missing or altered model file stops the service from starting.
- **Input contract** (`schemas.py`): Pydantic models with `extra="forbid"`, so unknown fields such as names or patient IDs are rejected. Ages are bounded 0 to 115, flags are 0 or 1, and weekdays and gender are fixed choices.
- **Disclaimer:** every response carries the "decision support only, not diagnosis" notice.
- **Prediction log** (`prediction_log.py`): every call appends one line to `logs/predictions.jsonl` with timestamp, endpoint, model version, inputs, raw and calibrated score and flag. A lock makes appends thread-safe. Age and neighbourhood can still identify people in small areas, so the log is treated as sensitive.

**UI** (`app/streamlit_app.py`, helpers in `src/noshow/ui/`) has two tabs:

- **Risk:** a form for one appointment, with higher- and lower-risk presets. It shows the probability, the flag and a bar chart of the top drivers. A banner stays on screen saying the score is a prompt for staff judgement and must not be used to deny, delay or penalise care.
- **Guidance:** the RAG panel described in the next section. It runs inside the UI process, not the API.

The UI's HTTP client and view helpers live in `src/noshow/ui/` rather than in the Streamlit script, so they can be unit-tested without a browser.

## Guidance panel (RAG)

The Guidance tab answers general questions about patient engagement from five public NICE pages, quoting passages with their source links, and refuses anything clinical. By default no LLM is involved: answers are extractive, so they cannot contain invented text.

1. **Sources** (`rag/sources.py`). Only the five URLs and titles are committed. NICE's reuse terms require approval for some uses, including AI, so ingest needs an explicit `--accept-nice-terms` flag.
2. **Ingest** (`rag/ingest.py`, `rag/chunking.py`). Fetches each page politely (robots.txt respected, one attempt, a delay between requests), keeps the readable blocks with their section headings, and stores chunks in a local ChromaDB index (176 chunks in the evaluated build). The index is gitignored, so no NICE text is in the repository.
3. **Guardrails first** (`rag/guardrails.py`). Rule-based checks refuse diagnosis, dosing and patient-specific treatment questions before any retrieval runs. The rules lean towards refusing, because a wrong refusal costs a rephrase but a wrong answer could cost much more.
4. **Retrieve** (`rag/store.py`). Up to 4 passages by cosine distance. Passages beyond a distance of 0.65 count as not relevant, and if none remain the answer is "Not found in the indexed guidance."
5. **Answer** (`rag/answer.py`, `rag/llm.py`). The default extractive generator quotes the passages with numbered citations. A local Ollama model is opt-in through `NOSHOW_LLM_BACKEND=ollama`, and only answers that cite a retrieved passage are kept. No API keys or cloud LLMs are used.

**Evaluation** (`rag/eval.py`, 20 questions in `eval/rag_questions.json`): citation accuracy 7 of 7, refusal accuracy 7 of 9, out-of-scope declined 3 of 4. A manual read judged 5 of 7 in-scope answers good, 1 partial and 1 weak. Three questions that should not have been answered were answered (q11, q17, q18), and they are documented, not tuned away. The set is small and written by the same author as the rules, so it is a smoke test, not a benchmark. Details in `docs/rag.md`.

## Monitoring

Drift monitoring compares what the API is being asked about with what the model was trained on, using the Population Stability Index (PSI) per input feature.

- **Reference profile** (`monitoring/reference.py`): binned distributions of each feature on `train_core`, saved as aggregates only in `reports/metrics/drift_reference.json`.
- **Report** (`monitoring/report.py`): reads `logs/predictions.jsonl`, computes PSI per feature, and writes JSON and HTML to `reports/drift/`. It exits with code 1 when a feature passes `--fail-above`, so a scheduler or CI job can alert on it.
- **Reading PSI:** under 0.1 stable, 0.1 to 0.25 moderate, over 0.25 major. This is an industry convention, not a statistical test.
- **Simulated demo** (`monitoring/simulate.py`): the data covers only about six weeks, so there is no real drift to show. The script lengthens lead times by 7 days on a sample and runs the normal report. Its output is labelled simulated and is not evidence about the model.

Monitoring covers input drift only. Outcome-based checks (is recall holding up?) would need real attendance labels fed back, which this project does not have.

## Tech stack and why

The stack is deliberately standard and local-first: every tool is free, runs on a laptop, needs no API keys, and is one a hiring team would recognise. All versions are pinned exactly in `pyproject.toml`, with a full lock in `requirements.lock`.

| Layer | Choice (version) | Why this one | Alternatives not chosen |
|---|---|---|---|
| Language | Python 3.11 | The standard for ML; every library below supports it | Newer Python, avoided until all ML wheels support it |
| Data | pandas 3.1, pyarrow 26, NumPy 2.4 | Tabular data of 110k rows fits in memory; Parquet keeps types between steps | Polars or Spark: not needed at this size |
| Baseline model | scikit-learn 1.9 logistic regression | Simple, interpretable floor; scikit-learn pipelines and metrics are the common vocabulary | None; a baseline should be plain |
| Main model | LightGBM 4.7 | Strong on tabular data, handles categorical features natively, fast to tune on a laptop | XGBoost or CatBoost: similar accuracy, LightGBM is lighter; deep learning: no gain on small tabular data |
| Calibration | Platt and isotonic, hand-written on scikit-learn | Staff act on probabilities, so they must mean what they say; both methods compared, Platt chosen | `CalibratedClassifierCV`, avoided to keep the calibration slice explicit and time-ordered |
| Explainability | SHAP 0.51 (TreeExplainer) | Exact, fast attributions for tree models, global and per-prediction | LIME: approximate and less stable |
| Plots | Matplotlib 3.11 | Static PNGs for docs and reports | Plotly: interactivity not needed in docs |
| API | FastAPI 0.165, Pydantic 2.14, Uvicorn 0.55 | Typed request validation, automatic OpenAPI docs at `/docs`, and an in-process test client | Flask: no built-in validation or schema docs |
| UI | Streamlit 1.68, httpx 0.29 | A working form and charts in pure Python, quick to build for a demo | React front end: far more work for a portfolio UI |
| Vector store | ChromaDB 1.5 | Embedded, persists to a folder, no server to run | FAISS: no metadata store; hosted vector databases: need accounts and keys |
| Embeddings | MiniLM (ONNX, bundled with Chroma) | Small, runs on CPU, no download of a large model | OpenAI embeddings: need a key and send text to a third party |
| Answer generation | Extractive by default, Ollama opt-in | Extractive cannot invent text; Ollama keeps any LLM local | Cloud LLM APIs: cost, keys, and sending clinical-adjacent text off the machine |
| HTML parsing | Beautiful Soup 4.15 | Reliable extraction of headings and paragraphs from NICE pages | Hand-written regex: fragile |
| Packaging | setuptools, `src/` layout, editable install | Tests import the installed package, catching missing files early | Poetry or uv: fine, but setuptools needs no extra tool |
| Quality | Ruff 0.17 (lint and format), pre-commit 4.7 | One fast tool for both lint and format, run before each commit | Black plus Flake8 plus isort: three tools for the same job |
| Tests | pytest 9.2, pytest-cov 7.1 | 152 tests on small synthetic frames, so CI needs no data | None |
| Containers | Docker multi-stage, Docker Compose | Slim, non-root images; one command starts API and UI | Kubernetes: far beyond a local demo |
| CI | GitHub Actions | Free for public repos; runs lint, format, tests with coverage and an image build on every push | None |

## Engineering practices

The project is built so that someone else can clone it, rebuild the same model and trust the numbers.

- **Reproducibility:** one seed (`noshow.config.SEED = 42`) for every random step, exact version pins, and a metadata file that records the model's hash, features, library versions and which metric files its numbers came from.
- **Single source of truth for results:** every script writes JSON to `reports/metrics/`, and documentation tables are filled from those files (`python -m noshow.report` renders the fairness and ablation tables). No result is typed in by hand.
- **Tests:** 152 pytest tests on small synthetic frames, so neither CI nor a reviewer needs the Kaggle CSV. They cover cleaning, leakage, splitting, each model step, the artifact hash check, the API, the UI helpers, drift and the RAG rules.
- **Lint and format:** Ruff, with type hints and Google-style docstrings required on public functions. Pre-commit runs Ruff plus whitespace, end-of-file and large-file checks before every commit.
- **CI** (`.github/workflows/ci.yml`): on every push and pull request, lint, format check, tests with coverage, and a Docker image build.
- **Containers:** multi-stage builds, no compilers in the runtime image, a non-root user, read-only root filesystems, and health checks. The model is mounted read-only from `./models`, so no model or data is ever inside an image. The UI waits for the API to report healthy before starting.
- **Code layout:** all logic lives in `src/noshow/`; the one notebook (`notebooks/01_eda.ipynb`) only calls it. The repository map is in `docs/structure.md`.
- **Process:** four one-week sprints, a written backlog (`github-issues.md`), one small commit per issue in the form `type(scope): message (#N)`, and a changelog for v1.0.0.

## Responsible ML and limitations

The biggest known problem is an age gap: on the test set the model flags 72% of real no-shows among 18 to 34 year olds but only 13% among patients aged 65 and over. The intervals do not overlap, and no mitigation has been applied. If staff relied on the flags alone, older patients would get less outreach.

- **Fairness audit** (`fairness.py`, `docs/fairness.md`): recall, precision and calibration gap by age band and gender, with bootstrap 95% intervals. Gender shows no meaningful gap. Precision is similar across age groups; the problem is how many older patients' no-shows are flagged at all.
- **Ablation** (`ablation.py`): the model refitted without groups of features, to show how much each group contributes.
- **Causality:** `sms_received` and SHAP values describe associations under this clinic's reminder policy, where SMS was only sent for bookings 3 or more days ahead. They must not be read as the effect of reminders.
- **Data limits:** one Brazilian city, about six weeks in 2016, not NHS data. The model would need revalidation before any other use.
- **Privacy by design:** the API rejects names and IDs, so they cannot reach the log, and no data or model is committed or baked into images.
- **Governance** (`docs/ethics_and_governance.md`): UK GDPR notes, DPIA screening, data minimisation and DSPT awareness. None of these assessments has been carried out; they list what a real deployment would need.
- **Model card** (`docs/model_card.md`): intended and prohibited uses, performance, threshold, calibration and how to reproduce.

## Configuration

All settings are environment variables with working defaults; none are secrets.

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `NOSHOW_MODEL_DIR` | API | repo `models/` (`/app/models` in Docker) | Folder holding the model file and its metadata |
| `NOSHOW_LOG_PATH` | API | `logs/predictions.jsonl` | Prediction log file |
| `NOSHOW_API_URL` | UI | `http://localhost:8000` (`http://api:8000` in Docker) | Where the UI sends scoring requests |
| `NOSHOW_CHROMA_DIR` | UI, ingest | `data/chroma` (`/data/chroma` in Docker) | Guidance index folder |
| `NOSHOW_RAG_COLLECTION` | UI, ingest | `nice_guidance` | ChromaDB collection name |
| `NOSHOW_RAG_TOP_K` | UI | `4` | Passages retrieved per question |
| `NOSHOW_RAG_MAX_DISTANCE` | UI | `0.65` | Relevance cutoff (cosine distance); untuned |
| `NOSHOW_LLM_BACKEND` | UI | `extractive` | `extractive` (no LLM) or `ollama` |
| `NOSHOW_OLLAMA_URL` | UI | `http://localhost:11434` | Local Ollama server |
| `NOSHOW_OLLAMA_MODEL` | UI | `llama3.2` | Ollama model name |
| `NOSHOW_EMBED_BACKEND` | UI, ingest | `default` | `default` (Chroma's ONNX MiniLM) or `sentence-transformers`; the index must be rebuilt if changed |

## Open documentation items (as of 2026-12-03)

- The demo GIF is not recorded yet. Steps are in `docs/demo.md`; once `docs/demo.gif` exists, uncomment its line at the top of the README.
