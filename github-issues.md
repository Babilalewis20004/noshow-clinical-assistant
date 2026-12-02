# GitHub Issues Backlog

Create 4 milestones (Sprint 1-4) and labels: `data`, `ml`, `api`, `devops`, `ui`, `docs`, `fairness`, `rag`, `stretch`.
Board columns: Backlog / In progress / Review / Done.

---

## Sprint 1: Data + baseline

**#1 Set up repo, tooling and project board** `devops`
- [ ] pyproject.toml, ruff, pre-commit, .gitignore (data/raw)
- [ ] Folder structure, MIT licence, issue templates
- [ ] Board and milestones created

**#2 Exploratory data analysis** `data`
- [ ] Missingness, distributions, class balance
- [ ] No-show rate by age, day, lead time, SMS, neighbourhood
- [ ] Notebook `01_eda.ipynb` with findings summary

**#3 Data cleaning pipeline** `data`
- [ ] Fix column typos, parse dates, drop invalid ages and negative lead times
- [ ] Encode target (`No-show` -> 0/1) clearly
- [ ] Unit tests for cleaning functions

**#4 Feature engineering** `data` `ml`
- [ ] Lead time, day of week, prior appointments, prior no-show count per patient (no leakage)
- [ ] Age bands, SMS flag, chronic condition flags
- [ ] Document each feature and leakage checks

**#5 Time-based train/test split** `ml`
- [ ] Split by appointment date, no patient-level leakage issues noted
- [ ] Save splits reproducibly (seeded)

**#6 Logistic regression baseline** `ml`
- [ ] Train, evaluate (ROC-AUC, PR-AUC, precision/recall)
- [ ] Record results in a metrics JSON

---

## Sprint 2: Modelling + trust

**#7 Gradient boosting model + tuning** `ml`
- [ ] LightGBM or XGBoost with cross-validated tuning
- [ ] Compare against baseline in a results table

**#8 Threshold selection** `ml`
- [ ] Choose operating threshold with a stated rationale (e.g. recall target)
- [ ] Precision/recall curve in `docs/`

**#9 Probability calibration** `ml`
- [ ] Isotonic vs Platt comparison
- [ ] Reliability plot and Brier score before/after

**#10 SHAP explainability** `ml`
- [ ] Global summary plot
- [ ] Function returning top-N drivers for a single prediction

**#11 Fairness analysis** `fairness`
- [ ] Recall, precision and calibration by age band and gender
- [ ] Written findings and mitigation ideas

**#12 Model card** `docs`
- [ ] Intended use, data, metrics, limitations, ethical considerations

---

## Sprint 3: Service + CI

**#13 FastAPI service** `api`
- [ ] `/predict`, `/explain`, `/health`
- [ ] Pydantic schemas with validation and example payloads

**#14 Containerise** `devops`
- [ ] Dockerfile (slim image, non-root user)
- [ ] docker-compose with API + UI

**#15 Tests** `api` `devops`
- [ ] pytest for features, model loading and API endpoints
- [ ] Coverage report

**#16 GitHub Actions CI** `devops`
- [ ] Lint, test, build image on every PR
- [ ] Status badge in README

**#17 Prediction logging** `api`
- [ ] Log inputs, score, model version, timestamp (no direct identifiers)

**#18 Drift monitoring** `ml` `devops`
- [ ] PSI or Evidently report comparing live inputs vs training
- [ ] Scheduled run and saved HTML report

---

## Sprint 4: Assistant UI + polish

**#19 Clinical assistant UI** `ui`
- [ ] Scenario input form, risk gauge, top drivers chart
- [ ] "Decision support only" banner

**#20 RAG panel over NICE guidelines** `rag`
- [ ] Ingest public NICE guideline pages into ChromaDB
- [ ] Answers with citations and source links
- [ ] Guardrails: refuse diagnosis/dosing requests and out-of-scope questions

**#21 RAG evaluation** `rag`
- [ ] 15-20 test questions, check citation accuracy and refusals

**#22 README, architecture diagram, demo GIF** `docs`
- [ ] Fill in results and fairness tables with real numbers
- [ ] Architecture diagram in `docs/`

**#23 Ethics and data governance write-up** `docs`
- [ ] Limitations, UK GDPR, DPIA notes, DSPT awareness

**#24 Release v1.0** `devops`
- [ ] Tag release, changelog, pinned dependencies

---

## Stretch

**#25 Early-diagnosis model (UCI diabetes or heart disease)** `stretch` `ml`
- [ ] Train, calibrate and explain behind `/predict/diagnosis-risk`
- [ ] Add to model card with clear non-diagnostic disclaimer
