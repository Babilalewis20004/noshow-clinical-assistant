# Ethics and data governance

Decision support only, not diagnosis. This is a portfolio project built on a public dataset; **no real patient data is processed and none of the assessments below has been carried out**. This page records what a real deployment in the UK would need to think about and what this repository does and does not do. It is awareness, not legal advice and not a completed DPIA. Take advice from a Data Protection Officer (DPO), Information Governance lead and, for clinical use, a Clinical Safety Officer.

## 1. Limitations that matter for ethics

Full detail is in `docs/model_card.md`. The ones that bear most on harm:

- **Moderate accuracy.** Test ROC-AUC 0.727, PR-AUC 0.323 (`reports/metrics/final_test.json`). At the operating point about two thirds of flagged appointments are not no-shows (precision 0.329), and recall was 0.506 on the test set against the 0.60 validation target. The score is a prompt for judgement, not a prediction to act on automatically.
- **Wrong population.** One region (Vitoria, Brazil), public clinics, April to June 2016, not NHS data. It may not transfer to any NHS setting, and has not been checked for drift over time (the drift tooling is demonstrated on simulated drift only).
- **Reminder-policy dependence.** `sms_received` and `lead_ge_3d` are entangled with lead time in the source clinic's reminder policy. They are not the effect of reminders.
- **Labels are attendance, not need.** A missed appointment can reflect cost, distance, work, caring duties, illness or a booking error. A high score can reflect structural barriers rather than choice.
- **Probabilities are only approximately calibrated** (under-predict by about 1.4 points on the test set). Recalibrate on local data before using absolute values.
- **Narrow audit.** Only age and gender were audited, one at a time.

## 2. Finding: the model under-flags older patients

Source: `docs/fairness.md` and `reports/metrics/fairness.json`, held-out test set (21,986 appointments), threshold fixed on a validation slice.

| Age band | Recall | Flagged | Observed no-show rate |
|---|---|---|---|
| 18-34 | 0.72 | 45.4% | 22.6% |
| 35-49 | 0.50 | 29.1% | 18.5% |
| 50-64 | 0.21 | 10.7% | 15.3% |
| 65+ | 0.13 | 6.3% | 14.2% |

Recall for 65+ (0.13, interval 0.10 to 0.16) and 18-34 (0.72, 0.69 to 0.75) do not overlap, so this is not sampling noise. Precision is similar across groups (0.29 to 0.36) and calibration gaps are small, so a flag is about as reliable for an older patient; the problem is that most older patients' no-shows are never flagged. If staff act only on flags, **older patients would receive less reminder and outreach support than younger ones**, the reverse of the intended supportive use. Age is a protected characteristic under the Equality Act 2010, so a deployment that allocated support this way would need an equality impact assessment and attention to the public sector equality duty where it applies.

**No mitigation has been applied.** Ideas (per-group thresholds, allocating outreach within each age band, better features for older patients, subgroup monitoring) are listed in `docs/fairness.md`; each needs clinical and ethics review, and using age to set thresholds is a policy decision. Until then, the flag must not be the sole trigger for outreach. Two likely contributors are noted there as untested: a lower observed no-show rate for older patients and weaker ranking (ROC-AUC 0.667 for 65+).

Neighbourhood is also an input and may proxy for socio-economic status; this has not been audited.

## 3. UK GDPR notes

For a real deployment using patient data. Check current ICO guidance, which changes.

| Topic | What it means here | Status in this repo |
|---|---|---|
| Lawful basis and special category data | Appointment and health-related data are likely special category data, so both an Article 6 lawful basis and an Article 9 condition are needed. Which applies (for example public task for a public body) is a decision for the controller and its DPO | Not applicable: public dataset |
| Controller and processor roles | Who decides purposes and means, and what contracts are needed with any hosting or software supplier | Not assessed |
| Purpose limitation | Use only to target reminders and support for attendance, not for sanctions, access decisions or unrelated analytics | Stated in the model card as intended and prohibited use |
| Data minimisation | Collect and keep only what the purpose needs (section 4) | Partly implemented |
| Transparency | Patients should be told that attendance risk scores are used, via privacy notices | Not applicable |
| Accuracy | Prior-history inputs must be correct and only use earlier appointments; scores are approximate | The API cannot verify history, so the caller must |
| Storage limitation | Retention period for prediction logs | Not set; the log has no retention rule |
| Security | Access control, encryption, audit trail, secure hosting | Only basics (non-root containers, no secrets in the repo); no authentication on the API or UI |
| Automated decisions (Article 22) | A score that only informs a person's decision is different from a solely automated decision with significant effects. The human review must be real, not a rubber stamp, and staff must be able to ignore the score | Design intent: flags are prompts; the UI shows drivers and a permanent banner |
| Individual rights | Access, objection and so on apply to scores about identifiable people if they are stored | Not applicable; no identifiers are stored |
| Common-law confidentiality, Caldicott principles, National Data Opt-out | Relevant to using patient data beyond direct care | Not assessed |

## 4. Data minimisation as built

- The API accepts raw appointment facts only and **rejects unknown fields**, so names, NHS numbers and appointment IDs cannot be submitted or logged (`src/noshow/api/schemas.py`).
- The prediction log (`logs/predictions.jsonl`, gitignored) holds a timestamp, endpoint, model version, the 17 model inputs, the score and the flag. It holds no direct identifiers.
- **Quasi-identifiers remain**: exact age, neighbourhood and weekday can single out a person in a small population, and a log of them is sensitive. Reducing risk would mean using age bands instead of exact age, coarsening or dropping neighbourhood (which also helps the equity concern above), a retention limit, restricted access and no copying of logs.
- The UI sends the form to the API and the guidance panel stores no questions. Streamlit and Chroma telemetry choices: Chroma anonymised telemetry is switched off in code; Streamlit usage statistics are switched off in the container command. Browser-side behaviour has not been audited.
- The drift reference stores bin edges and proportions only, not rows.
- Raw data, processed data, models and the guidance index are gitignored.

## 5. DPIA notes (screening, not a DPIA)

A DPIA is required where processing is likely to result in high risk, and ICO guidance lists large-scale use of special category data and certain profiling or new technology as triggers. A risk-score system over patient appointment data would normally need one before go-live. Starting points for the assessment:

| Risk | Possible mitigations (none assessed here) |
|---|---|
| Systematic under-support of older patients (section 2) | Equality impact assessment, within-band outreach quotas, never use the flag as the sole trigger, subgroup monitoring |
| Scores used to penalise or deprioritise patients | Policy and training; the score must never affect access, priority or booking rights; audit how scores are used |
| Re-identification from logs | Coarsen inputs, retention limit, access control, no export |
| Over-reliance or automation bias | Show drivers and limits, allow override, record why staff acted or not |
| Model drift and a changed reminder policy | Drift monitoring, scheduled review, retraining on local data |
| Guidance panel giving a wrong or out-of-date answer | Cited sources only, extractive default, refusal rules, clear "illustrative corpus" label, review by clinical staff |
| Supplier and hosting risk (containers, Python packages, vector store) | Pinned dependencies, vulnerability scanning, supplier due diligence |

## 6. DSPT and clinical-safety awareness

- The NHS **Data Security and Protection Toolkit (DSPT)** is the annual self-assessment, built on the National Data Guardian's data security standards, that organisations with access to NHS patient data and systems complete. A real deployment would sit under the host organisation's DSPT, and any supplier would need to show alignment. This project has not been assessed against it.
- NHS health IT is also subject to clinical risk management standards (DCB0129 for manufacturers, DCB0160 for deploying organisations), which would call for a Clinical Safety Officer, a hazard log and a safety case.
- Software that informs clinical decisions can be regulated as a medical device. This tool is intended for appointment management and is explicitly not for diagnosis or triage, but whether a given use falls under the UK medical device rules is for the deployer to check against MHRA guidance.

## 7. The guidance (RAG) panel

- It retrieves from a small **illustrative** set of NICE pages and cites title and URL; it does not interpret guidance for an individual. It refuses diagnosis, dosing and patient-specific treatment requests, and says "Not found in the indexed guidance" rather than guessing.
- The guardrails are rules and a distance cutoff, not guarantees. On a 20-question author-written smoke test, the full pipeline refused 7 of 9 expected-refusal questions and answered three questions it should have refused or declined: two paraphrased dosing and patient-specific requests, and one near-topic question about guidance not in the corpus (`docs/rag.md`, `reports/metrics/rag_eval.json`). They have not been tested on real users.
- NICE's terms limit reuse and require approval for AI purposes; see `docs/rag.md`. No NICE text is stored in this repository.

## 8. What a real deployment would need first

1. A named controller, DPO review, a lawful basis and Article 9 condition, and a completed DPIA.
2. An equality impact assessment and a decision on the age gap, with subgroup monitoring in place.
3. Local validation and recalibration on the site's own data, and a review of the reminder policy assumption.
4. Authentication, role-based access, audit logging, encryption, retention rules, and DSPT-aligned hosting.
5. Clinical safety case and sign-off (DCB0129/DCB0160), and a medical-device status check.
6. Staff training: the score is a prompt for judgement, never a reason to reduce access or support.
7. Permission from NICE for any use of its content in the guidance panel, and a separate, access-controlled service for it.
