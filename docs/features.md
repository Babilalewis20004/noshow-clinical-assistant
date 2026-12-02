# Features and leakage checks

Built by `noshow.features.build.build_features` from the cleaned table. Target `no_show`: 1 = missed, 0 = attended.

| Feature | Definition | Known at prediction time? |
|---|---|---|
| `age` | Age in years (valid range 0-115) | Yes |
| `age_band` | 0-17, 18-34, 35-49, 50-64, 65+ | Yes |
| `gender` | F / M | Yes |
| `neighbourhood` | Neighbourhood name (high cardinality, one-hot) | Yes |
| `lead_time_days` | Appointment date minus scheduling date, whole days (>= 0) | Yes |
| `appointment_weekday` | Day name of the appointment | Yes |
| `scholarship` | Enrolled in the Bolsa Familia welfare programme | Yes |
| `hypertension`, `diabetes`, `alcoholism` | Condition flags | Yes |
| `has_handicap` | Source `Handcap` > 0 (source has levels 0-4; collapsed to a flag) | Yes |
| `lead_ge_3d` | 1 if `lead_time_days` >= 3, else 0. Separates "no reminder because the visit is imminent" from "no reminder although one was possible" | Yes |
| `sms_received` | Reminder SMS sent | Yes, given the prediction point defined below |
| `prior_appointments` | Earlier appointments of the same patient whose appointment date is strictly before this row's scheduled date | Yes |
| `prior_no_shows` | Of those, how many were missed | Yes |
| `prior_no_show_rate` | `prior_no_shows / prior_appointments`, 0.0 when no history | Yes |
| `has_prior_history` | 1 if `prior_appointments` > 0 (distinguishes "no history" from "0% rate") | Yes |

`patient_id`, `appointment_id`, `scheduled_day` and `appointment_day` are kept in the table for splitting and auditing but are never model inputs.

## Leakage rules and checks

1. **History cutoff.** A past appointment contributes only if its appointment date is strictly before the current row's scheduled date. That is the moment its outcome is known. Same-day or later appointments are excluded, as is the row itself.
2. **Tests** (`tests/test_features.py`): first-ever appointments get zero history; flipping the label of a patient's *later* appointment leaves earlier rows' features unchanged; features are identical under row shuffling; patients do not leak into each other; an outcome is not counted until its appointment date has passed.
3. **Split.** History is computed on the full cleaned table *before* splitting. This is safe because it only looks backwards, so test rows may use train-period outcomes (as a deployed system would) and train rows never see test-period outcomes.

## `sms_received`: how to read it

**Decision:** `sms_received` stays in the primary model, together with `lead_ge_3d`.

**Prediction point.** Predictions are assumed to be made *after reminder scheduling*, i.e. once it is known whether a reminder was or will be sent for the appointment. At the moment of booking this flag would not be known, so the model is not intended for booking-time scoring.

**What the data shows** (computed on the 110,521 cleaned rows; EDA notebook `notebooks/01_eda.ipynb`, no-show rate by SMS):

- SMS is never sent for short-notice appointments: **0% of rows with lead time of 0-2 days have `sms_received = 1`**, versus **59.1% of rows with lead time of 3 or more days**. Every `sms_received = 1` row has lead time >= 3.
- So `sms_received = 0` mostly means a short lead time: **67.3% of `sms_received = 0` rows have lead time <= 2 days**.
- Short lead times have very low no-show rates (same-day appointments: 4.7%; all rows with lead <= 2 days: 8.9%).
- Raw association: no-show rate is **27.6% with SMS vs 16.7% without**. This is the *opposite* of what a reminder is meant to do, and it is a **confounding artefact** of the lead-time pattern above.
- Within lead time >= 3 days only, the descriptive gap reverses: 27.6% with SMS vs 32.7% without. This is still **not an estimate of the effect of reminders**: who receives a reminder inside that group may depend on clinic policy or patient characteristics we cannot see.

**Do not read `sms_received` causally.** Neither the raw gap nor the within-group gap says what a reminder does. Model coefficients and SHAP values for `sms_received` describe how the feature is associated with no-shows *given the other features and this clinic's reminder policy*; they must not be presented as "SMS reminders increase/decrease no-shows". Estimating the effect of reminders would need a randomised or quasi-experimental design.

**Policy dependence.** The feature's meaning is tied to this dataset's reminder rule (SMS only at 3+ days lead time). If a deployment site sent reminders on a different schedule, the learned relationship would not transfer and the model would need review and retraining.
