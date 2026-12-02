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
| `sms_received` | Reminder SMS sent | **Caveat** (see below) |
| `prior_appointments` | Earlier appointments of the same patient whose appointment date is strictly before this row's scheduled date | Yes |
| `prior_no_shows` | Of those, how many were missed | Yes |
| `prior_no_show_rate` | `prior_no_shows / prior_appointments`, 0.0 when no history | Yes |
| `has_prior_history` | 1 if `prior_appointments` > 0 (distinguishes "no history" from "0% rate") | Yes |

`patient_id`, `appointment_id`, `scheduled_day` and `appointment_day` are kept in the table for splitting and auditing but are never model inputs.

## Leakage rules and checks

1. **History cutoff.** A past appointment contributes only if its appointment date is strictly before the current row's scheduled date. That is the moment its outcome is known. Same-day or later appointments are excluded, as is the row itself.
2. **Tests** (`tests/test_features.py`): first-ever appointments get zero history; flipping the label of a patient's *later* appointment leaves earlier rows' features unchanged; features are identical under row shuffling; patients do not leak into each other; an outcome is not counted until its appointment date has passed.
3. **Split.** History is computed on the full cleaned table *before* splitting. This is safe because it only looks backwards, so test rows may use train-period outcomes (as a deployed system would) and train rows never see test-period outcomes.

## Open caveat: `sms_received`

SMS reminders are sent in the days before an appointment. If predictions are made at booking time, this flag is not yet known, and appointments with lead time 0 never receive one. It is kept for now because the project README lists it as a driver; whether to keep it depends on when predictions would be made in practice. Review before Sprint 2.
