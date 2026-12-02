# Monitoring: prediction log and drift report

Decision support only. This page describes input monitoring; it does not measure model accuracy (no outcomes are collected here).

## Prediction log

`/predict` and `/explain` append one JSON line to `logs/predictions.jsonl` (`NOSHOW_LOG_PATH` overrides; gitignored, mounted as `./logs` in Docker): UTC timestamp, endpoint, model version, the 17 model inputs, raw score, calibrated probability and flag. The API rejects unknown fields, so names and patient or appointment IDs cannot be submitted or logged. Exact age, neighbourhood and weekday can still be quasi-identifiers in small populations, so treat the file as sensitive and apply retention limits in any real deployment. A failed log write is reported to stderr and never fails the prediction.

## Drift report (PSI)

PSI compares the distribution of each logged input with the `train_core` distribution (`reports/metrics/drift_reference.json`: bin edges and proportions only, no rows). Numeric features with more than 12 distinct values use 10 training-quantile bins; the rest are categories, with unseen values in an "other" bin. Reading guide: PSI < 0.1 stable, 0.1 to 0.25 moderate, above 0.25 major. That is a common convention, not a statistical or clinical test, and PSI is unstable for sparse bins.

```bash
python -m noshow.monitoring.reference    # once: needs data/processed (python -m noshow.split)
python -m noshow.monitoring.report       # reads logs/predictions.jsonl
```

Outputs `reports/drift/drift_report.{json,html}`. With fewer than 200 logged rows no PSI is reported (too noisy). Exit code is 1 if any PSI reaches `--fail-above` (default 0.25), so a scheduler can alert.

Scheduling examples (not enabled by this repo):

```cron
0 6 * * 1  cd /path/to/noshow-clinical-assistant && .venv/bin/python -m noshow.monitoring.report
```

Windows Task Scheduler: weekly task running `.venv\Scripts\python.exe -m noshow.monitoring.report` in the repo folder.

## Simulated drift demo (NOT real drift)

The Kaggle data spans only about six weeks (April to June 2016), so there is no genuine drift to show. `python -m noshow.monitoring.simulate` takes a seeded sample of 2,000 `val_a` rows, **artificially adds 7 days to every lead time**, and runs the same report. Output `reports/drift/simulated_drift_report.{json,html}` carries `"simulated": true` and a banner saying so. It demonstrates the tooling only and says nothing about the model in use.

Caveat visible in that file: `control_unshifted_max_psi` is the largest PSI of the *unshifted* `val_a` sample against `train_core`. It is high because the 11-day `val_a` window has a different weekday mix from the 3-week training window (it contains no Thursday rows), so `appointment_weekday` shows a large PSI from calendar composition alone. Short windows make weekday PSI unreliable; compare over at least a few full weeks.
