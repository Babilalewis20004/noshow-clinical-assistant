# Fairness analysis and feature ablation

Decision support only. Numbers below are copied from `reports/metrics/fairness.json` and `reports/metrics/ablation.json` (rendered by `python -m noshow.report`), not typed by hand.

## Setup

- Frozen model (`models/noshow_model.meta.json`): LightGBM fitted on `train_core`, Platt calibrator fitted on `val_b`, operating threshold chosen on `val_a` as the highest raw-score cut with recall >= 0.60. See `docs/pr_curve.png` and `reports/metrics/threshold.json`.
- The audit is **reporting only** on the held-out test set (2016-06-02 to 2016-06-08, 21,986 appointments). Nothing was tuned on it. The same audit on `val_a` is in `fairness.json` for comparison (the threshold was chosen there, so it is optimistic).
- Flagged = raw score >= threshold. **Recall** = share of real no-shows that were flagged. **Precision** = share of flagged appointments that were real no-shows. **Calibration gap** = mean calibrated probability minus observed no-show rate in the group (negative = the model under-predicts risk).
- Brackets are seeded bootstrap 95% intervals (500 resamples). A gap is only called real here when the intervals of the extreme groups do not overlap.

## Results on the test set

| Group | n | No-show rate | Flagged | Recall | Precision | Calibration gap |
|---|---|---|---|---|---|---|
| Age 0-17 | 5,435 | 20.1% | 40.7% | 0.64 [0.61, 0.67] | 0.32 [0.30, 0.34] | -0.009 [-0.019, 0.001] |
| Age 18-64 | 13,523 | 18.8% | 28.5% | 0.51 [0.49, 0.53] | 0.34 [0.32, 0.35] | -0.017 [-0.023, -0.011] |
| Age 65+ | 3,028 | 14.2% | 6.3% | 0.13 [0.10, 0.16] | 0.29 [0.23, 0.35] | -0.010 [-0.021, 0.001] |
| Female | 14,410 | 18.3% | 28.4% | 0.50 [0.49, 0.52] | 0.33 [0.31, 0.34] | -0.013 [-0.018, -0.006] |
| Male | 7,576 | 18.8% | 28.6% | 0.51 [0.49, 0.54] | 0.34 [0.32, 0.35] | -0.017 [-0.024, -0.009] |

Overall on the test set: recall 0.506, precision 0.329, 28.4% of appointments flagged, mean calibrated prediction 17.1% against an observed rate of 18.5%.

Finer age bands:

| Group | n | No-show rate | Flagged | Recall | Precision | Calibration gap |
|---|---|---|---|---|---|---|
| Age 0-17 | 5,435 | 20.1% | 40.7% | 0.64 [0.61, 0.67] | 0.32 [0.30, 0.34] | -0.009 [-0.019, 0.001] |
| Age 18-34 | 4,647 | 22.6% | 45.4% | 0.72 [0.69, 0.75] | 0.36 [0.34, 0.38] | -0.028 [-0.039, -0.017] |
| Age 35-49 | 4,315 | 18.5% | 29.1% | 0.50 [0.47, 0.54] | 0.32 [0.29, 0.34] | -0.014 [-0.026, -0.002] |
| Age 50-64 | 4,561 | 15.3% | 10.7% | 0.21 [0.18, 0.24] | 0.30 [0.26, 0.34] | -0.009 [-0.019, 0.000] |
| Age 65+ | 3,028 | 14.2% | 6.3% | 0.13 [0.10, 0.16] | 0.29 [0.23, 0.35] | -0.010 [-0.021, 0.001] |

## Findings

1. **Large age gap in recall (a bad result).** At the shared threshold the model catches 72% of no-shows among 18-34 year olds but only 21% among 50-64 and 13% among those 65+. The intervals do not overlap, so this is not noise. Only 6.3% of patients aged 65+ are flagged, against 45% of those aged 18-34. In practice, older patients who will miss their appointment are mostly not picked up, so they would receive fewer reminders and less outreach than younger patients. This is the opposite of the intended use (supportive outreach) if staff rely on the flags alone.
2. **Likely contributors (not tested here).** Older patients have a lower observed no-show rate (14.2% vs 22.6% for 18-34), so one global cut flags fewer of them. The score also separates less well for them (ROC-AUC 0.667 for 65+ vs 0.73 for 18-34 in `fairness.json`), so the model has less to work with for exactly the group it under-flags. I have not run an experiment that separates these two effects.
3. **Precision is similar across groups** (0.29 to 0.36, intervals overlap between age groups). A flag is about as likely to be right for an older patient as for a younger one; the issue is how many of the older patients' no-shows are flagged at all.
4. **Calibration gaps are small but one-sided.** Every group is slightly under-predicted (about 1 to 3 percentage points). The largest is ages 18-34 (-0.028, interval excludes zero). The between-group differences in calibration gap are small (at most 0.02 across the fine age bands) and their intervals largely overlap. The overall under-prediction (17.1% predicted vs 18.5% observed) is a property of the calibrator (see the calibration note in the model card), not of one group.
5. **Gender: no meaningful gap.** Recall 0.505 vs 0.509, precision 0.326 vs 0.335, calibration gap -0.013 vs -0.017, all with overlapping intervals.
6. **The threshold does not transfer perfectly in time.** Recall at the chosen threshold was 0.600 on `val_a` but 0.506 on the test set, and the flag rate fell from 34.1% to 28.4%. The no-show base rate also fell from 20.6% (`val_a`) to 18.5% (test). I did not investigate the cause. Treat 0.6 as a validation target, not a guarantee.

## Mitigation ideas (not applied)

None of these has been implemented or evaluated; each needs clinical and ethics review before use.

- **Per-group or equal-recall thresholds**, e.g. a lower cut for 50+ so recall is closer across age bands. This raises the flag rate for older patients and lowers their precision, and using age to set thresholds is a policy decision for the clinic.
- **Review the workload rule.** Allocating outreach by top-k% flagged overall will keep favouring young patients; allocating k% within each age band would remove the gap by construction.
- **Better signal for older patients**: features that may matter for them (transport, mobility, carer involvement, appointment type) are not in this dataset.
- **Subgroup-aware monitoring** in Sprint 3's drift reporting: track recall and flag rate by age band on live data.
- **Retrain on more data** from the target site; this dataset covers one region and about six weeks.

## Limits of this analysis

- One region and a seven-day test window; subgroup sizes are modest (65+ has 3,028 rows and about 430 no-shows).
- Only age and gender were audited, one at a time. Intersections (e.g. older men in one neighbourhood) and other attributes such as neighbourhood or welfare enrolment were not examined.
- Gender is the binary field in the source data.
- Calibration gaps are group averages; they do not show whether individual predictions are reliable.

## Ablation: `sms_received` and `lead_ge_3d`

Same tuned hyper-parameters, no new search. Each variant refits on `train_core`, takes its own recall-0.60 threshold on `val_a` and fits its own Platt calibrator on `val_b`. Brackets show the difference from the full model. Test-set numbers:

| Variant | ROC-AUC | PR-AUC | Brier (raw) | Brier (cal.) | Recall @ thr. | Precision @ thr. | Flagged |
|---|---|---|---|---|---|---|---|
| Full model | 0.727 | 0.323 | 0.1370 | 0.1370 | 0.506 | 0.329 | 0.284 |
| Without `sms_received` | 0.729 (+0.002) | 0.326 (+0.003) | 0.1370 (-0.0000) | 0.1365 (-0.0004) | 0.529 (+0.022) | 0.328 (-0.001) | 0.298 (+0.014) |
| Without `lead_ge_3d` | 0.726 (-0.001) | 0.322 (-0.001) | 0.1372 (+0.0002) | 0.1371 (+0.0002) | 0.518 (+0.011) | 0.327 (-0.002) | 0.293 (+0.009) |
| Without both | 0.729 (+0.002) | 0.326 (+0.004) | 0.1369 (-0.0001) | 0.1365 (-0.0004) | 0.528 (+0.021) | 0.331 (+0.001) | 0.295 (+0.011) |

Validation (`val_a`) numbers are in `ablation.json`; the differences there are also within about 0.007 PR-AUC and 0.001 ROC-AUC.

Reading:

- **Removing either feature, or both, does not hurt predictive performance.** All differences are under 0.004 in ROC-AUC/PR-AUC and under 0.0005 in Brier, and the signs are mixed between validation and test. With one seed and a seven-day test window, I would not call any of them real.
- **This is consistent with the confounding described in `docs/features.md`**: `lead_time_days` already carries the reminder policy (SMS only at 3+ days), so `sms_received` and `lead_ge_3d` add little once lead time is in the model. The ablation does not say what reminders do.
- The recall-at-threshold differences (up to +0.022) mostly come from the without-variant flagging more appointments at its own threshold (flag rate +0.9 to +1.4 points), which is the threshold shift noted above, not better ranking.
- **Decision for the project owner**: the features are kept in the primary model as decided in `docs/features.md`. The ablation shows that dropping `sms_received` would cost nothing measurable and would remove the need to define the prediction point as "after reminder scheduling" for that feature. `lead_time_days` would still make the model depend on this clinic's booking pattern, so the policy-dependence caveat would remain.
