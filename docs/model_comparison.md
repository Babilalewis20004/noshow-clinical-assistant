# Model comparison (validation slice val_a)

Both models fit on `train_core`, scored on `val_a`. Test set not used.
Brier is raw (uncalibrated); a constant base-rate predictor scores 0.1638.

| Model | ROC-AUC | PR-AUC | Brier (raw) |
|---|---|---|---|
| Logistic regression | 0.731 | 0.376 | 0.1460 |
| LightGBM | 0.748 | 0.388 | 0.1433 |

Chosen LightGBM params: `{"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 100, "min_child_samples": 200, "colsample_bytree": 0.8, "reg_lambda": 10.0}`. Full CV results in `reports/metrics/gbm.json`.
