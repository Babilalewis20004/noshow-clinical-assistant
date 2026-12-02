"""Tests for the logistic regression baseline (synthetic data only)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from noshow.config import TARGET
from noshow.features.build import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from noshow.models.baseline import evaluate, save_metrics, train_and_evaluate


def _synthetic(n: int, seed: int, hoods=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in NUMERIC_FEATURES})
    df["age"] = rng.integers(0, 90, n)
    df["lead_time_days"] = rng.integers(0, 40, n)
    df["prior_no_show_rate"] = rng.random(n)
    df["gender"] = rng.choice(["F", "M"], n)
    df["age_band"] = rng.choice(["0-17", "18-34", "65+"], n)
    df["appointment_weekday"] = rng.choice(["Monday", "Friday"], n)
    df["neighbourhood"] = rng.choice(list(hoods), n)
    logit = -1.5 + 0.05 * df["lead_time_days"]  # signal: longer lead time -> more no-shows
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_baseline_learns_signal_and_handles_unseen_category():
    train = _synthetic(3000, 0)
    test = _synthetic(1000, 1, hoods=("A", "B", "Z"))  # "Z" unseen in train
    pipe, metrics = train_and_evaluate(train, test)
    assert metrics["test"]["roc_auc"] > 0.6
    assert pipe.named_steps["clf"].random_state == 42
    assert set(FEATURES) == set(metrics["features"])
    assert not set(CATEGORICAL_FEATURES) & set(NUMERIC_FEATURES)


def test_training_is_reproducible():
    train, test = _synthetic(2000, 0), _synthetic(500, 1)
    a = train_and_evaluate(train, test)[1]["test"]
    b = train_and_evaluate(train, test)[1]["test"]
    assert a == b


def test_evaluate_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    m = evaluate(y, p)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["at_threshold_0.5"]["n_flagged"] == 1
    assert m["at_threshold_0.5"]["precision"] == 1.0
    assert m["at_threshold_0.5"]["recall"] == 0.5
    assert m["at_top_20pct_flagged"]["n_flagged"] == 1  # ceil(0.2 * 4)
    assert m["base_rate"] == 0.5


def test_evaluate_handles_no_positive_predictions():
    m = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.1, 0.3]))
    assert m["at_threshold_0.5"]["precision"] == 0.0
    assert m["at_threshold_0.5"]["recall"] == 0.0


def test_save_metrics_schema(tmp_path):
    _, metrics = train_and_evaluate(_synthetic(1500, 0), _synthetic(400, 1))
    path = save_metrics(metrics, {"cutoff_date": "2016-05-20"}, tmp_path)
    data = json.loads(path.read_text())
    for key in ("model", "n_train", "n_test", "test", "split", "seed", "environment"):
        assert key in data
    for key in ("roc_auc", "pr_auc", "brier_uncalibrated", "at_top_20pct_flagged", "base_rate"):
        assert key in data["test"]
