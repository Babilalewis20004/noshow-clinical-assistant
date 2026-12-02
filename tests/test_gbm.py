"""Tests for the LightGBM module, on small synthetic frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from noshow.config import TARGET
from noshow.features.build import CATEGORICAL_FEATURES, FEATURES
from noshow.models import gbm

FAST = {
    "num_leaves": 7,
    "learning_rate": 0.1,
    "n_estimators": 20,
    "min_child_samples": 20,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
}


def synth(n_days: int = 20, per_day: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic feature table where lead time drives no-show."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2016-05-01", periods=n_days)
    n = n_days * per_day
    df = pd.DataFrame({"appointment_day": np.repeat(days.to_numpy(), per_day)})
    for c in FEATURES:
        df[c] = rng.integers(0, 2, n)
    df["lead_time_days"] = rng.integers(0, 30, n)
    df["age"] = rng.integers(0, 90, n)
    df["gender"] = rng.choice(["F", "M"], n)
    df["age_band"] = rng.choice(["0-17", "18-34", "65+"], n)
    df["appointment_weekday"] = rng.choice(["Monday", "Tuesday"], n)
    df["neighbourhood"] = rng.choice(["A", "B", "C"], n)
    p = 0.1 + 0.6 * (df["lead_time_days"] > 15)
    df[TARGET] = (rng.random(n) < p).astype(int)
    return df


def test_day_forward_splits_whole_days_and_ordered():
    df = synth()
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    folds = list(gbm.day_forward_splits(shuffled["appointment_day"], n_splits=4))
    assert len(folds) == 4
    day = shuffled["appointment_day"].to_numpy()
    for tr, va in folds:
        assert set(tr).isdisjoint(va)
        assert day[tr].max() < day[va].min()
        assert set(day[tr]).isdisjoint(set(day[va]))


def test_day_forward_splits_expand_and_too_few_days():
    df = synth()
    sizes = [len(tr) for tr, _ in gbm.day_forward_splits(df["appointment_day"])]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
    with pytest.raises(ValueError):
        list(gbm.day_forward_splits(df["appointment_day"].iloc[:80], n_splits=4))


def test_sample_configs_seeded_distinct_in_space():
    a = gbm.sample_configs(8)
    assert a == gbm.sample_configs(8)
    assert len({tuple(c.values()) for c in a}) == 8
    for c in a:
        for k, v in c.items():
            assert v in gbm.SEARCH_SPACE[k]


def test_prepare_features_handles_unseen_levels():
    df = synth()
    levels = gbm.category_levels(df)
    new = df.head(5).copy()
    new["neighbourhood"] = "NEW"
    X = gbm.prepare_features(new, levels)
    assert list(X.columns) == FEATURES
    assert X["neighbourhood"].isna().all()
    assert set(CATEGORICAL_FEATURES) <= set(X.select_dtypes("category").columns)


def test_fit_deterministic_and_learns_signal():
    train, val = synth(seed=0), synth(seed=1)
    m1, lv = gbm.fit_model(train, FAST)
    m2, _ = gbm.fit_model(train, FAST)
    p1, p2 = gbm.score(m1, val, lv), gbm.score(m2, val, lv)
    assert np.array_equal(p1, p2)
    assert gbm.basic_metrics(val[TARGET].to_numpy(), p1)["roc_auc"] > 0.7


def test_cross_validate_and_compare_use_only_given_frames():
    train, val = synth(seed=0), synth(seed=2)
    cv = gbm.cross_validate(train, FAST, gbm.category_levels(train))
    assert len(cv["cv_pr_auc"]) == gbm.N_SPLITS
    out = gbm.compare_on_validation(train, val, FAST)
    assert set(out) >= {"logistic_regression", "lightgbm"}
    assert 0 < out["lightgbm"]["brier_uncalibrated"] < 0.5


def test_comparison_table_renders_numbers():
    v = {
        "logistic_regression": {"roc_auc": 0.7, "pr_auc": 0.3, "brier_uncalibrated": 0.14},
        "lightgbm": {"roc_auc": 0.75, "pr_auc": 0.4, "brier_uncalibrated": 0.13},
    }
    t = gbm.comparison_table(v)
    assert "| LightGBM | 0.750 | 0.400 | 0.1300 |" in t
