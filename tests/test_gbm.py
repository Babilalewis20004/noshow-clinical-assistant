"""Tests for the LightGBM module, on small synthetic frames."""

from __future__ import annotations

import numpy as np
import pytest

from noshow.config import TARGET
from noshow.features.build import CATEGORICAL_FEATURES, FEATURES
from noshow.models import gbm


def test_day_forward_splits_whole_days_and_ordered(synth):
    df = synth()
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    folds = list(gbm.day_forward_splits(shuffled["appointment_day"], n_splits=4))
    assert len(folds) == 4
    day = shuffled["appointment_day"].to_numpy()
    for tr, va in folds:
        assert set(tr).isdisjoint(va)
        assert day[tr].max() < day[va].min()
        assert set(day[tr]).isdisjoint(set(day[va]))


def test_day_forward_splits_expand_and_too_few_days(synth):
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


def test_prepare_features_handles_unseen_levels(synth):
    df = synth()
    levels = gbm.category_levels(df)
    new = df.head(5).copy()
    new["neighbourhood"] = "NEW"
    X = gbm.prepare_features(new, levels)
    assert list(X.columns) == FEATURES
    assert X["neighbourhood"].isna().all()
    assert set(CATEGORICAL_FEATURES) <= set(X.select_dtypes("category").columns)


def test_fit_deterministic_and_learns_signal(synth, fast_params):
    train, val = synth(seed=0), synth(seed=1)
    m1, lv = gbm.fit_model(train, fast_params)
    m2, _ = gbm.fit_model(train, fast_params)
    p1, p2 = gbm.score(m1, val, lv), gbm.score(m2, val, lv)
    assert np.array_equal(p1, p2)
    assert gbm.basic_metrics(val[TARGET].to_numpy(), p1)["roc_auc"] > 0.7


def test_cross_validate_and_compare_use_only_given_frames(synth, fast_params):
    train, val = synth(seed=0), synth(seed=2)
    cv = gbm.cross_validate(train, fast_params, gbm.category_levels(train))
    assert len(cv["cv_pr_auc"]) == gbm.N_SPLITS
    out = gbm.compare_on_validation(train, val, fast_params)
    assert set(out) >= {"logistic_regression", "lightgbm"}
    assert 0 < out["lightgbm"]["brier_uncalibrated"] < 0.5


def test_comparison_table_renders_numbers():
    v = {
        "logistic_regression": {"roc_auc": 0.7, "pr_auc": 0.3, "brier_uncalibrated": 0.14},
        "lightgbm": {"roc_auc": 0.75, "pr_auc": 0.4, "brier_uncalibrated": 0.13},
    }
    t = gbm.comparison_table(v)
    assert "| LightGBM | 0.750 | 0.400 | 0.1300 |" in t
