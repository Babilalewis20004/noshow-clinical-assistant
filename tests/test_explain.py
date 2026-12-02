"""Tests for SHAP explanations on a tiny synthetic model."""

from __future__ import annotations

import numpy as np
import pytest

from noshow import explain
from noshow.config import TARGET
from noshow.features.build import FEATURES
from noshow.models import calibrate, gbm


@pytest.fixture
def setup(synth, fast_params):
    train = synth(n_days=20, per_day=60, seed=0)
    model, levels = gbm.fit_model(train, fast_params)
    raw = gbm.score(model, train, levels)
    cal = calibrate.make_calibrator("platt").fit(raw, train[TARGET].to_numpy())
    bundle = {
        "model": model,
        "levels": levels,
        "calibrator": cal,
        "calibrator_name": "platt",
        "threshold": 0.3,
        "features": list(FEATURES),
    }
    return bundle, train


def test_contributions_add_up_to_model_margin(setup):
    bundle, df = setup
    rows = df.head(25).reset_index(drop=True)
    values, base = explain.shap_matrix(bundle, rows)
    X = gbm.prepare_features(rows, bundle["levels"], bundle["features"])
    margin = bundle["model"].predict(X, raw_score=True)
    assert np.allclose(base + values.sum(axis=1), margin, atol=1e-5)


def test_top_drivers_sorted_and_sized(setup):
    bundle, df = setup
    out = explain.top_drivers(bundle, df.head(1), n=4)
    assert len(out) == 4
    mags = [abs(d["contribution"]) for d in out]
    assert mags == sorted(mags, reverse=True)
    assert all(d["feature"] in FEATURES for d in out)
    assert all(d["direction"] in {"increases risk", "decreases risk"} for d in out)
    assert (out[0]["contribution"] > 0) == (out[0]["direction"] == "increases risk")


def test_top_drivers_accepts_dict_series_and_unseen_category(setup):
    bundle, df = setup
    row = df.iloc[0]
    a = explain.top_drivers(bundle, row, n=3)
    b = explain.top_drivers(bundle, row.to_dict(), n=3)
    assert a == b
    new = row.to_dict() | {"neighbourhood": "NEW PLACE"}
    assert len(explain.top_drivers(bundle, new, n=3)) == 3


def test_top_drivers_validates_input(setup):
    bundle, df = setup
    with pytest.raises(ValueError, match="exactly one"):
        explain.top_drivers(bundle, df.head(2))
    with pytest.raises(ValueError, match="at least 1"):
        explain.top_drivers(bundle, df.head(1), n=0)
    with pytest.raises(ValueError, match="Missing"):
        explain.top_drivers(bundle, df.head(1).drop(columns=["age"]))


def test_signal_feature_ranks_first_globally(setup):
    bundle, df = setup
    values, _ = explain.shap_matrix(bundle, df.head(300).reset_index(drop=True))
    imp = explain.global_importance(values, bundle["features"])
    assert imp[0]["feature"] == "lead_time_days"  # the synthetic label depends on it


def test_summary_plot_written(setup, tmp_path):
    bundle, df = setup
    out = explain.plot_global_summary(
        bundle, df.head(200).reset_index(drop=True), tmp_path / "s.png"
    )
    assert out.exists() and out.stat().st_size > 0
