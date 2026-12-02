"""Tests for calibration, on synthetic scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from noshow.config import TARGET
from noshow.models import calibrate as cal
from noshow.models import gbm


def miscalibrated(n: int = 6000, seed: int = 0):
    """Scores that are systematically too confident: true p = 0.5 * score."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.9, n)
    y = (rng.random(n) < 0.5 * p).astype(int)
    return p, y


@pytest.mark.parametrize("name", ["platt", "isotonic"])
def test_calibrators_reduce_brier_and_are_monotone(name):
    p, y = miscalibrated()
    c = cal.make_calibrator(name).fit(p, y)
    q = c.predict(p)
    assert cal.calibration_metrics(y, q)["brier"] < cal.calibration_metrics(y, p)["brier"]
    grid = np.linspace(0.05, 0.9, 50)
    assert np.all(np.diff(c.predict(grid)) >= -1e-12)
    assert q.min() >= 0 and q.max() <= 1


def test_ece_zero_for_perfect_and_positive_for_bad():
    y = np.array([0, 1] * 50)
    assert cal.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert cal.expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_choose_winner_tie_goes_to_platt():
    assert (
        cal.choose_winner({"platt": {"brier": 0.1000}, "isotonic": {"brier": 0.09995}}) == "platt"
    )
    assert cal.choose_winner({"platt": {"brier": 0.11}, "isotonic": {"brier": 0.10}}) == "isotonic"
    assert cal.choose_winner({"platt": {"brier": 0.10}, "isotonic": {"brier": 0.11}}) == "platt"


def test_make_calibrator_rejects_unknown():
    with pytest.raises(ValueError):
        cal.make_calibrator("beta")


def test_reliability_plot_written(tmp_path):
    p, y = miscalibrated(800)
    out = cal.plot_reliability([{"title": "t", "y": y, "scores": {"raw": p}}], tmp_path / "r.png")
    assert out.exists() and out.stat().st_size > 0


def test_run_comparison_uses_later_day_for_holdout_and_does_not_leak(synth, fast_params):
    train = synth(n_days=12, per_day=60, seed=0)
    later = synth(n_days=12, per_day=60, seed=1)
    later["appointment_day"] = later["appointment_day"] + pd.Timedelta(days=30)
    val_a, val_b = later.iloc[:360], later.iloc[360:]
    model, levels = gbm.fit_model(train, fast_params)
    res = cal.run_comparison(
        model, levels, val_a.reset_index(drop=True), val_b.reset_index(drop=True)
    )
    assert res["winner"] in {"platt", "isotonic"}
    assert res["comparison_fit"]["n_fit"] + res["comparison_fit"]["n_held_out"] == len(val_b)
    assert res["n_final_fit"] == len(val_b)
    assert set(res["held_out"]) == {"raw", "isotonic", "platt"}
    assert TARGET in val_b.columns
