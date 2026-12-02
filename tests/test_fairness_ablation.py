"""Tests for the fairness audit and the ablation, on synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from noshow import ablation, fairness
from noshow.config import TARGET
from noshow.features.build import FEATURES
from noshow.models import gbm


def test_group_metrics_known_values():
    y = np.array([1, 1, 0, 0, 1, 0])
    flagged = np.array([True, False, True, False, True, False])
    cal = np.array([0.6, 0.5, 0.4, 0.2, 0.7, 0.1])
    m = fairness.group_metrics(y, flagged, cal)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["flag_rate"] == pytest.approx(0.5)
    assert m["calibration_gap"] == pytest.approx(cal.mean() - 0.5)
    assert 0 <= m["roc_auc"] <= 1


def test_group_metrics_single_class_has_no_auc_and_nan_recall():
    m = fairness.group_metrics(
        np.zeros(4, dtype=int), np.array([True] * 2 + [False] * 2), np.full(4, 0.2)
    )
    assert m["roc_auc"] is None and np.isnan(m["recall"])
    assert m["precision"] == 0.0


def test_bootstrap_is_seeded_and_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.3).astype(int)
    flagged = rng.random(500) < 0.4
    cal = np.full(500, 0.3)
    a = fairness.bootstrap_ci(y, flagged, cal, n_boot=200)
    assert a == fairness.bootstrap_ci(y, flagged, cal, n_boot=200)
    point = fairness.group_metrics(y, flagged, cal)
    lo, hi = a["recall"]
    assert lo <= point["recall"] <= hi


def test_audit_groups_and_gaps(synth):
    df = synth(n_days=10, per_day=80, seed=3)
    df["age"] = np.where(
        np.arange(len(df)) % 3 == 0, 70, np.where(np.arange(len(df)) % 3 == 1, 10, 30)
    )
    rng = np.random.default_rng(1)
    flagged = rng.random(len(df)) < 0.35
    cal = rng.uniform(0.05, 0.5, len(df))
    res = fairness.audit(df, flagged, cal)
    assert set(res["groups"]["age_group"]) == {"0-17", "18-64", "65+"}
    assert set(res["groups"]["gender"]) == {"F", "M"}
    assert sum(g["n"] for g in res["groups"]["gender"].values()) == len(df)
    gap = res["gaps"]["gender"]["recall"]
    vals = [g["recall"] for g in res["groups"]["gender"].values()]
    assert gap["spread"] == pytest.approx(max(vals) - min(vals))
    assert isinstance(gap["intervals_separate"], bool)


def test_clean_makes_strict_json():
    out = fairness._clean({"a": float("nan"), "b": [1.0, float("nan")]})
    assert json.dumps(out, allow_nan=False)


def test_ablation_variants_drop_features_and_full_matches_direct_fit(synth, fast_params):
    slices = {
        "train_core": synth(n_days=15, per_day=60, seed=0),
        "val_a": synth(n_days=6, per_day=60, seed=1),
        "val_b": synth(n_days=4, per_day=60, seed=2),
        "test": synth(n_days=6, per_day=60, seed=3),
    }
    res = ablation.run_ablation(slices, fast_params, "platt")
    assert set(res) == set(ablation.VARIANTS)
    assert "sms_received" not in res["without_both"]["features"]
    assert "lead_ge_3d" not in res["without_both"]["features"]
    assert res["full"]["features"] == FEATURES
    model, levels = gbm.fit_model(slices["train_core"], fast_params)
    direct = gbm.basic_metrics(
        slices["test"][TARGET].to_numpy(), gbm.score(model, slices["test"], levels)
    )
    assert res["full"]["test"]["roc_auc"] == pytest.approx(direct["roc_auc"])
    diff = res["without_sms_received"]["difference_vs_full"]["test"]["roc_auc"]
    assert diff == pytest.approx(
        res["without_sms_received"]["test"]["roc_auc"] - res["full"]["test"]["roc_auc"]
    )
    assert isinstance(pd.Series(res["full"]["test"]).sum(), float)


def test_report_tables_render_from_json(synth, fast_params, tmp_path):
    from noshow import report

    df = synth(n_days=10, per_day=80, seed=3)
    rng = np.random.default_rng(1)
    aud = fairness.audit(df, rng.random(len(df)) < 0.3, rng.uniform(0.05, 0.5, len(df)))
    table = report.fairness_table({"test": aud}, rows=[("gender", "F", "Female")])
    assert table.count("\n") == 3 and "| Female |" in table
    plain = report.fairness_table({"test": aud}, rows=[("gender", "M", "Male")], with_ci=False)
    assert "[" not in plain.splitlines()[-1]
    slices = {
        "train_core": synth(n_days=15, per_day=60, seed=0),
        "val_a": synth(n_days=6, per_day=60, seed=1),
        "val_b": synth(n_days=4, per_day=60, seed=2),
        "test": synth(n_days=6, per_day=60, seed=3),
    }
    res = {"variants": ablation.run_ablation(slices, fast_params, "platt")}
    out = report.ablation_table(res, "test")
    assert "Without both" in out and out.count("\n") == 6
    (tmp_path / "x.json").write_text(json.dumps({"a": 1}))
    assert report.load_metrics("x.json", tmp_path) == {"a": 1}


def test_final_eval_scores_and_logistic_reference(synth):
    from noshow import final_eval

    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    raw = np.clip(0.3 + 0.2 * (y - 0.3) + rng.normal(0, 0.1, 400), 0.01, 0.99)
    m = final_eval.evaluate_scores(y, raw, raw, float(np.quantile(raw, 0.7)))
    assert m["brier_calibrated"] == pytest.approx(m["brier_uncalibrated"])
    assert 0.2 < m["at_threshold"]["flag_rate"] < 0.4
    assert m["roc_auc"] > 0.5
    slices = {
        "train_core": synth(n_days=15, per_day=60, seed=0),
        "val_a": synth(n_days=6, per_day=60, seed=1),
        "val_b": synth(n_days=4, per_day=60, seed=2),
        "test": synth(n_days=6, per_day=60, seed=3),
    }
    ref = final_eval.logistic_reference(slices, "platt")
    assert ref["roc_auc"] > 0.6 and "threshold_from_val_a" in ref
