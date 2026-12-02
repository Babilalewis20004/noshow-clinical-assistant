"""Tests for threshold selection."""

from __future__ import annotations

import numpy as np
import pytest

from noshow.models import threshold as th


def toy():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.75, 0.7, 0.4, 0.35, 0.3, 0.2, 0.1, 0.05])
    return y, p


def test_flag_stats_values():
    y, p = toy()
    s = th.flag_stats(y, p, 0.7)
    assert s["n_flagged"] == 4
    assert s["precision"] == pytest.approx(0.75)
    assert s["recall"] == pytest.approx(0.75)
    assert s["flag_rate"] == pytest.approx(0.4)


def test_threshold_for_recall_is_highest_that_meets_target():
    y, p = toy()
    t = th.threshold_for_recall(y, p, 0.75)
    assert t == pytest.approx(0.7)
    assert th.flag_stats(y, p, t)["recall"] >= 0.75
    higher = p[p > t].min()
    assert th.flag_stats(y, p, higher)["recall"] < 0.75


def test_threshold_for_recall_ties_flagged_together():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.5, 0.5, 0.5, 0.1])
    t = th.threshold_for_recall(y, p, 0.5)
    assert th.flag_stats(y, p, t)["n_flagged"] == 3


def test_threshold_for_recall_validates_input():
    y, p = toy()
    with pytest.raises(ValueError):
        th.threshold_for_recall(y, p, 0)
    with pytest.raises(ValueError):
        th.threshold_for_recall(np.zeros(3, dtype=int), np.array([0.1, 0.2, 0.3]), 0.5)


def test_top_fraction_flags_about_that_share():
    _, p = toy()
    t = th.threshold_for_top_fraction(p, 0.3)
    assert (p >= t).sum() == 3


def test_operating_table_and_plot(tmp_path):
    y, p = toy()
    tab = th.operating_table(y, p)
    assert len(tab["by_recall_target"]) == 3 and len(tab["by_top_fraction"]) == 3
    recalls = [r["recall"] for r in tab["by_recall_target"]]
    assert recalls == sorted(recalls)
    out = th.plot_pr_curve(y, p, th.flag_stats(y, p, 0.7), tmp_path / "pr.png")
    assert out.exists() and out.stat().st_size > 0
