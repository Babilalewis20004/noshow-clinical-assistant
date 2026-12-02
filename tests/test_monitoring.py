"""Tests for PSI, the drift report and the simulated demo (synthetic data only)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from noshow.api.prediction_log import PredictionLogger
from noshow.monitoring import psi, report, simulate


def _frame(n=2000, seed=0, lead_shift=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "lead_time_days": rng.integers(0, 40, n) + lead_shift,
            "gender": rng.choice(["F", "M"], n, p=[0.6, 0.4]),
            "sms_received": rng.integers(0, 2, n),
            "age": rng.integers(0, 90, n),
        }
    )


FEATS = ["lead_time_days", "gender", "sms_received", "age"]


def test_psi_zero_for_identical_proportions():
    p = np.array([0.2, 0.3, 0.5])
    assert psi.psi_from_proportions(p, p) == pytest.approx(0.0)


def test_psi_grows_with_shift():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    small = psi.psi_from_proportions(p, np.array([0.28, 0.24, 0.24, 0.24]))
    big = psi.psi_from_proportions(p, np.array([0.7, 0.1, 0.1, 0.1]))
    assert 0 <= small < psi.MODERATE < psi.MAJOR < big


def test_interpret_labels():
    assert [psi.interpret(v) for v in (0.0, 0.15, 0.5)] == [
        "stable",
        "moderate shift",
        "major shift",
    ]


def test_profile_kinds_and_proportions_sum_to_one():
    ref = psi.build_reference(_frame(), FEATS)
    f = ref["features"]
    assert f["lead_time_days"]["kind"] == "numeric" and f["age"]["kind"] == "numeric"
    assert f["gender"]["kind"] == "categorical" and f["sms_received"]["kind"] == "categorical"
    for p in f.values():
        assert sum(p["proportions"]) == pytest.approx(1.0)


def test_same_distribution_is_stable_and_shift_is_detected():
    ref = psi.build_reference(_frame(seed=0), FEATS)
    same = report.build_report(_frame(seed=1), ref)
    assert same["status"] == "ok" and same["max_psi"] < psi.MODERATE
    shifted = report.build_report(_frame(seed=1, lead_shift=15), ref)
    assert shifted["features"][0]["feature"] == "lead_time_days"
    assert shifted["features"][0]["reading"] == "major shift"


def test_unseen_category_goes_to_other_bin():
    ref = psi.build_reference(_frame(), FEATS)
    cur = _frame(seed=1)
    cur["gender"] = "X"
    assert psi.feature_psi(ref["features"]["gender"], cur["gender"]) > psi.MAJOR


def test_insufficient_rows_reports_no_psi():
    ref = psi.build_reference(_frame(), FEATS)
    r = report.build_report(_frame(n=50), ref, min_rows=200)
    assert r["status"] == "insufficient_data" and r["max_psi"] is None and r["features"] == []
    assert "No PSI reported" in report.to_html(r)


def test_simulated_report_is_labelled_in_json_and_html(tmp_path):
    ref = psi.build_reference(_frame(), FEATS)
    r = report.build_report(_frame(seed=1, lead_shift=15), ref, simulated=True)
    assert r["simulated"] is True
    jp, hp = report.write_report(r, tmp_path, "sim")
    assert json.loads(jp.read_text())["simulated"] is True
    assert "SIMULATED DRIFT DEMO" in hp.read_text()
    real = report.build_report(_frame(seed=1), ref)
    assert real["simulated"] is False and "SIMULATED" not in report.to_html(real)


def test_shift_lead_times_keeps_flag_consistent():
    df = pd.DataFrame({"lead_time_days": [0, 1, 2], "lead_ge_3d": [0, 0, 0]})
    out = simulate.shift_lead_times(df, 2)
    assert out["lead_time_days"].tolist() == [2, 3, 4]
    assert out["lead_ge_3d"].tolist() == [0, 1, 1]
    assert df["lead_time_days"].tolist() == [0, 1, 2]  # input untouched


def test_cli_reads_log_and_sets_exit_code(tmp_path):
    ref_df = _frame(seed=0)
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(psi.build_reference(ref_df, FEATS)))
    log_path = tmp_path / "p.jsonl"
    lg = PredictionLogger(log_path)
    for row in _frame(n=300, seed=2, lead_shift=15).to_dict("records"):
        lg.log("/predict", "v", row, 0.5, 0.5, False)
    args = ["--log", str(log_path), "--reference", str(ref_path), "--out-dir", str(tmp_path)]
    assert report.main(args) == 1
    assert json.loads((tmp_path / "drift_report.json").read_text())["status"] == "ok"
    assert (tmp_path / "drift_report.html").exists()
    assert report.main([*args, "--fail-above", "100"]) == 0
