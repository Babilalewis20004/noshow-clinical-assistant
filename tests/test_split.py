"""Tests for the time-based split."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from noshow.config import TARGET
from noshow.split import find_cutoff_date, load_splits, save_splits, time_split


@pytest.fixture
def feats() -> pd.DataFrame:
    """100 days x 10 appointments, a few repeat patients."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2016-04-01", periods=100)
    df = pd.DataFrame({"appointment_day": np.repeat(days.to_numpy(), 10)})
    df["patient_id"] = rng.integers(0, 300, len(df))
    df[TARGET] = rng.integers(0, 2, len(df))
    return df


def test_no_date_overlap_and_train_before_test(feats):
    train, test, m = time_split(feats)
    assert train["appointment_day"].max() < test["appointment_day"].min()
    assert len(train) + len(test) == len(feats)
    assert pd.Timestamp(m["cutoff_date"]) == test["appointment_day"].min()


def test_test_fraction_roughly_respected(feats):
    _, test, m = time_split(feats, test_fraction=0.2)
    assert m["test_share"] == pytest.approx(0.2, abs=0.02)
    assert len(test) / len(feats) == pytest.approx(0.2, abs=0.02)


def test_whole_days_not_split(feats):
    train, test, _ = time_split(feats)
    assert set(train["appointment_day"]).isdisjoint(set(test["appointment_day"]))


def test_explicit_cutoff_and_empty_side(feats):
    train, test, m = time_split(feats, cutoff="2016-05-01")
    assert m["cutoff_date"] == "2016-05-01"
    assert train["appointment_day"].max() == pd.Timestamp("2016-04-30")
    with pytest.raises(ValueError):
        time_split(feats, cutoff="2030-01-01")


def test_deterministic(feats):
    a = time_split(feats)
    b = time_split(feats.sample(frac=1, random_state=1).reset_index(drop=True))
    assert a[2] == b[2]


def test_manifest_reports_patient_overlap(feats):
    _, _, m = time_split(feats)
    assert 0 <= m["n_test_patients_also_in_train"] <= m["n_test_patients"]


def test_invalid_fraction_and_single_date(feats):
    with pytest.raises(ValueError):
        find_cutoff_date(feats, test_fraction=1.5)
    with pytest.raises(ValueError):
        find_cutoff_date(feats[feats["appointment_day"] == feats["appointment_day"].iloc[0]])


def test_save_and_load_roundtrip(feats, tmp_path):
    train, test, m = time_split(feats)
    save_splits(train, test, m, tmp_path)
    tr2, te2 = load_splits(tmp_path)
    pd.testing.assert_frame_equal(train, tr2)
    pd.testing.assert_frame_equal(test, te2)
    assert json.loads((tmp_path / "split_manifest.json").read_text())["cutoff_date"]
