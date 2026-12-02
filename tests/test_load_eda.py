"""Tests for loading and EDA helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from noshow import eda
from noshow.data.load import load_raw


def test_load_raw_renames_and_parses(raw_csv):
    df = load_raw(raw_csv)
    assert "hypertension" in df.columns and "handicap" in df.columns
    assert "Hipertension" not in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["scheduled_day"])
    assert df["scheduled_day"].dt.tz is None
    assert df["patient_id"].dtype == "int64"
    assert len(df) == 8  # nothing dropped at load time


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")


def test_load_raw_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(KeyError):
        load_raw(p)


def test_exploratory_columns_and_rates(raw_csv):
    df = eda.add_exploratory_columns(load_raw(raw_csv))
    assert set(df["no_show"].unique()) <= {0, 1}
    assert (df["lead_time_days"] < 0).any()  # raw data still dirty
    miss = eda.missingness(df)["missing"]
    assert miss.drop("age_band").sum() == 0
    assert miss["age_band"] == 1  # the age = -1 row falls outside every band
    bal = eda.class_balance(df)
    assert bal["n"].sum() == len(df)
    by = eda.rate_by(df, "age_band")
    assert by["n"].sum() == len(df) - (df["age_band"].isna().sum())
    lt = eda.rate_by_lead_time(df)
    assert lt["n"].sum() == len(df)
