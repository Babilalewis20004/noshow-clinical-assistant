"""Unit tests for the cleaning functions."""

from __future__ import annotations

import pandas as pd
import pytest

from noshow.data.clean import (
    clean_appointments,
    compute_lead_time_days,
    drop_invalid_ages,
    drop_negative_lead_time,
    encode_target,
)
from noshow.data.load import load_raw


def test_encode_target_direction():
    df = pd.DataFrame({"no_show_raw": ["Yes", "No", "No"]})
    out = encode_target(df)
    assert out["no_show"].tolist() == [1, 0, 0]  # "Yes" = missed = 1
    assert out["no_show"].dtype == "int8"
    assert "no_show" not in df.columns  # input untouched


def test_encode_target_rejects_unknown():
    with pytest.raises(ValueError):
        encode_target(pd.DataFrame({"no_show_raw": ["Maybe"]}))


def test_lead_time_same_day_is_zero():
    df = pd.DataFrame(
        {
            "scheduled_day": pd.to_datetime(["2016-04-29 10:00", "2016-04-25 08:00"]),
            "appointment_day": pd.to_datetime(["2016-04-29", "2016-04-29"]),
        }
    )
    assert compute_lead_time_days(df).tolist() == [0, 4]


def test_drop_invalid_ages_boundaries():
    df = pd.DataFrame({"age": [-1, 0, 115, 116]})
    assert drop_invalid_ages(df)["age"].tolist() == [0, 115]


def test_drop_negative_lead_time():
    df = pd.DataFrame(
        {
            "scheduled_day": pd.to_datetime(["2016-05-03 10:00", "2016-04-29 10:00"]),
            "appointment_day": pd.to_datetime(["2016-05-02", "2016-04-29"]),
        }
    )
    out = drop_negative_lead_time(df)
    assert out["lead_time_days"].tolist() == [0]


def test_clean_appointments_end_to_end(raw_csv):
    clean = clean_appointments(load_raw(raw_csv))
    # 8 raw rows: 1 duplicate, 2 bad ages, 1 negative lead time dropped
    assert len(clean) == 4
    assert clean["appointment_id"].is_unique
    assert clean["age"].between(0, 115).all()
    assert (clean["lead_time_days"] >= 0).all()
    assert set(clean["no_show"].unique()) <= {0, 1}
    assert clean["sms_received"].dtype == "int8"
    assert clean.index.tolist() == list(range(len(clean)))
