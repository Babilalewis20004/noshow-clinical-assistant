"""Feature tests, with emphasis on leakage."""

from __future__ import annotations

import pandas as pd

from noshow.config import TARGET
from noshow.data.clean import clean_appointments
from noshow.data.load import load_raw
from noshow.features.build import (
    FEATURES,
    ID_COLUMNS,
    add_lead_ge_3d,
    add_prior_history,
    build_features,
)


def _history_frame(rows: list[tuple]) -> pd.DataFrame:
    """rows: (patient_id, scheduled, appointment, no_show)."""
    df = pd.DataFrame(rows, columns=["patient_id", "scheduled_day", "appointment_day", TARGET])
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"])
    df["appointment_day"] = pd.to_datetime(df["appointment_day"])
    return df


BASE = [
    (1, "2016-04-01 09:00", "2016-04-05", 1),
    (1, "2016-04-06 09:00", "2016-04-10", 0),
    (1, "2016-04-11 09:00", "2016-04-15", 1),
    (2, "2016-04-02 09:00", "2016-04-20", 1),
]


def test_first_appointment_has_no_history():
    out = add_prior_history(_history_frame(BASE))
    assert out.loc[0, "prior_appointments"] == 0
    assert out.loc[0, "prior_no_show_rate"] == 0.0
    assert out.loc[0, "has_prior_history"] == 0


def test_counts_only_earlier_outcomes():
    out = add_prior_history(_history_frame(BASE))
    assert out["prior_appointments"].tolist() == [0, 1, 2, 0]
    assert out["prior_no_shows"].tolist() == [0, 1, 1, 0]
    assert out.loc[2, "prior_no_show_rate"] == 0.5


def test_outcome_not_known_until_appointment_passed():
    # Second appointment scheduled on the SAME day as the first one happens (04-05):
    # the first outcome is not yet known, so it must not count.
    rows = [
        (1, "2016-04-01 09:00", "2016-04-05", 1),
        (1, "2016-04-05 08:00", "2016-04-12", 0),
        (1, "2016-04-06 08:00", "2016-04-13", 0),
    ]
    out = add_prior_history(_history_frame(rows))
    assert out["prior_appointments"].tolist() == [0, 0, 1]


def test_future_label_does_not_change_earlier_features():
    base = _history_frame(BASE)
    flipped = base.copy()
    flipped.loc[2, TARGET] = 0  # change the LAST appointment of patient 1
    a, b = add_prior_history(base), add_prior_history(flipped)
    cols = ["prior_appointments", "prior_no_shows", "prior_no_show_rate"]
    pd.testing.assert_frame_equal(a.loc[[0, 1, 3], cols], b.loc[[0, 1, 3], cols])
    # and a row's own label never feeds into its own features
    assert a.loc[2, cols].tolist() == b.loc[2, cols].tolist()


def test_row_order_invariance():
    base = _history_frame(BASE)
    shuffled = base.sample(frac=1, random_state=0)
    a = add_prior_history(base).set_index(base.index)
    b = add_prior_history(shuffled).sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_patients_do_not_mix():
    out = add_prior_history(_history_frame(BASE))
    assert out.loc[3, "prior_appointments"] == 0  # patient 2 unaffected by patient 1


def test_build_features_schema(raw_csv):
    feats = build_features(clean_appointments(load_raw(raw_csv)))
    assert list(feats.columns) == [*ID_COLUMNS, TARGET, *FEATURES]
    assert feats[FEATURES].isna().sum().sum() == 0
    assert set(feats["appointment_weekday"]) <= {
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }
    # patient 1 has appointments on 04-29 (scheduled 04-25) and 05-02 (scheduled 04-28):
    # the 04-29 outcome is not known when the second is scheduled
    p1 = feats[feats["patient_id"] == 1].sort_values("appointment_day")
    assert p1["prior_appointments"].tolist() == [0, 0]


def test_lead_ge_3d_boundaries():
    s = pd.Series([0, 1, 2, 3, 4, 30], index=[10, 11, 12, 13, 14, 15])
    out = add_lead_ge_3d(s)
    assert out.tolist() == [0, 0, 0, 1, 1, 1]  # 2 days -> 0, 3 days -> 1
    assert out.dtype == "int8"
    assert out.index.equals(s.index)


def test_lead_ge_3d_in_built_features(raw_csv):
    feats = build_features(clean_appointments(load_raw(raw_csv)))
    assert "lead_ge_3d" in FEATURES
    pd.testing.assert_series_equal(
        feats["lead_ge_3d"],
        (feats["appointment_day"].dt.normalize() - feats["scheduled_day"].dt.normalize())
        .dt.days.ge(3)
        .astype("int8"),
        check_names=False,
    )
