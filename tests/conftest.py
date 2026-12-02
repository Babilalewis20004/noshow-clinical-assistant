"""Shared synthetic fixtures. Tests never need the real Kaggle CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

RAW_COLUMNS = [
    "PatientId",
    "AppointmentID",
    "Gender",
    "ScheduledDay",
    "AppointmentDay",
    "Age",
    "Neighbourhood",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "SMS_received",
    "No-show",
]


def raw_row(pid, aid, sched, appt, age, no_show, sms=0, gender="F", hood="A") -> list:
    """Build one raw-format row (Kaggle column order)."""
    return [float(pid), aid, gender, sched, appt, age, hood, 0, 0, 0, 0, 0, sms, no_show]


@pytest.fixture
def raw_csv(tmp_path: Path) -> Path:
    """A tiny CSV in the exact Kaggle format, including dirty rows."""
    rows = [
        raw_row(1, 100, "2016-04-25T08:00:00Z", "2016-04-29T00:00:00Z", 30, "No"),
        raw_row(1, 101, "2016-04-28T09:00:00Z", "2016-05-02T00:00:00Z", 30, "Yes", sms=1),
        raw_row(2, 102, "2016-04-29T10:00:00Z", "2016-04-29T00:00:00Z", 70, "No"),  # same day
        raw_row(3, 103, "2016-05-03T10:00:00Z", "2016-05-02T00:00:00Z", 40, "No"),  # negative lead
        raw_row(4, 104, "2016-04-26T10:00:00Z", "2016-05-03T00:00:00Z", -1, "No"),  # bad age
        raw_row(5, 105, "2016-04-26T10:00:00Z", "2016-05-03T00:00:00Z", 120, "Yes"),  # bad age
        raw_row(1, 101, "2016-04-28T09:00:00Z", "2016-05-02T00:00:00Z", 30, "Yes", sms=1),  # dup
        raw_row(6, 106, "2016-04-20T10:00:00Z", "2016-05-04T00:00:00Z", 10, "Yes", gender="M"),
    ]
    path = tmp_path / "raw.csv"
    pd.DataFrame(rows, columns=RAW_COLUMNS).to_csv(path, index=False)
    return path
