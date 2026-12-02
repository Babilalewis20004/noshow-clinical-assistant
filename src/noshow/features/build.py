"""Feature engineering. Patient history features use strictly earlier appointments only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from noshow.config import AGE_BINS, AGE_LABELS, TARGET

ID_COLUMNS: list[str] = ["patient_id", "appointment_id", "scheduled_day", "appointment_day"]
"""Kept for splitting and auditing; never passed to a model."""

NUMERIC_FEATURES: list[str] = [
    "age",
    "lead_time_days",
    "lead_ge_3d",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "has_handicap",
    "sms_received",
    "prior_appointments",
    "prior_no_shows",
    "prior_no_show_rate",
    "has_prior_history",
]
CATEGORICAL_FEATURES: list[str] = ["gender", "age_band", "appointment_weekday", "neighbourhood"]
FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


LEAD_THRESHOLD_DAYS: int = 3
"""In this dataset SMS reminders only ever appear when lead time is at least this many days."""


def add_lead_ge_3d(lead_time_days: pd.Series) -> pd.Series:
    """Binary flag: 1 if the appointment is booked 3 or more days ahead, else 0.

    Reminder SMSs are only sent for appointments at least 3 days out (see
    ``docs/features.md``), so this flag lets the model separate "no reminder because the
    visit is imminent" from "no reminder although one was eligible".

    Args:
        lead_time_days: Whole days between scheduling date and appointment date.

    Returns:
        ``int8`` series of 0/1 with the same index.
    """
    return (lead_time_days >= LEAD_THRESHOLD_DAYS).astype("int8")


def add_prior_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-patient prior appointment and prior no-show counts without leakage.

    For each row, an earlier appointment counts only if its **appointment date is strictly
    before the row's scheduled date**: that is, its outcome was already known at the
    moment the prediction would be made. The row itself and any appointment on or after
    the scheduling date are never counted, so a row's features cannot depend on its own
    label or on any later row's label, and the result does not depend on row order.

    Implementation is vectorised: appointments are keyed by ``(patient, day)``, sorted once,
    and each row looks up how many keyed appointments precede its scheduled date.

    Args:
        df: Cleaned frame with ``patient_id``, ``scheduled_day``, ``appointment_day`` and
            the ``no_show`` target.

    Returns:
        A copy with ``prior_appointments``, ``prior_no_shows``, ``prior_no_show_rate``
        (0.0 when there is no history) and ``has_prior_history`` columns.
    """
    out = df.copy()
    codes = pd.factorize(out["patient_id"])[0].astype("int64")
    origin = min(out["scheduled_day"].min(), out["appointment_day"].min()).normalize()
    appt = (out["appointment_day"].dt.normalize() - origin).dt.days.to_numpy("int64")
    sched = (out["scheduled_day"].dt.normalize() - origin).dt.days.to_numpy("int64")
    stride = int(max(appt.max(), sched.max())) + 2  # > any day offset, so keys never collide

    appt_keys = codes * stride + appt
    order = np.argsort(appt_keys, kind="stable")
    sorted_keys = appt_keys[order]
    cum_no_show = np.concatenate([[0], np.cumsum(out[TARGET].to_numpy("int64")[order])])

    lo = np.searchsorted(sorted_keys, codes * stride, side="left")
    hi = np.searchsorted(sorted_keys, codes * stride + sched, side="left")  # appt day < sched day

    prior_n = hi - lo
    prior_ns = cum_no_show[hi] - cum_no_show[lo]
    out["prior_appointments"] = prior_n.astype("int32")
    out["prior_no_shows"] = prior_ns.astype("int32")
    out["prior_no_show_rate"] = np.where(prior_n > 0, prior_ns / np.maximum(prior_n, 1), 0.0)
    out["has_prior_history"] = (prior_n > 0).astype("int8")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a cleaned appointments frame into the modelling table.

    Args:
        df: Output of :func:`noshow.data.clean.clean_appointments`.

    Returns:
        Frame with ``ID_COLUMNS``, the ``no_show`` target and every column in ``FEATURES``.
    """
    out = add_prior_history(df)
    out["age_band"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(
        "object"
    )
    out["appointment_weekday"] = out["appointment_day"].dt.day_name()
    out["has_handicap"] = (out["handicap"] > 0).astype("int8")
    out["lead_ge_3d"] = add_lead_ge_3d(out["lead_time_days"])
    return out[[*ID_COLUMNS, TARGET, *FEATURES]].reset_index(drop=True)
