"""Cleaning pipeline: validity filters and target encoding for the raw appointments table."""

from __future__ import annotations

import logging

import pandas as pd

from noshow.config import MAX_VALID_AGE, TARGET

logger = logging.getLogger(__name__)

BINARY_COLUMNS: list[str] = [
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "sms_received",
]


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the label: ``no_show`` = 1 if the patient missed the appointment, else 0.

    The source column ``No-show`` is ``"Yes"`` when the patient did NOT attend, which
    is easy to invert by mistake, so the mapping is explicit and unknown values raise.

    Args:
        df: Frame with ``no_show_raw`` holding ``"Yes"`` / ``"No"``.

    Returns:
        A copy with an ``int8`` ``no_show`` column added.

    Raises:
        ValueError: If ``no_show_raw`` contains values other than ``Yes`` / ``No``.
    """
    mapping = {"Yes": 1, "No": 0}
    unknown = set(df["no_show_raw"].unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected values in no_show_raw: {sorted(unknown)}")
    out = df.copy()
    out[TARGET] = out["no_show_raw"].map(mapping).astype("int8")
    return out


def compute_lead_time_days(df: pd.DataFrame) -> pd.Series:
    """Whole days between the scheduling date and the appointment date.

    ``appointment_day`` carries no time of day, while ``scheduled_day`` does, so both are
    normalised to dates first. Otherwise same-day bookings would look negative.

    Args:
        df: Frame with ``scheduled_day`` and ``appointment_day`` datetimes.

    Returns:
        Integer series of lead time in days (negative = scheduled after the appointment).
    """
    delta = df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()
    return delta.dt.days.astype("int64")


def drop_invalid_ages(df: pd.DataFrame, max_age: int = MAX_VALID_AGE) -> pd.DataFrame:
    """Drop rows with age below 0 or above ``max_age``.

    Args:
        df: Frame with an ``age`` column.
        max_age: Largest plausible age (inclusive).

    Returns:
        Filtered copy.
    """
    return df[df["age"].between(0, max_age)].copy()


def drop_negative_lead_time(df: pd.DataFrame) -> pd.DataFrame:
    """Drop appointments scheduled after the appointment date (data errors).

    Args:
        df: Frame with ``scheduled_day`` and ``appointment_day``.

    Returns:
        Filtered copy with a ``lead_time_days`` column (always >= 0).
    """
    out = df.copy()
    out["lead_time_days"] = compute_lead_time_days(out)
    return out[out["lead_time_days"] >= 0].copy()


def clean_appointments(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline on the output of :func:`noshow.data.load.load_raw`.

    Steps: encode target, drop duplicate appointment IDs (first kept), drop invalid ages,
    drop negative lead times, cast flag columns to ``int8``, reset the index.

    Args:
        df: Raw frame from ``load_raw``.

    Returns:
        Clean frame with ``no_show`` and ``lead_time_days`` columns. The input is not modified.
    """
    n0 = len(df)
    out = encode_target(df)
    out = out.drop_duplicates(subset="appointment_id", keep="first")
    n_dup = n0 - len(out)
    out = drop_invalid_ages(out)
    n_age = n0 - n_dup - len(out)
    out = drop_negative_lead_time(out)
    n_lead = n0 - n_dup - n_age - len(out)
    for col in [*BINARY_COLUMNS, "handicap"]:
        out[col] = out[col].astype("int8")
    logger.info(
        "Cleaning dropped %d duplicates, %d invalid ages, %d negative lead times (%d -> %d rows)",
        n_dup,
        n_age,
        n_lead,
        n0,
        len(out),
    )
    return out.reset_index(drop=True)
