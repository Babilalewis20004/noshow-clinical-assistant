"""Load the raw Kaggle "Medical Appointment No Shows" CSV into a tidy DataFrame."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from noshow.config import RAW_DIR, RAW_FILENAME

COLUMN_RENAMES: dict[str, str] = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",  # typo in source
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",  # typo in source
    "SMS_received": "sms_received",
    "No-show": "no_show_raw",  # "Yes" = missed, "No" = attended
}
"""Source column -> snake_case name. Fixes the `Hipertension` and `Handcap` typos."""


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw CSV, rename columns and parse dates.

    No rows are dropped and no values are altered beyond type parsing.
    The label stays as the raw ``Yes``/``No`` string in ``no_show_raw``;
    encoding happens in :func:`noshow.data.clean.encode_target`.

    Args:
        path: CSV location. Defaults to ``data/raw/KaggleV2-May-2016.csv``.

    Returns:
        DataFrame with snake_case columns, naive datetimes for
        ``scheduled_day`` / ``appointment_day`` and integer ``patient_id``.

    Raises:
        FileNotFoundError: If the CSV is missing (it is gitignored; download it from Kaggle).
        KeyError: If expected columns are absent.
    """
    csv_path = Path(path) if path is not None else RAW_DIR / RAW_FILENAME
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download the Kaggle 'Medical Appointment No Shows' "
            "dataset into data/raw/."
        )
    df = pd.read_csv(csv_path)
    missing = set(COLUMN_RENAMES) - set(df.columns)
    if missing:
        raise KeyError(f"Missing expected columns: {sorted(missing)}")
    df = df.rename(columns=COLUMN_RENAMES)
    for col in ("scheduled_day", "appointment_day"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_localize(None)
    df["patient_id"] = df["patient_id"].astype("int64")
    return df
