"""Shared synthetic fixtures. Tests never need the real Kaggle CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noshow.config import TARGET
from noshow.features.build import FEATURES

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


FAST_PARAMS = {
    "num_leaves": 7,
    "learning_rate": 0.1,
    "n_estimators": 20,
    "min_child_samples": 20,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
}


def _synth(n_days: int = 20, per_day: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic feature table where lead time drives no-show."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2016-05-01", periods=n_days)
    n = n_days * per_day
    df = pd.DataFrame({"appointment_day": np.repeat(days.to_numpy(), per_day)})
    for c in FEATURES:
        df[c] = rng.integers(0, 2, n)
    df["lead_time_days"] = rng.integers(0, 30, n)
    df["age"] = rng.integers(0, 90, n)
    df["gender"] = rng.choice(["F", "M"], n)
    df["age_band"] = rng.choice(["0-17", "18-34", "65+"], n)
    df["appointment_weekday"] = rng.choice(["Monday", "Tuesday"], n)
    df["neighbourhood"] = rng.choice(["A", "B", "C"], n)
    p = 0.1 + 0.6 * (df["lead_time_days"] > 15)
    df[TARGET] = (rng.random(n) < p).astype(int)
    return df


@pytest.fixture
def synth():
    """Factory for small synthetic feature tables: ``synth(n_days, per_day, seed)``."""
    return _synth


@pytest.fixture
def fast_params() -> dict:
    """Tiny LightGBM config for quick tests."""
    return dict(FAST_PARAMS)


@pytest.fixture(scope="session")
def api_model_dir(tmp_path_factory) -> Path:
    """A tiny model bundle saved through the real artifact code (no Kaggle data needed)."""
    from noshow.models import artifact, calibrate, gbm

    train = _synth(seed=0)
    model, levels = gbm.fit_model(train, dict(FAST_PARAMS))
    raw = gbm.score(model, train, levels)
    bundle = {
        "model": model,
        "levels": levels,
        "calibrator": calibrate.make_calibrator("platt").fit(raw, train[TARGET].to_numpy()),
        "calibrator_name": "platt",
        "threshold": float(np.quantile(raw, 0.7)),
        "features": list(FEATURES),
    }
    out = tmp_path_factory.mktemp("api_model")
    artifact.save_artifact(bundle, {"description": "synthetic test model"}, out)
    return out
