"""Pydantic request and response schemas for the API.

The request carries raw appointment facts. Derived model features (``lead_ge_3d``,
``age_band``, ``prior_no_show_rate`` and ``has_prior_history``) are computed server-side
with the same code used in training.
"""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from noshow.config import AGE_BINS, AGE_LABELS, MAX_VALID_AGE
from noshow.features.build import add_lead_ge_3d

NOTICE = (
    "Decision support only, not diagnosis. The score is a prompt for staff judgement and "
    "must not be used to deny, delay or penalise care."
)

Weekday = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
Flag = Literal[0, 1]

_EXAMPLE_HIGH: dict[str, Any] = {
    "age": 24,
    "lead_time_days": 21,
    "gender": "F",
    "neighbourhood": "JARDIM CAMBURI",
    "scholarship": 0,
    "hypertension": 0,
    "diabetes": 0,
    "alcoholism": 0,
    "has_handicap": 0,
    "sms_received": 1,
    "prior_appointments": 3,
    "prior_no_shows": 2,
    "appointment_weekday": "Monday",
}
_EXAMPLE_LOW: dict[str, Any] = {
    **_EXAMPLE_HIGH,
    "age": 71,
    "lead_time_days": 0,
    "sms_received": 0,
    "prior_appointments": 5,
    "prior_no_shows": 0,
    "appointment_weekday": "Wednesday",
}


class AppointmentIn(BaseModel):
    """One appointment to score. No patient identifiers are accepted."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [_EXAMPLE_HIGH, _EXAMPLE_LOW]}
    )

    age: int = Field(ge=0, le=MAX_VALID_AGE, description="Age in whole years.")
    lead_time_days: int = Field(
        ge=0, le=365, description="Whole days between scheduling date and appointment date."
    )
    gender: Literal["F", "M"]
    neighbourhood: str = Field(min_length=1, max_length=100)
    scholarship: Flag
    hypertension: Flag
    diabetes: Flag
    alcoholism: Flag
    has_handicap: Flag
    sms_received: Flag = Field(description="1 if an SMS reminder was or will be sent.")
    prior_appointments: int = Field(
        ge=0,
        le=1000,
        description="Earlier appointments of this patient whose date is strictly before the "
        "scheduled date of this one (caller must respect this rule).",
    )
    prior_no_shows: int = Field(ge=0, le=1000, description="Of those, how many were missed.")
    appointment_weekday: Weekday

    @model_validator(mode="after")
    def _no_shows_within_appointments(self) -> AppointmentIn:
        if self.prior_no_shows > self.prior_appointments:
            raise ValueError("prior_no_shows cannot exceed prior_appointments")
        return self

    def to_features(self) -> dict[str, Any]:
        """Model feature row (the 17 ``FEATURES``), with derived features filled in.

        Returns:
            Dict keyed by feature name.
        """
        d = self.model_dump()
        d["lead_ge_3d"] = int(add_lead_ge_3d(pd.Series([self.lead_time_days])).iloc[0])
        d["age_band"] = str(pd.cut([self.age], bins=AGE_BINS, labels=AGE_LABELS, right=False)[0])
        n = self.prior_appointments
        d["prior_no_show_rate"] = self.prior_no_shows / n if n > 0 else 0.0
        d["has_prior_history"] = int(n > 0)
        return d


class ExplainRequest(AppointmentIn):
    """Appointment plus the number of drivers to return."""

    n: int = Field(default=5, ge=1, le=17, description="Number of drivers to return.")


class PredictOut(BaseModel):
    """Score for one appointment."""

    probability: float = Field(description="Calibrated no-show probability (approximate).")
    flagged: bool = Field(description="True if the raw score is at or above the validated cut.")
    model_version: str
    threshold_note: str
    notice: str = NOTICE


class Driver(BaseModel):
    """One feature's contribution to the raw score."""

    feature: str
    value: Any
    contribution: float = Field(description="SHAP value in log-odds of the raw score.")
    direction: Literal["increases risk", "decreases risk"]


class ExplainOut(PredictOut):
    """Score plus top drivers."""

    drivers: list[Driver]
    unit_note: str = (
        "Contributions are SHAP values in log-odds of the raw model score. They describe how "
        "the model uses a feature, not a causal effect."
    )


class HealthOut(BaseModel):
    """Liveness and model identity."""

    status: Literal["ok"]
    model_version: str
    sha256: str
    notice: str = NOTICE
