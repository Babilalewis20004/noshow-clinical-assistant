"""Pure helpers that turn API responses into display data (no Streamlit import)."""

from __future__ import annotations

from typing import Any

import pandas as pd

INCREASES = "increases risk"
DECREASES = "decreases risk"
RED = "#d62728"
BLUE = "#1f77b4"


def validate_history(prior_appointments: int, prior_no_shows: int) -> str | None:
    """Check the prior-history inputs before calling the API.

    Args:
        prior_appointments: Earlier appointments strictly before the scheduled date.
        prior_no_shows: Of those, how many were missed.

    Returns:
        An error message, or ``None`` if the inputs are consistent.
    """
    if prior_no_shows > prior_appointments:
        return "Prior no-shows cannot exceed prior appointments."
    return None


def drivers_frame(drivers: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a wide frame for a horizontal bar chart of SHAP drivers.

    Args:
        drivers: The ``drivers`` list from the ``/explain`` response.

    Returns:
        A frame indexed by ``"feature = value"`` with one column per direction, holding the
        signed SHAP contribution (log-odds) or 0, in the order given (strongest first).
    """
    rows = []
    for d in drivers:
        c = float(d["contribution"])
        up = d["direction"] == INCREASES
        rows.append(
            {
                "driver": f"{d['feature']} = {d['value']}",
                INCREASES: c if up else 0.0,
                DECREASES: 0.0 if up else c,
            }
        )
    return pd.DataFrame(rows, columns=["driver", INCREASES, DECREASES]).set_index("driver")


def risk_text(probability: float, flagged: bool) -> str:
    """One-line summary of the score for the risk bar.

    Args:
        probability: Calibrated no-show probability.
        flagged: Whether the API flagged the appointment at its validated threshold.

    Returns:
        Display text.
    """
    flag = (
        "FLAGGED at the validated threshold"
        if flagged
        else "not flagged at the validated threshold"
    )
    return f"Estimated no-show probability {probability:.0%}, {flag}"
