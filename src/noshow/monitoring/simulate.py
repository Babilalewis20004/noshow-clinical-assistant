"""SIMULATED drift demo. Not real drift.

The Kaggle data covers only about six weeks, so there is no genuine drift to show. This
script takes a seeded sample of ``val_a`` and artificially lengthens every lead time, then
runs the normal drift report so the output can be inspected. Outputs are labelled simulated
in the file name, JSON (``"simulated": true``) and HTML banner.

Run ``python -m noshow.monitoring.simulate`` (needs the reference and processed splits).
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from noshow.config import SEED
from noshow.features.build import add_lead_ge_3d
from noshow.monitoring.reference import REFERENCE_FILE
from noshow.monitoring.report import DRIFT_DIR, build_report, write_report
from noshow.split import load_slices

SHIFT_DAYS = 7
SAMPLE = 2000


def shift_lead_times(df: pd.DataFrame, days: int = SHIFT_DAYS) -> pd.DataFrame:
    """Add ``days`` to every lead time and keep ``lead_ge_3d`` consistent.

    Args:
        df: Feature table.
        days: Artificial shift in days.

    Returns:
        A shifted copy.
    """
    out = df.copy()
    out["lead_time_days"] = out["lead_time_days"] + days
    out["lead_ge_3d"] = add_lead_ge_3d(out["lead_time_days"])
    return out


def main() -> None:
    """Write ``simulated_drift_report.{json,html}`` for a lead-time shift."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    val = load_slices()["val_a"]
    sample = val.sample(n=min(SAMPLE, len(val)), random_state=SEED).reset_index(drop=True)
    shifted = shift_lead_times(sample)
    report = build_report(
        shifted,
        reference,
        simulated=True,
        note=f"Simulated: lead_time_days increased by {SHIFT_DAYS} on a seeded sample of "
        f"{len(sample)} val_a rows.",
    )
    control = build_report(sample, reference, note="unshifted val_a sample, for context")
    report["control_unshifted_max_psi"] = control["max_psi"]
    jp, hp = write_report(report, DRIFT_DIR, "simulated_drift_report")
    top = [(r["feature"], round(r["psi"], 3)) for r in report["features"][:4]]
    logging.getLogger(__name__).info("Wrote %s and %s; top PSI %s", jp, hp, top)


if __name__ == "__main__":
    main()
