"""CLI: build the training reference profile from ``train_core``.

Run ``python -m noshow.monitoring.reference``. Needs the processed splits
(``python -m noshow.split``). Writes aggregates only to ``reports/metrics/drift_reference.json``.
"""

from __future__ import annotations

import json
import logging

from noshow.config import METRICS_DIR, SEED
from noshow.monitoring.psi import build_reference
from noshow.split import load_slices

REFERENCE_FILE = METRICS_DIR / "drift_reference.json"


def main() -> None:
    """Write the reference profile of ``train_core`` features."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train = load_slices()["train_core"]
    payload = {
        "slice": "train_core",
        "seed": SEED,
        "date_range": [
            str(train["appointment_day"].min().date()),
            str(train["appointment_day"].max().date()),
        ],
        **build_reference(train),
    }
    REFERENCE_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logging.getLogger(__name__).info("Wrote %s (%d rows)", REFERENCE_FILE, payload["n_rows"])


if __name__ == "__main__":
    main()
