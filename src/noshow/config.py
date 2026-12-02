"""Project-wide constants: paths, seeds and column names."""

from __future__ import annotations

from pathlib import Path

SEED: int = 42
"""Single fixed random seed used everywhere randomness is involved."""

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
METRICS_DIR: Path = PROJECT_ROOT / "reports" / "metrics"
RAW_FILENAME: str = "KaggleV2-May-2016.csv"

AGE_BINS: list[float] = [0, 18, 35, 50, 65, float("inf")]
"""Left-closed age band edges; nest inside the 0-17 / 18-64 / 65+ fairness groups."""
AGE_LABELS: list[str] = ["0-17", "18-34", "35-49", "50-64", "65+"]

MAX_VALID_AGE: int = 115
TARGET: str = "no_show"
"""Binary target: 1 = patient missed the appointment, 0 = attended."""
