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
