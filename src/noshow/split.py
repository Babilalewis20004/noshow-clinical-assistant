"""Time-based train/test split by appointment date. Random splitting is never used."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from noshow.config import PROCESSED_DIR, SEED, TARGET
from noshow.data.clean import clean_appointments
from noshow.data.load import load_raw
from noshow.features.build import build_features

logger = logging.getLogger(__name__)

TRAIN_FILE = "train.parquet"
TEST_FILE = "test.parquet"
MANIFEST_FILE = "split_manifest.json"


def find_cutoff_date(df: pd.DataFrame, test_fraction: float = 0.2) -> pd.Timestamp:
    """Pick the cutoff date so roughly ``test_fraction`` of rows fall on or after it.

    Whole days are never split: every row of a given appointment date lands on the same side.

    Args:
        df: Frame with ``appointment_day``.
        test_fraction: Target share of rows in the test set, in (0, 1).

    Returns:
        Cutoff date (midnight). Train = strictly before, test = on or after.

    Raises:
        ValueError: If ``test_fraction`` is outside (0, 1) or the data has a single date.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    per_day = df["appointment_day"].dt.normalize().value_counts().sort_index()
    if len(per_day) < 2:
        raise ValueError("Need at least two distinct appointment dates to split by time")
    before = per_day.cumsum().shift(fill_value=0) / per_day.sum()  # share strictly before each day
    eligible = before[before >= 1 - test_fraction]
    # first day whose preceding share reaches the train target; fall back to the last day
    return pd.Timestamp(eligible.index[0] if len(eligible) else per_day.index[-1])


def time_split(
    df: pd.DataFrame,
    cutoff: pd.Timestamp | str | None = None,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a feature table into train (before cutoff) and test (on/after cutoff).

    The split is deterministic given the data; no randomness is involved. ``SEED`` is
    recorded in the manifest for downstream steps that do use randomness.

    Patients may appear on both sides. That mirrors deployment (returning patients) and is
    safe because history features only look backwards. The overlap is reported, not removed.

    Args:
        df: Feature table with ``appointment_day``, ``patient_id`` and the target.
        cutoff: Explicit cutoff date. If ``None`` it is derived from ``test_fraction``.
        test_fraction: Target test share when ``cutoff`` is not given.

    Returns:
        ``(train, test, manifest)`` where manifest is a JSON-serialisable summary.

    Raises:
        ValueError: If either side would be empty.
    """
    cut = pd.Timestamp(cutoff) if cutoff is not None else find_cutoff_date(df, test_fraction)
    day = df["appointment_day"].dt.normalize()
    train = df[day < cut].reset_index(drop=True)
    test = df[day >= cut].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"Cutoff {cut.date()} leaves an empty train or test set")

    test_patients = set(test["patient_id"])
    manifest: dict[str, Any] = {
        "cutoff_date": str(cut.date()),
        "split_method": "time-based on appointment_day (train < cutoff <= test)",
        "seed": SEED,
        "n_train": len(train),
        "n_test": len(test),
        "test_share": round(len(test) / len(df), 4),
        "train_date_range": [str(day[day < cut].min().date()), str(day[day < cut].max().date())],
        "test_date_range": [str(day[day >= cut].min().date()), str(day[day >= cut].max().date())],
        "train_no_show_rate": round(float(train[TARGET].mean()), 4),
        "test_no_show_rate": round(float(test[TARGET].mean()), 4),
        "n_test_patients": len(test_patients),
        "n_test_patients_also_in_train": len(test_patients & set(train["patient_id"])),
    }
    return train, test, manifest


def save_splits(
    train: pd.DataFrame,
    test: pd.DataFrame,
    manifest: dict[str, Any],
    out_dir: str | Path = PROCESSED_DIR,
) -> Path:
    """Write train/test parquet files and the manifest JSON.

    Args:
        train: Training frame.
        test: Test frame.
        manifest: Summary from :func:`time_split`.
        out_dir: Output directory (created if needed).

    Returns:
        The output directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / TRAIN_FILE, index=False)
    test.to_parquet(out / TEST_FILE, index=False)
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def load_splits(in_dir: str | Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the saved train and test frames.

    Args:
        in_dir: Directory written by :func:`save_splits`.

    Returns:
        ``(train, test)``.
    """
    d = Path(in_dir)
    return pd.read_parquet(d / TRAIN_FILE), pd.read_parquet(d / TEST_FILE)


def main() -> None:
    """CLI: raw CSV -> clean -> features -> time split -> ``data/processed/``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    feats = build_features(clean_appointments(load_raw()))
    train, test, manifest = time_split(feats)
    out = save_splits(train, test, manifest)
    logger.info("Saved splits to %s\n%s", out, json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
