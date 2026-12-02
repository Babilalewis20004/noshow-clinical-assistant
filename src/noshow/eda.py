"""Helpers for exploratory data analysis. Notebooks call these; they hold no logic."""

from __future__ import annotations

import pandas as pd

from noshow.config import AGE_BINS, AGE_LABELS


def add_exploratory_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add rough analysis columns to a raw frame (no rows are dropped).

    Adds ``no_show`` (1 = missed), ``lead_time_days`` (appointment date minus
    scheduled date, in days; may be negative in raw data), ``weekday`` and ``age_band``.

    Args:
        df: Frame from :func:`noshow.data.load.load_raw`.

    Returns:
        A copy with the extra columns.
    """
    out = df.copy()
    out["no_show"] = (out["no_show_raw"] == "Yes").astype("int8")
    delta = out["appointment_day"].dt.normalize() - out["scheduled_day"].dt.normalize()
    out["lead_time_days"] = delta.dt.days
    out["weekday"] = out["appointment_day"].dt.day_name()
    out["age_band"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    return out


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column.

    Args:
        df: Any DataFrame.

    Returns:
        Frame indexed by column with ``missing`` and ``pct`` columns.
    """
    n = df.isna().sum()
    return pd.DataFrame({"missing": n, "pct": (100 * n / max(len(df), 1)).round(3)})


def class_balance(df: pd.DataFrame, target: str = "no_show") -> pd.DataFrame:
    """Counts and share of each target class.

    Args:
        df: Frame containing the binary target.
        target: Target column name.

    Returns:
        Frame indexed by class with ``n`` and ``share``.
    """
    counts = df[target].value_counts().sort_index()
    return pd.DataFrame({"n": counts, "share": (counts / counts.sum()).round(4)})


def rate_by(df: pd.DataFrame, by: str, target: str = "no_show", min_n: int = 1) -> pd.DataFrame:
    """No-show rate and group size by a categorical column.

    Args:
        df: Frame containing ``by`` and the target.
        by: Column to group on.
        target: Binary target column.
        min_n: Drop groups smaller than this (small groups give noisy rates).

    Returns:
        Frame indexed by group with ``n`` and ``rate``, sorted by index.
    """
    grouped = df.groupby(by, observed=True)[target].agg(n="size", rate="mean")
    return grouped[grouped["n"] >= min_n].round({"rate": 4}).sort_index()


def rate_by_lead_time(
    df: pd.DataFrame,
    bins: tuple[float, ...] = (-float("inf"), -1, 0, 3, 7, 14, 30, float("inf")),
) -> pd.DataFrame:
    """No-show rate by binned lead time (days between scheduling and appointment).

    Args:
        df: Frame with ``lead_time_days`` and ``no_show``.
        bins: Right-closed bin edges.

    Returns:
        Frame indexed by lead-time bin with ``n`` and ``rate``.
    """
    binned = pd.cut(df["lead_time_days"], bins=list(bins))
    return rate_by(df.assign(lead_time_bin=binned), "lead_time_bin")
