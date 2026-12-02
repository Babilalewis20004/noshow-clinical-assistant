"""Population Stability Index (PSI) and the training reference profile.

PSI = sum((cur_i - ref_i) * ln(cur_i / ref_i)) over bins. The usual reading (< 0.1 stable,
0.1 to 0.25 moderate shift, > 0.25 major shift) is an industry convention, not a clinical or
statistical test. Features with more than ``MAX_CATEGORICAL`` distinct training values are
binned by training-set quantiles; the rest are treated as categories, with unseen values
counted in an ``"other"`` bin.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from noshow.features.build import FEATURES

N_BINS = 10
MAX_CATEGORICAL = 12
EPS = 1e-4
OTHER = "__other__"
MODERATE, MAJOR = 0.1, 0.25


def psi_from_proportions(ref: np.ndarray, cur: np.ndarray) -> float:
    """PSI between two aligned proportion vectors (each is smoothed with a small floor).

    Args:
        ref: Reference bin proportions.
        cur: Current bin proportions.

    Returns:
        The PSI value (0 means identical).
    """
    r = np.clip(np.asarray(ref, dtype=float), EPS, None)
    c = np.clip(np.asarray(cur, dtype=float), EPS, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def interpret(value: float) -> str:
    """Conventional label for a PSI value.

    Args:
        value: PSI.

    Returns:
        ``"stable"``, ``"moderate shift"`` or ``"major shift"``.
    """
    if value < MODERATE:
        return "stable"
    return "moderate shift" if value < MAJOR else "major shift"


def profile_feature(values: pd.Series) -> dict[str, Any]:
    """Reference profile (bins and proportions) for one training feature.

    Args:
        values: The feature's training values.

    Returns:
        ``{"kind": "numeric", "edges", "proportions"}`` or
        ``{"kind": "categorical", "levels", "proportions"}`` (last proportion is "other").
    """
    if not pd.api.types.is_numeric_dtype(values) or values.nunique() <= MAX_CATEGORICAL:
        counts = values.astype(str).value_counts(normalize=True).sort_index()
        return {
            "kind": "categorical",
            "levels": counts.index.tolist(),
            "proportions": [*counts.tolist(), 0.0],
        }
    edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    props = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return {
        "kind": "numeric",
        "edges": edges.tolist(),
        "proportions": (props / props.sum()).tolist(),
    }


def current_proportions(profile: dict[str, Any], values: pd.Series) -> np.ndarray:
    """Bin ``values`` with a reference profile.

    Args:
        profile: Output of :func:`profile_feature`.
        values: Current values of the same feature.

    Returns:
        Proportions aligned with ``profile["proportions"]``.
    """
    if profile["kind"] == "numeric":
        idx = np.searchsorted(profile["edges"], values.to_numpy(float), side="right")
        counts = np.bincount(idx, minlength=len(profile["edges"]) + 1)
    else:
        levels = profile["levels"]
        pos = {lvl: i for i, lvl in enumerate(levels)}
        idx = values.astype(str).map(lambda v: pos.get(v, len(levels))).to_numpy()
        counts = np.bincount(idx, minlength=len(levels) + 1)
    return counts / counts.sum()


def build_reference(df: pd.DataFrame, features: list[str] = FEATURES) -> dict[str, Any]:
    """Profile every feature of the training frame (aggregates only, no rows).

    Args:
        df: Training feature table.
        features: Columns to profile.

    Returns:
        ``{"n_rows", "features": {name: profile}}``.
    """
    return {"n_rows": len(df), "features": {f: profile_feature(df[f]) for f in features}}


def feature_psi(profile: dict[str, Any], values: pd.Series) -> float:
    """PSI of one feature's current values against its reference profile.

    Args:
        profile: Reference profile.
        values: Current values.

    Returns:
        The PSI.
    """
    return psi_from_proportions(
        np.asarray(profile["proportions"]), current_proportions(profile, values)
    )
