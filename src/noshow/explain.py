"""SHAP explanations: a global summary plot and top-N drivers for one appointment.

Contributions are in **log-odds** of the raw model score (before calibration). A positive
value pushes the predicted no-show risk up, a negative value pushes it down, relative to
the model's average prediction. They describe how the model uses a feature, given the
other features and this clinic's reminder policy; they are **not causal effects**. In
particular ``sms_received`` must not be read as "reminders cause/prevent no-shows" (see
``docs/features.md``).

:func:`top_drivers` is what the Sprint 3 ``/explain`` endpoint will call.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from noshow.config import METRICS_DIR, PROJECT_ROOT, SEED
from noshow.models import gbm
from noshow.models.artifact import load_artifact
from noshow.split import load_slices

METRICS_FILE = "shap_global.json"
SAMPLE_SIZE = 2000


def make_explainer(bundle: dict[str, Any]) -> shap.TreeExplainer:
    """Build a tree explainer for the bundle's LightGBM model.

    Args:
        bundle: Model bundle (see :mod:`noshow.models.artifact`).

    Returns:
        A ``shap.TreeExplainer`` (exact tree SHAP, log-odds output).
    """
    return shap.TreeExplainer(bundle["model"])


def shap_matrix(
    bundle: dict[str, Any], df: pd.DataFrame, explainer: shap.TreeExplainer | None = None
) -> tuple[np.ndarray, float]:
    """SHAP values (log-odds) for every row of ``df``.

    Args:
        bundle: Model bundle.
        df: Frame containing the model's feature columns.
        explainer: Optional pre-built explainer (build once, reuse per request).

    Returns:
        ``(values, base_value)``: array of shape ``(n_rows, n_features)`` and the expected
        log-odds. ``base_value + values.sum(axis=1)`` equals each row's raw log-odds.
    """
    explainer = explainer or make_explainer(bundle)
    X = gbm.prepare_features(df, bundle["levels"], bundle["features"])
    raw = explainer.shap_values(X)
    if isinstance(raw, list):  # older shap: one array per class
        values = np.asarray(raw[-1])
    else:
        values = np.asarray(raw)
        if values.ndim == 3:  # newer shap: class axis last
            values = values[..., -1]
    base = np.ravel(explainer.expected_value)[-1]
    return values, float(base)


def top_drivers(
    bundle: dict[str, Any],
    row: pd.DataFrame | pd.Series | dict[str, Any],
    n: int = 5,
    explainer: shap.TreeExplainer | None = None,
) -> list[dict[str, Any]]:
    """Top-N features pushing one appointment's risk up or down.

    Args:
        bundle: Model bundle with ``model``, ``levels`` and ``features``.
        row: One appointment: a one-row DataFrame, a Series or a dict of feature values.
        n: Number of drivers to return (at least 1).
        explainer: Optional pre-built explainer.

    Returns:
        List of up to ``n`` dicts sorted by absolute contribution, largest first, each with
        ``feature``, ``value`` (as supplied), ``contribution`` (log-odds) and ``direction``
        (``"increases risk"`` or ``"decreases risk"``).

    Raises:
        ValueError: If ``n`` < 1, ``row`` is not exactly one appointment, or a feature is
            missing.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if isinstance(row, pd.Series):
        df = row.to_frame().T
    elif isinstance(row, dict):
        df = pd.DataFrame([row])
    else:
        df = row
    if len(df) != 1:
        raise ValueError("top_drivers explains exactly one appointment")
    missing = [f for f in bundle["features"] if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    df = df.reset_index(drop=True)
    values, _ = shap_matrix(bundle, df, explainer)
    order = np.argsort(-np.abs(values[0]), kind="stable")[:n]
    out = []
    for i in order:
        feat = bundle["features"][i]
        v = df.at[0, feat]
        out.append(
            {
                "feature": feat,
                "value": v.item() if hasattr(v, "item") else v,
                "contribution": float(values[0, i]),
                "direction": "increases risk" if values[0, i] > 0 else "decreases risk",
            }
        )
    return out


def global_importance(values: np.ndarray, features: list[str]) -> list[dict[str, float]]:
    """Mean absolute SHAP value per feature, largest first.

    Args:
        values: Output of :func:`shap_matrix`.
        features: Feature names, in column order.

    Returns:
        List of ``{"feature", "mean_abs_shap"}`` dicts.
    """
    m = np.abs(values).mean(axis=0)
    return [
        {"feature": features[i], "mean_abs_shap": float(m[i])}
        for i in np.argsort(-m, kind="stable")
    ]


def plot_global_summary(
    bundle: dict[str, Any], df: pd.DataFrame, path: str | Path, max_display: int = 15
) -> Path:
    """Save a SHAP beeswarm summary plot for ``df``.

    Categorical features are drawn using their category codes for colour, so their colour
    scale is ordinal only; read them by position on the x-axis.

    Args:
        bundle: Model bundle.
        df: Rows to explain (a sample, not the test set).
        path: PNG output path.
        max_display: Number of features to show.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, _ = shap_matrix(bundle, df)
    X = gbm.prepare_features(df, bundle["levels"], bundle["features"])
    numeric = X.apply(lambda c: c.cat.codes if str(c.dtype) == "category" else c).astype(float)
    shap.summary_plot(
        values, numeric, feature_names=bundle["features"], max_display=max_display, show=False
    )
    fig = plt.gcf()
    fig.suptitle("SHAP summary (log-odds of raw no-show score)", fontsize=10)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """CLI: global summary plot and importance JSON from a seeded sample of ``val_a``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bundle, meta = load_artifact()
    val = load_slices()["val_a"]
    sample = val.sample(n=min(SAMPLE_SIZE, len(val)), random_state=SEED).reset_index(drop=True)
    values, base = shap_matrix(bundle, sample)
    plot = plot_global_summary(bundle, sample, PROJECT_ROOT / "docs" / "shap_summary.png")
    payload = {
        "model_version": meta["version"],
        "slice": "val_a",
        "n_sample": len(sample),
        "unit": "log-odds of raw model score; association, not causal effect",
        "base_value_log_odds": base,
        "mean_abs_shap": global_importance(values, bundle["features"]),
        "plot": str(plot.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "seed": SEED,
    }
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    top = [(d["feature"], round(d["mean_abs_shap"], 3)) for d in payload["mean_abs_shap"][:8]]
    logging.getLogger(__name__).info("Wrote %s\ntop: %s", path, top)


if __name__ == "__main__":
    main()
