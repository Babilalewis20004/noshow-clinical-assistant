"""Fairness audit: recall, precision and calibration gap by age group and gender.

Run at the frozen operating threshold (raw-score cut chosen on ``val_a``) with the frozen
calibrator (fitted on ``val_b``). This is *reporting*: nothing here feeds back into
training, thresholds or calibration. Group sizes can be small, so each metric carries a
seeded bootstrap 95% interval and a gap is only called out when intervals do not overlap.

"Calibration gap" = mean calibrated probability minus observed no-show rate in the group
(positive = the model over-predicts risk for the group, negative = under-predicts).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from noshow.config import METRICS_DIR, SEED, TARGET
from noshow.models import gbm
from noshow.models.artifact import load_artifact
from noshow.split import load_slices

METRICS_FILE = "fairness.json"
N_BOOT = 500
COARSE_AGE_BINS = [0, 18, 65, 200]
COARSE_AGE_LABELS = ["0-17", "18-64", "65+"]


def group_metrics(
    y: np.ndarray, flagged: np.ndarray, calibrated: np.ndarray
) -> dict[str, float | int]:
    """Point metrics for one group.

    Args:
        y: Binary labels.
        flagged: Boolean flags at the operating threshold.
        calibrated: Calibrated probabilities.

    Returns:
        Dict with ``n``, ``no_show_rate``, ``flag_rate``, ``recall``, ``precision``,
        ``mean_predicted``, ``calibration_gap`` and ``roc_auc`` (NaN-safe: ``None`` if the
        group has one class only).
    """
    tp = int((flagged & (y == 1)).sum())
    pos = int((y == 1).sum())
    n_flag = int(flagged.sum())
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "no_show_rate": float(y.mean()),
        "flag_rate": float(flagged.mean()),
        "recall": tp / pos if pos else float("nan"),
        "precision": tp / n_flag if n_flag else float("nan"),
        "mean_predicted": float(calibrated.mean()),
        "calibration_gap": float(calibrated.mean() - y.mean()),
        "roc_auc": float(roc_auc_score(y, calibrated)) if both else None,
    }


def bootstrap_ci(
    y: np.ndarray,
    flagged: np.ndarray,
    calibrated: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, list[float]]:
    """Seeded percentile bootstrap 95% intervals for recall, precision and calibration gap.

    Args:
        y: Binary labels.
        flagged: Boolean flags.
        calibrated: Calibrated probabilities.
        n_boot: Number of resamples.
        seed: RNG seed.

    Returns:
        Dict mapping metric name to ``[low, high]``.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    out: dict[str, list[float]] = {"recall": [], "precision": [], "calibration_gap": []}
    draws: dict[str, list[float]] = {k: [] for k in out}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, fb, cb = y[i], flagged[i], calibrated[i]
        pos, n_flag = (yb == 1).sum(), fb.sum()
        if pos:
            draws["recall"].append((fb & (yb == 1)).sum() / pos)
        if n_flag:
            draws["precision"].append((fb & (yb == 1)).sum() / n_flag)
        draws["calibration_gap"].append(cb.mean() - yb.mean())
    for k, v in draws.items():
        out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else []
    return out


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add the coarse age group used for the fairness table.

    Args:
        df: Frame with ``age``.

    Returns:
        Copy with an ``age_group`` column (0-17, 18-64, 65+).
    """
    out = df.copy()
    out["age_group"] = pd.cut(
        out["age"], bins=COARSE_AGE_BINS, labels=COARSE_AGE_LABELS, right=False
    ).astype(str)
    return out


def audit(df: pd.DataFrame, flagged: np.ndarray, calibrated: np.ndarray) -> dict[str, Any]:
    """Per-group metrics with confidence intervals and gap summaries.

    Args:
        df: Frame with the target, ``age``, ``age_band`` and ``gender``.
        flagged: Boolean flags aligned to ``df``.
        calibrated: Calibrated probabilities aligned to ``df``.

    Returns:
        Dict with ``overall``, ``groups`` (attribute -> group -> metrics+CI) and ``gaps``
        (attribute -> metric -> max-min spread and whether intervals separate the extremes).
    """
    df = add_groups(df).reset_index(drop=True)
    y = df[TARGET].to_numpy()
    result: dict[str, Any] = {"overall": group_metrics(y, flagged, calibrated), "groups": {}}
    for attr in ("age_group", "age_band", "gender"):
        result["groups"][attr] = {}
        for g, idx in df.groupby(attr, sort=True).indices.items():
            m = group_metrics(y[idx], flagged[idx], calibrated[idx])
            m["ci95"] = bootstrap_ci(y[idx], flagged[idx], calibrated[idx])
            result["groups"][attr][str(g)] = m
    result["gaps"] = {a: summarise_gaps(result["groups"][a]) for a in result["groups"]}
    return result


def summarise_gaps(groups: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Spread between the lowest and highest group per metric, and whether it is real.

    For ``calibration_gap`` the groups are ranked by the *absolute* gap, so the spread is
    how much worse the worst-calibrated group is than the best-calibrated one.

    Args:
        groups: Group name -> metrics (with ``ci95``), from :func:`audit`.

    Returns:
        Metric -> dict with ``spread``, ``low_group``, ``high_group`` and
        ``intervals_separate`` (True when the two groups' 95% intervals do not overlap).
    """
    out: dict[str, dict[str, Any]] = {}
    for metric in ("recall", "precision", "calibration_gap"):
        absolute = metric == "calibration_gap"
        vals = {
            g: abs(m[metric]) if absolute else m[metric]
            for g, m in groups.items()
            if not np.isnan(m[metric])
        }
        if len(vals) < 2:
            continue
        lo, hi = min(vals, key=vals.__getitem__), max(vals, key=vals.__getitem__)
        a, b = groups[lo]["ci95"][metric], groups[hi]["ci95"][metric]
        separate = bool(a and b and (a[1] < b[0] or b[1] < a[0]))
        out[metric] = {
            "spread": float(vals[hi] - vals[lo]),
            "low_group": lo,
            "high_group": hi,
            "intervals_separate": separate,
        }
    return out


def _clean(o: Any) -> Any:
    """Recursively turn NaN floats into ``None`` so the output is strict JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def main() -> None:
    """CLI: audit the frozen model on the test set (and val_a for reference)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bundle, meta = load_artifact()
    s = load_slices()
    payload: dict[str, Any] = {
        "model_version": meta["version"],
        "threshold_raw_score": bundle["threshold"],
        "calibrator": bundle["calibrator_name"],
        "definitions": {
            "calibration_gap": "mean calibrated probability minus observed rate "
            "(positive = over-predicts)",
            "ci95": f"seeded percentile bootstrap, {N_BOOT} resamples",
            "usage": "reporting only; nothing is tuned on these results",
        },
        "seed": SEED,
    }
    for name in ("test", "val_a"):
        df = s[name].reset_index(drop=True)
        raw = gbm.score(bundle["model"], df, bundle["levels"], bundle["features"])
        payload[name] = audit(df, raw >= bundle["threshold"], bundle["calibrator"].predict(raw))
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n", "utf-8")
    log = logging.getLogger(__name__)
    log.info("Wrote %s", path)
    for attr, groups in payload["test"]["groups"].items():
        for g, m in groups.items():
            log.info(
                "%-8s %-6s n=%5d recall=%.3f precision=%.3f gap=%+.3f",
                attr,
                g,
                m["n"],
                m["recall"],
                m["precision"],
                m["calibration_gap"],
            )


if __name__ == "__main__":
    main()
