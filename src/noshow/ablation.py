"""Ablation: how much do ``sms_received`` and ``lead_ge_3d`` matter?

Each variant re-fits the *same tuned hyper-parameters* (no new search) on ``train_core``
without the dropped features, picks its own recall-60% threshold on ``val_a`` and fits its
own calibrator on ``val_b``, exactly as for the full model. Metrics are then reported on
``val_a`` and on the test set. This is a sensitivity analysis; the feature decision
(keep both, see ``docs/features.md``) was made before and is not revisited from test
numbers.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from noshow.config import METRICS_DIR, SEED, TARGET
from noshow.features.build import FEATURES
from noshow.models import calibrate, gbm
from noshow.models.threshold import RECALL_TARGET, flag_stats, threshold_for_recall
from noshow.split import load_slices

METRICS_FILE = "ablation.json"
VARIANTS: dict[str, list[str]] = {
    "full": [],
    "without_sms_received": ["sms_received"],
    "without_lead_ge_3d": ["lead_ge_3d"],
    "without_both": ["sms_received", "lead_ge_3d"],
}


def run_variant(
    slices: dict[str, pd.DataFrame],
    params: dict[str, Any],
    dropped: list[str],
    calibrator_name: str,
) -> dict[str, Any]:
    """Fit and evaluate one feature set.

    Args:
        slices: Output of :func:`noshow.split.load_slices`.
        params: Tuned LightGBM hyper-parameters (not re-searched).
        dropped: Features to remove.
        calibrator_name: ``"platt"`` or ``"isotonic"``, same as the full model.

    Returns:
        Dict with the feature list and metrics on ``val_a`` and ``test``.
    """
    feats = [f for f in FEATURES if f not in dropped]
    levels = gbm.category_levels(slices["train_core"])
    model, _ = gbm.fit_model(slices["train_core"], params, feats, levels)
    raw = {k: gbm.score(model, slices[k], levels, feats) for k in ("val_a", "val_b", "test")}
    y = {k: slices[k][TARGET].to_numpy() for k in raw}
    thr = threshold_for_recall(y["val_a"], raw["val_a"], RECALL_TARGET)
    cal = calibrate.make_calibrator(calibrator_name).fit(raw["val_b"], y["val_b"])
    out: dict[str, Any] = {"features": feats, "dropped": dropped, "threshold_from_val_a": thr}
    for k in ("val_a", "test"):
        m = gbm.basic_metrics(y[k], raw[k])
        m["brier_calibrated"] = float(np.mean((cal.predict(raw[k]) - y[k]) ** 2))
        stats = flag_stats(y[k], raw[k], thr)
        m.update(
            recall_at_threshold=stats["recall"],
            precision_at_threshold=stats["precision"],
            flag_rate_at_threshold=stats["flag_rate"],
        )
        out[k] = m
    return out


def run_ablation(
    slices: dict[str, pd.DataFrame], params: dict[str, Any], calibrator_name: str
) -> dict[str, Any]:
    """Run every variant and attach differences versus the full model.

    Args:
        slices: Output of :func:`noshow.split.load_slices`.
        params: Tuned LightGBM hyper-parameters.
        calibrator_name: Calibrator type of the full model.

    Returns:
        Dict of variant results; each non-full variant has ``difference_vs_full`` (variant
        minus full) for ``val_a`` and ``test``.
    """
    results = {n: run_variant(slices, params, d, calibrator_name) for n, d in VARIANTS.items()}
    full = results["full"]
    for name, res in results.items():
        if name == "full":
            continue
        res["difference_vs_full"] = {
            k: {m: res[k][m] - full[k][m] for m in res[k]} for k in ("val_a", "test")
        }
    return results


def main() -> None:
    """CLI: write ``reports/metrics/ablation.json``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = json.loads((METRICS_DIR / gbm.METRICS_FILE).read_text(encoding="utf-8"))["tuning"][
        "chosen_params"
    ]
    cal_name = json.loads((METRICS_DIR / calibrate.METRICS_FILE).read_text(encoding="utf-8"))[
        "winner"
    ]
    results = run_ablation(load_slices(), params, cal_name)
    payload = {
        "note": "Same tuned params, no re-search. Each variant has its own recall-60% "
        "threshold (val_a) and calibrator (val_b). test is reporting only.",
        "calibrator": cal_name,
        "recall_target": RECALL_TARGET,
        "variants": results,
        "seed": SEED,
    }
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log = logging.getLogger(__name__)
    log.info("Wrote %s", path)
    for n, r in results.items():
        t = r["test"]
        log.info(
            "%-22s test ROC %.4f PR %.4f Brier raw %.4f cal %.4f recall %.3f",
            n,
            t["roc_auc"],
            t["pr_auc"],
            t["brier_uncalibrated"],
            t["brier_calibrated"],
            t["recall_at_threshold"],
        )


if __name__ == "__main__":
    main()
