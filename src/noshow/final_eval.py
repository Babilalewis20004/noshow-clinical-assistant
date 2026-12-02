"""Final test-set evaluation of the frozen model, for the README and model card.

Run once, after the hyper-parameters, threshold, calibrator and feature set are fixed. The
test set is used for reporting only. A like-for-like logistic-regression reference is
refitted on ``train_core`` and given the same treatment (its own recall-0.60 threshold on
``val_a``, its own Platt calibrator on ``val_b``) so both models see the same data. The
Sprint 1 baseline (fitted on the whole training period) stays in ``baseline.json``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from noshow.config import METRICS_DIR, SEED, TARGET
from noshow.features.build import FEATURES
from noshow.models import baseline, calibrate, gbm
from noshow.models.artifact import load_artifact
from noshow.models.threshold import RECALL_TARGET, flag_stats, threshold_for_recall
from noshow.split import load_slices

METRICS_FILE = "final_test.json"


def evaluate_scores(
    y: np.ndarray, raw: np.ndarray, calibrated: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Ranking, calibration and thresholded metrics for one set of scores.

    Args:
        y: Binary labels.
        raw: Raw scores.
        calibrated: Calibrated probabilities (same ranking as ``raw``).
        threshold: Raw-score cut for flagging.

    Returns:
        Dict with ROC-AUC, PR-AUC, raw and calibrated Brier, log-loss and operating point.
    """
    m = gbm.basic_metrics(y, raw)
    cal = calibrate.calibration_metrics(y, calibrated)
    m["brier_calibrated"] = cal["brier"]
    m["ece_calibrated"] = cal["ece"]
    m["ece_raw"] = calibrate.calibration_metrics(y, raw)["ece"]
    m["at_threshold"] = flag_stats(y, raw, threshold)
    m["base_rate"] = float(y.mean())
    m["reference_brier_constant_base_rate"] = float(np.mean((y.mean() - y) ** 2))
    return m


def logistic_reference(slices: dict[str, pd.DataFrame], calibrator_name: str) -> dict[str, Any]:
    """Logistic regression on ``train_core`` with the same threshold and calibration recipe.

    Args:
        slices: Output of :func:`noshow.split.load_slices`.
        calibrator_name: Calibrator type used for the main model.

    Returns:
        Test metrics for the reference model.
    """
    train = slices["train_core"]
    pipe = baseline.build_pipeline().fit(train[FEATURES], train[TARGET])
    raw = {k: pipe.predict_proba(slices[k][FEATURES])[:, 1] for k in ("val_a", "val_b", "test")}
    y = {k: slices[k][TARGET].to_numpy() for k in raw}
    thr = threshold_for_recall(y["val_a"], raw["val_a"], RECALL_TARGET)
    cal = calibrate.make_calibrator(calibrator_name).fit(raw["val_b"], y["val_b"])
    out = evaluate_scores(y["test"], raw["test"], cal.predict(raw["test"]), thr)
    out["threshold_from_val_a"] = thr
    return out


def main() -> None:
    """CLI: write ``reports/metrics/final_test.json``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bundle, meta = load_artifact()
    s = load_slices()
    test = s["test"]
    y = test[TARGET].to_numpy()
    raw = gbm.score(bundle["model"], test, bundle["levels"], bundle["features"])
    lgbm = evaluate_scores(y, raw, bundle["calibrator"].predict(raw), bundle["threshold"])
    payload = {
        "slice": "test",
        "n": len(test),
        "date_range": [
            str(test["appointment_day"].min().date()),
            str(test["appointment_day"].max().date()),
        ],
        "usage": "final reporting only; never used for tuning, thresholds or calibration",
        "operating_point": f"raw-score cut with recall >= {RECALL_TARGET} on val_a",
        "model_version": meta["version"],
        "calibrator": bundle["calibrator_name"],
        "lightgbm": lgbm,
        "logistic_regression_like_for_like": logistic_reference(s, bundle["calibrator_name"]),
        "seed": SEED,
    }
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logging.getLogger(__name__).info(
        "Wrote %s\nlightgbm=%s\nlogreg=%s",
        path,
        {k: v for k, v in lgbm.items() if k != "at_threshold"},
        {
            k: v
            for k, v in payload["logistic_regression_like_for_like"].items()
            if k != "at_threshold"
        },
    )


if __name__ == "__main__":
    main()
