"""Logistic regression baseline: train on the train split, evaluate once on the test split."""

from __future__ import annotations

import json
import logging
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from noshow.config import METRICS_DIR, SEED, TARGET
from noshow.features.build import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from noshow.split import MANIFEST_FILE, load_splits

DEFAULT_THRESHOLD = 0.5
TOP_FRACTION = 0.2
METRICS_FILE = "baseline.json"


def build_pipeline() -> Pipeline:
    """Preprocessing + logistic regression.

    Numeric features are standardised; categoricals are one-hot encoded with unseen
    categories ignored (new neighbourhoods at test time). No class weighting is used so
    predicted probabilities stay on the natural scale ahead of calibration work.

    Returns:
        Unfitted sklearn ``Pipeline``.
    """
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def _precision_recall(y_true: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, flagged, zero_division=0)),
        "recall": float(recall_score(y_true, flagged, zero_division=0)),
        "n_flagged": int(flagged.sum()),
    }


def evaluate(y_true: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    """Compute ranking, calibration and thresholded metrics.

    Thresholded numbers are *provisional operating points*, not tuned. The threshold
    selection (issue #8) is a Sprint 2 task.

    Args:
        y_true: Binary labels.
        proba: Predicted no-show probabilities.

    Returns:
        JSON-serialisable dict with ROC-AUC, PR-AUC, Brier (uncalibrated), precision/recall at
        a fixed 0.5 threshold, precision/recall when flagging the top 20% highest scores, and
        the base rate.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    n_top = int(np.ceil(TOP_FRACTION * len(proba)))
    top_idx = np.argsort(-proba, kind="stable")[:n_top]
    top_flag = np.zeros(len(proba), dtype=bool)
    top_flag[top_idx] = True
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier_uncalibrated": float(brier_score_loss(y_true, proba)),
        "at_threshold_0.5": {
            "threshold": DEFAULT_THRESHOLD,
            **_precision_recall(y_true, proba >= DEFAULT_THRESHOLD),
        },
        "at_top_20pct_flagged": {
            "top_fraction": TOP_FRACTION,
            **_precision_recall(y_true, top_flag),
        },
        "base_rate": float(y_true.mean()),
        "reference_brier_constant_base_rate": float(
            brier_score_loss(y_true, np.full(len(y_true), y_true.mean()))
        ),
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    """Fit the baseline on ``train`` and evaluate on ``test``.

    The test set is used for evaluation only; nothing is tuned on it.

    Args:
        train: Training feature table.
        test: Test feature table (strictly later in time).

    Returns:
        ``(fitted_pipeline, metrics)``.
    """
    pipe = build_pipeline()
    pipe.fit(train[FEATURES], train[TARGET])
    proba = pipe.predict_proba(test[FEATURES])[:, 1]
    metrics = {
        "model": "logistic_regression_baseline",
        "n_train": len(train),
        "n_test": len(test),
        "features": FEATURES,
        "test": evaluate(test[TARGET].to_numpy(), proba),
    }
    return pipe, metrics


def save_metrics(
    metrics: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    out_dir: str | Path = METRICS_DIR,
) -> Path:
    """Write metrics (plus split and environment info) to ``baseline.json``.

    Args:
        metrics: Output of :func:`train_and_evaluate`.
        manifest: Split manifest to embed, if available.
        out_dir: Directory for the JSON file.

    Returns:
        Path of the written file.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        **metrics,
        "split": manifest,
        "seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    path = out / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """CLI: read saved splits, train the baseline, write ``reports/metrics/baseline.json``."""
    from noshow.config import PROCESSED_DIR

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train, test = load_splits()
    manifest = json.loads((PROCESSED_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))
    _, metrics = train_and_evaluate(train, test)
    path = save_metrics(metrics, manifest)
    logging.getLogger(__name__).info("Wrote %s\n%s", path, json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
