"""LightGBM model with small, seeded, time-aware hyper-parameter search.

Tuning uses only ``train_core`` (expanding-window CV over whole appointment days). The
tuned model and the baseline are compared on ``val_a``. The test set is never read here.
"""

from __future__ import annotations

import json
import logging
import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from noshow.config import METRICS_DIR, PROCESSED_DIR, PROJECT_ROOT, SEED, TARGET
from noshow.features.build import CATEGORICAL_FEATURES, FEATURES
from noshow.models import baseline
from noshow.split import MANIFEST_FILE, load_slices

METRICS_FILE = "gbm.json"
N_SPLITS = 4
N_CONFIGS = 20

SEARCH_SPACE: dict[str, list[Any]] = {
    "num_leaves": [7, 15, 31, 63],
    "learning_rate": [0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400],
    "min_child_samples": [20, 50, 100, 200],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
}
"""Discrete grid; the search samples ``N_CONFIGS`` points from it with a seeded RNG."""


def category_levels(df: pd.DataFrame, cats: list[str] = CATEGORICAL_FEATURES) -> dict[str, list]:
    """Record the sorted category levels seen in ``df`` for each categorical feature.

    Args:
        df: Training frame.
        cats: Categorical feature names.

    Returns:
        Mapping feature -> list of levels (strings).
    """
    return {c: sorted(df[c].astype(str).unique().tolist()) for c in cats}


def prepare_features(
    df: pd.DataFrame,
    levels: dict[str, list],
    features: list[str] = FEATURES,
) -> pd.DataFrame:
    """Select model features and give categoricals a fixed set of levels.

    Levels unseen at training time become missing (LightGBM treats them as a missing
    category), so scoring never fails on a new neighbourhood.

    Args:
        df: Feature table.
        levels: Output of :func:`category_levels`.
        features: Feature subset to use (ablations pass fewer).

    Returns:
        A new frame with only ``features``.
    """
    out = df[features].copy()
    for c in features:
        if c in levels:
            s = out[c].astype(str)
            out[c] = s.where(s.isin(levels[c])).astype(pd.CategoricalDtype(levels[c]))
        else:
            out[c] = pd.to_numeric(out[c])  # e.g. object dtype after Series.to_frame().T
    return out


def day_forward_splits(
    days: pd.Series, n_splits: int = N_SPLITS
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window time splits that never cut a day in half.

    Unique days are cut into ``n_splits + 1`` consecutive blocks of roughly equal row
    counts. Fold ``i`` trains on blocks ``0..i`` and validates on block ``i + 1``.

    Args:
        days: Appointment day per row (any order).
        n_splits: Number of folds.

    Yields:
        ``(train_positions, validation_positions)`` integer index arrays.

    Raises:
        ValueError: If there are fewer unique days than blocks.
    """
    day = pd.to_datetime(days).dt.normalize().reset_index(drop=True)
    counts = day.value_counts().sort_index()
    if len(counts) < n_splits + 1:
        raise ValueError("Not enough distinct days for the requested number of splits")
    share = counts.cumsum() / counts.sum()
    block = np.minimum((share.shift(fill_value=0) * (n_splits + 1)).astype(int), n_splits)
    row_block = day.map(block).to_numpy()
    for i in range(n_splits):
        yield np.flatnonzero(row_block <= i), np.flatnonzero(row_block == i + 1)


def sample_configs(n: int = N_CONFIGS, seed: int = SEED) -> list[dict[str, Any]]:
    """Draw ``n`` distinct configurations from :data:`SEARCH_SPACE` with a seeded RNG.

    Args:
        n: Number of configs.
        seed: RNG seed.

    Returns:
        List of parameter dicts.
    """
    rng = np.random.default_rng(seed)
    seen: set[tuple] = set()
    configs: list[dict[str, Any]] = []
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items()}
        key = tuple(cfg.values())
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def make_model(params: dict[str, Any]) -> lgb.LGBMClassifier:
    """Build a deterministic LightGBM classifier.

    No class weighting is used so probabilities stay on the natural scale.

    Args:
        params: Hyper-parameters from the search space.

    Returns:
        Unfitted classifier.
    """
    return lgb.LGBMClassifier(
        objective="binary",
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
        **params,
    )


def fit_model(
    train: pd.DataFrame,
    params: dict[str, Any],
    features: list[str] = FEATURES,
    levels: dict[str, list] | None = None,
) -> tuple[lgb.LGBMClassifier, dict[str, list]]:
    """Fit LightGBM on ``train``.

    Args:
        train: Training frame with the target.
        params: Hyper-parameters.
        features: Feature subset.
        levels: Categorical levels; derived from ``train`` if omitted.

    Returns:
        ``(fitted_model, levels)``.
    """
    levels = levels or category_levels(train)
    model = make_model(params)
    model.fit(prepare_features(train, levels, features), train[TARGET])
    return model, levels


def score(model: lgb.LGBMClassifier, df: pd.DataFrame, levels: dict[str, list], features=FEATURES):
    """Predicted no-show probabilities for ``df``.

    Args:
        model: Fitted classifier.
        df: Frame containing ``features``.
        levels: Categorical levels used at fit time.
        features: Feature subset used at fit time.

    Returns:
        1-D array of probabilities.
    """
    return model.predict_proba(prepare_features(df, levels, features))[:, 1]


def basic_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """ROC-AUC, PR-AUC and raw Brier score.

    Args:
        y_true: Binary labels.
        proba: Predicted probabilities.

    Returns:
        Dict with ``roc_auc``, ``pr_auc``, ``brier_uncalibrated``.
    """
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier_uncalibrated": float(brier_score_loss(y_true, proba)),
    }


def cross_validate(
    train: pd.DataFrame, params: dict[str, Any], levels: dict[str, list]
) -> dict[str, Any]:
    """Time-aware CV score of one configuration on ``train``.

    Args:
        train: ``train_core`` frame.
        params: Hyper-parameters.
        levels: Categorical levels (from the whole of ``train``).

    Returns:
        Dict with per-fold and mean PR-AUC / ROC-AUC.
    """
    X = prepare_features(train, levels)
    y = train[TARGET].to_numpy()
    pr, roc = [], []
    for tr, va in day_forward_splits(train["appointment_day"]):
        m = make_model(params).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        pr.append(float(average_precision_score(y[va], p)))
        roc.append(float(roc_auc_score(y[va], p)))
    return {
        "params": params,
        "cv_pr_auc": pr,
        "cv_roc_auc": roc,
        "mean_cv_pr_auc": float(np.mean(pr)),
        "mean_cv_roc_auc": float(np.mean(roc)),
    }


def tune(train: pd.DataFrame, n_configs: int = N_CONFIGS) -> list[dict[str, Any]]:
    """Run the seeded random search, ranked by mean CV PR-AUC (best first).

    Args:
        train: ``train_core`` frame.
        n_configs: Number of configurations to try.

    Returns:
        List of :func:`cross_validate` results, sorted best first.
    """
    levels = category_levels(train)
    results = [cross_validate(train, cfg, levels) for cfg in sample_configs(n_configs)]
    return sorted(results, key=lambda r: r["mean_cv_pr_auc"], reverse=True)


def compare_on_validation(
    train: pd.DataFrame, val: pd.DataFrame, best_params: dict[str, Any]
) -> dict[str, Any]:
    """Fit the tuned LightGBM and the baseline on ``train``; score both on ``val``.

    Args:
        train: ``train_core`` frame.
        val: ``val_a`` frame.
        best_params: Chosen hyper-parameters.

    Returns:
        Dict with validation metrics for ``logistic_regression`` and ``lightgbm``.
    """
    y = val[TARGET].to_numpy()
    pipe = baseline.build_pipeline().fit(train[FEATURES], train[TARGET])
    base_p = pipe.predict_proba(val[FEATURES])[:, 1]
    model, levels = fit_model(train, best_params)
    gbm_p = score(model, val, levels)
    return {
        "base_rate": float(y.mean()),
        "reference_brier_constant_base_rate": float(
            brier_score_loss(y, np.full(len(y), train[TARGET].mean()))
        ),
        "logistic_regression": basic_metrics(y, base_p),
        "lightgbm": basic_metrics(y, gbm_p),
    }


def comparison_table(validation: dict[str, Any]) -> str:
    """Markdown results table (validation slice) built from saved metrics.

    Args:
        validation: The ``validation`` block of ``gbm.json``.

    Returns:
        Markdown table string.
    """
    rows = ["| Model | ROC-AUC | PR-AUC | Brier (raw) |", "|---|---|---|---|"]
    for key, name in (("logistic_regression", "Logistic regression"), ("lightgbm", "LightGBM")):
        m = validation[key]
        rows.append(
            f"| {name} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['brier_uncalibrated']:.4f} |"
        )
    return "\n".join(rows) + "\n"


def save_metrics(payload: dict[str, Any], out_dir: str | Path = METRICS_DIR) -> Path:
    """Write ``gbm.json`` with environment info.

    Args:
        payload: Metrics dict.
        out_dir: Output directory.

    Returns:
        Path written.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        **payload,
        "seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    path = out / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """CLI: tune on train_core, compare with the baseline on val_a, write ``gbm.json``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger(__name__)
    slices = load_slices()
    train, val_a = slices["train_core"], slices["val_a"]
    manifest = json.loads((PROCESSED_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))
    results = tune(train)
    best = results[0]["params"]
    comparison = compare_on_validation(train, val_a, best)
    path = save_metrics(
        {
            "model": "lightgbm",
            "tuning": {
                "method": f"random search, {N_CONFIGS} configs, expanding-window CV over whole "
                f"days ({N_SPLITS} folds) on train_core; ranked by mean CV PR-AUC",
                "search_space": SEARCH_SPACE,
                "n_configs": N_CONFIGS,
                "results_best_first": results,
                "chosen_params": best,
            },
            "validation_slice": "val_a",
            "n_train_core": len(train),
            "n_val_a": len(val_a),
            "features": FEATURES,
            "validation": comparison,
            "split": {k: manifest[k] for k in ("cutoff_date", "val_cutoff_date", "slices")},
        }
    )
    doc = PROJECT_ROOT / "docs" / "model_comparison.md"
    doc.write_text(
        "# Model comparison (validation slice val_a)\n\n"
        "Both models fit on `train_core`, scored on `val_a`. Test set not used.\n"
        "Brier is raw (uncalibrated); a constant base-rate predictor scores "
        f"{comparison['reference_brier_constant_base_rate']:.4f}.\n\n"
        + comparison_table(comparison)
        + f"\nChosen LightGBM params: `{json.dumps(best)}`. Full CV results in "
        "`reports/metrics/gbm.json`.\n",
        encoding="utf-8",
    )
    log.info("Wrote %s\nchosen=%s\n%s", path, best, json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
