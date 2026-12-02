"""Probability calibration: isotonic vs Platt scaling, fitted on the calibration slice.

Slices used (all strictly later than ``train_core``, which fits the LightGBM model):

* ``val_b`` first day  -> fit both calibrators for the comparison
* ``val_b`` last day   -> held-out later day: Brier, log-loss and ECE before/after, winner
* ``val_a``            -> extra out-of-sample check (not used to fit or choose)

The winner is then refitted on all of ``val_b``. The test set is never read here.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from noshow.config import METRICS_DIR, PROJECT_ROOT, SEED, TARGET
from noshow.models import gbm
from noshow.split import load_slices, split_by_fraction

METRICS_FILE = "calibration.json"
EPS = 1e-6
TIE_TOLERANCE = 1e-4
"""Brier differences smaller than this are treated as a tie; Platt (simpler) wins ties."""


class Calibrator(Protocol):
    """Anything that maps raw scores to calibrated probabilities."""

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities for raw scores ``p``."""
        ...


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Platt scaling: logistic regression on the logit of the raw score."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit slope and intercept.

        Args:
            p: Raw scores.
            y: Binary labels.

        Returns:
            ``self``.
        """
        self._lr = LogisticRegression(C=1e6, max_iter=1000, random_state=SEED)
        self._lr.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Calibrated probabilities for raw scores ``p``."""
        return self._lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Isotonic regression (monotone step function), clipped outside the fitted range."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        """Fit the step function.

        Args:
            p: Raw scores.
            y: Binary labels.

        Returns:
            ``self``.
        """
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(np.asarray(p, dtype=float), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Calibrated probabilities for raw scores ``p``."""
        return self._iso.predict(np.asarray(p, dtype=float))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins.

    Args:
        y_true: Binary labels.
        proba: Predicted probabilities.
        n_bins: Number of bins.

    Returns:
        Weighted mean absolute gap between mean prediction and observed rate per bin.
    """
    y_true = np.asarray(y_true)
    order = np.argsort(proba, kind="stable")
    ece = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            ece += len(idx) / len(proba) * abs(proba[idx].mean() - y_true[idx].mean())
    return float(ece)


def calibration_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Brier, log-loss, ECE and mean prediction.

    Args:
        y_true: Binary labels.
        proba: Predicted probabilities.

    Returns:
        Metrics dict.
    """
    p = np.clip(proba, EPS, 1 - EPS)
    return {
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
        "ece": expected_calibration_error(y_true, p),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y_true)),
    }


def choose_winner(held_out: dict[str, dict[str, float]]) -> str:
    """Pick the calibrator with the lower held-out Brier; ties go to Platt.

    Args:
        held_out: Metrics keyed by ``isotonic`` and ``platt``.

    Returns:
        ``"isotonic"`` or ``"platt"``.
    """
    diff = held_out["platt"]["brier"] - held_out["isotonic"]["brier"]
    return "isotonic" if diff > TIE_TOLERANCE else "platt"


def make_calibrator(name: str) -> PlattCalibrator | IsotonicCalibrator:
    """Return an unfitted calibrator by name.

    Args:
        name: ``"platt"`` or ``"isotonic"``.

    Returns:
        Unfitted calibrator.

    Raises:
        ValueError: For an unknown name.
    """
    if name == "platt":
        return PlattCalibrator()
    if name == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unknown calibrator {name!r}")


def reliability_points(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-count reliability points.

    Args:
        y_true: Binary labels.
        proba: Predicted probabilities.
        n_bins: Number of bins.

    Returns:
        ``(mean_predicted, observed_rate)`` arrays, one entry per bin.
    """
    order = np.argsort(proba, kind="stable")
    parts = [i for i in np.array_split(order, n_bins) if len(i)]
    return (
        np.array([proba[i].mean() for i in parts]),
        np.array([np.asarray(y_true)[i].mean() for i in parts]),
    )


def plot_reliability(panels: list[dict[str, Any]], path: str | Path) -> Path:
    """Reliability diagram: raw vs isotonic vs Platt, one panel per evaluation set.

    Args:
        panels: Dicts with ``title``, ``y`` and ``scores`` (name -> probabilities).
        path: PNG output path.

    Returns:
        The path written.
    """
    fig = Figure(figsize=(5.5 * len(panels), 5))
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    colors = {"raw": "#7f7f7f", "isotonic": "#1f77b4", "platt": "#d62728"}
    for ax, panel in zip(axes, panels, strict=True):
        ax.plot([0, 0.6], [0, 0.6], "k--", lw=1, label="Perfect")
        for name, p in panel["scores"].items():
            x, y = reliability_points(panel["y"], p)
            ax.plot(x, y, marker="o", ms=4, color=colors[name], label=name)
        ax.set_xlabel("Mean predicted probability (equal-count deciles)")
        ax.set_ylabel("Observed no-show rate")
        ax.set_title(panel["title"], fontsize=10)
        ax.set_xlim(0, 0.6)
        ax.set_ylim(0, 0.6)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def run_comparison(model, levels, val_a: pd.DataFrame, val_b: pd.DataFrame) -> dict[str, Any]:
    """Compare isotonic and Platt and refit the winner on all of ``val_b``.

    Args:
        model: Fitted LightGBM (fit on ``train_core``).
        levels: Categorical levels used at fit time.
        val_a: Validation slice A (only used as an extra out-of-sample check).
        val_b: Calibration slice; its first days fit the comparison, its last day is held out.

    Returns:
        Dict with metrics, the winner name, the final fitted calibrator and plot panels.
    """
    b_fit, b_hold, hold_cut = split_by_fraction(val_b, 0.5)
    raw = {
        "fit_day": gbm.score(model, b_fit, levels),
        "held_out": gbm.score(model, b_hold, levels),
        "val_a": gbm.score(model, val_a, levels),
        "val_b": gbm.score(model, val_b, levels),
    }
    y = {
        "fit_day": b_fit[TARGET].to_numpy(),
        "held_out": b_hold[TARGET].to_numpy(),
        "val_a": val_a[TARGET].to_numpy(),
        "val_b": val_b[TARGET].to_numpy(),
    }
    trial = {n: make_calibrator(n).fit(raw["fit_day"], y["fit_day"]) for n in ("isotonic", "platt")}

    def table(split: str) -> dict[str, dict[str, float]]:
        out = {"raw": calibration_metrics(y[split], raw[split])}
        for name, cal in trial.items():
            out[name] = calibration_metrics(y[split], cal.predict(raw[split]))
        return out

    held = table("held_out")
    winner = choose_winner({k: held[k] for k in ("isotonic", "platt")})
    final = make_calibrator(winner).fit(raw["val_b"], y["val_b"])
    val_a_check = {"raw": calibration_metrics(y["val_a"], raw["val_a"])}
    val_a_check[winner] = calibration_metrics(y["val_a"], final.predict(raw["val_a"]))
    return {
        "comparison_fit": {
            "fit_slice": f"val_b before {hold_cut.date()}",
            "n_fit": len(b_fit),
            "held_out_slice": f"val_b from {hold_cut.date()}",
            "n_held_out": len(b_hold),
        },
        "held_out": held,
        "winner": winner,
        "winner_rule": (
            f"lower Brier on the held-out later day; differences under {TIE_TOLERANCE} "
            "count as a tie and go to Platt (fewer parameters)"
        ),
        "final_calibrator_fit_slice": "all of val_b",
        "n_final_fit": len(val_b),
        "val_a_out_of_sample_check": val_a_check,
        "calibrator": final,
        "panels": [
            {
                "title": f"Held-out later day of val_b (n={len(b_hold)})",
                "y": y["held_out"],
                "scores": {
                    "raw": raw["held_out"],
                    **{n: c.predict(raw["held_out"]) for n, c in trial.items()},
                },
            },
        ],
    }


def main() -> None:
    """CLI: compare calibrators, write ``calibration.json`` and ``docs/reliability.png``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = json.loads((METRICS_DIR / gbm.METRICS_FILE).read_text(encoding="utf-8"))["tuning"][
        "chosen_params"
    ]
    s = load_slices()
    model, levels = gbm.fit_model(s["train_core"], params)
    res = run_comparison(model, levels, s["val_a"], s["val_b"])
    plot = plot_reliability(res.pop("panels"), PROJECT_ROOT / "docs" / "reliability.png")
    res.pop("calibrator")
    res["plot"] = str(plot.relative_to(PROJECT_ROOT)).replace("\\", "/")
    res["seed"] = SEED
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    logging.getLogger(__name__).info(
        "Wrote %s\n%s", path, json.dumps({k: res[k] for k in ("held_out", "winner")}, indent=2)
    )


if __name__ == "__main__":
    main()
