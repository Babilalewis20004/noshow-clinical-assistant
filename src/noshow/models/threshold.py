"""Operating-threshold selection on the validation slice ``val_a``.

The threshold is a cut on the *raw* LightGBM score. Calibration is monotone, so it does
not change which appointments are flagged; the threshold therefore stays valid after
calibration. The test set is never read here.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve

from noshow.config import METRICS_DIR, PROJECT_ROOT, SEED, TARGET
from noshow.models import gbm
from noshow.split import load_slices

METRICS_FILE = "threshold.json"
RECALL_TARGET = 0.60
RECALL_TARGETS = (0.5, 0.6, 0.7)
TOP_FRACTIONS = (0.1, 0.2, 0.3)

RATIONALE = (
    "Reminders and outreach calls are limited by staff time, so the natural levers are the "
    "share of appointments flagged (workload) and the share of real no-shows reached "
    "(recall). The operating point is the highest score cut that still reaches a recall of "
    f"{RECALL_TARGET:.0%} on val_a, i.e. the smallest workload that reaches at least "
    f"{RECALL_TARGET:.0%} of the patients who go on to miss. Flagging triggers supportive "
    "actions only (reminders, transport help), so false alarms are cheap and missed "
    "no-shows are the costlier error. Precision stays low because the base rate is ~20%."
)


def flag_stats(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision, recall and flag rate when flagging ``proba >= threshold``.

    Args:
        y_true: Binary labels.
        proba: Scores.
        threshold: Score cut (inclusive).

    Returns:
        Dict with ``threshold``, ``precision``, ``recall``, ``flag_rate``, ``n_flagged``.
    """
    flag = proba >= threshold
    tp = int((flag & (y_true == 1)).sum())
    n_flag = int(flag.sum())
    pos = int((y_true == 1).sum())
    return {
        "threshold": float(threshold),
        "precision": tp / n_flag if n_flag else 0.0,
        "recall": tp / pos if pos else 0.0,
        "flag_rate": n_flag / len(proba),
        "n_flagged": n_flag,
    }


def threshold_for_recall(y_true: np.ndarray, proba: np.ndarray, target: float) -> float:
    """Highest score cut whose recall is at least ``target``.

    Args:
        y_true: Binary labels.
        proba: Scores.
        target: Required recall in (0, 1].

    Returns:
        The threshold (an observed score), flagging ``proba >= threshold``.

    Raises:
        ValueError: If ``target`` is outside (0, 1] or there are no positives.
    """
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    y_true = np.asarray(y_true)
    if not (y_true == 1).any():
        raise ValueError("No positive labels to compute recall")
    order = np.argsort(-proba, kind="stable")
    sorted_p = proba[order]
    recall = np.cumsum(y_true[order] == 1) / (y_true == 1).sum()
    # last position of each distinct score, so ties are flagged together
    ends = np.append(sorted_p[1:] != sorted_p[:-1], True)
    ok = np.flatnonzero(ends & (recall >= target - 1e-12))
    return float(sorted_p[ok[0]])


def threshold_for_top_fraction(proba: np.ndarray, fraction: float) -> float:
    """Score cut that flags roughly the top ``fraction`` of rows.

    Args:
        proba: Scores.
        fraction: Share to flag, in (0, 1].

    Returns:
        Threshold flagging ``proba >= threshold``.
    """
    k = max(1, int(np.ceil(fraction * len(proba))))
    return float(np.sort(proba)[::-1][k - 1])


def operating_table(y_true: np.ndarray, proba: np.ndarray) -> dict[str, list[dict[str, Any]]]:
    """Candidate operating points by recall target and by top-k% flagged.

    Args:
        y_true: Binary labels.
        proba: Scores.

    Returns:
        Dict with ``by_recall_target`` and ``by_top_fraction`` lists.
    """
    by_recall = [
        {"recall_target": t, **flag_stats(y_true, proba, threshold_for_recall(y_true, proba, t))}
        for t in RECALL_TARGETS
    ]
    by_top = [
        {"top_fraction": f, **flag_stats(y_true, proba, threshold_for_top_fraction(proba, f))}
        for f in TOP_FRACTIONS
    ]
    return {"by_recall_target": by_recall, "by_top_fraction": by_top}


def plot_pr_curve(
    y_true: np.ndarray, proba: np.ndarray, chosen: dict[str, float], path: str | Path
) -> Path:
    """Save the precision-recall curve with the chosen operating point marked.

    Args:
        y_true: Binary labels.
        proba: Scores.
        chosen: Output of :func:`flag_stats` for the chosen threshold.
        path: PNG output path.

    Returns:
        The path written.
    """
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    fig = Figure(figsize=(6, 4.5))
    ax = fig.subplots()
    ax.plot(rec, prec, color="#1f77b4", label=f"LightGBM (PR-AUC {ap:.3f})")
    ax.axhline(float(np.mean(y_true)), color="grey", ls="--", lw=1, label="No-skill (base rate)")
    ax.scatter(
        [chosen["recall"]],
        [chosen["precision"]],
        color="#d62728",
        zorder=3,
        label=(
            f"Chosen: recall {chosen['recall']:.2f}, precision {chosen['precision']:.2f}, "
            f"flags {chosen['flag_rate']:.0%}"
        ),
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall on validation slice val_a")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def fit_tuned_model(train, params: dict[str, Any]):
    """Fit the tuned LightGBM on ``train`` (shared by threshold, calibration, SHAP).

    Args:
        train: ``train_core`` frame.
        params: Chosen hyper-parameters.

    Returns:
        ``(model, levels)``.
    """
    return gbm.fit_model(train, params)


def main() -> None:
    """CLI: pick the threshold on val_a, write ``threshold.json`` and ``docs/pr_curve.png``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = json.loads((METRICS_DIR / gbm.METRICS_FILE).read_text(encoding="utf-8"))["tuning"][
        "chosen_params"
    ]
    slices = load_slices()
    model, levels = fit_tuned_model(slices["train_core"], params)
    val = slices["val_a"]
    y = val[TARGET].to_numpy()
    p = gbm.score(model, val, levels)
    t = threshold_for_recall(y, p, RECALL_TARGET)
    chosen = flag_stats(y, p, t)
    plot = plot_pr_curve(y, p, chosen, PROJECT_ROOT / "docs" / "pr_curve.png")
    payload = {
        "slice": "val_a",
        "n": len(val),
        "base_rate": float(y.mean()),
        "score": "raw LightGBM probability (uncalibrated; calibration is monotone)",
        "rule": f"highest score cut with recall >= {RECALL_TARGET} on val_a",
        "rationale": RATIONALE,
        "chosen": chosen,
        "candidates": operating_table(y, p),
        "lightgbm_params": params,
        "plot": str(plot.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "seed": SEED,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / METRICS_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logging.getLogger(__name__).info("Wrote %s\n%s", path, json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
