"""Render markdown tables from the saved metric JSON files (never from typed-in numbers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from noshow.config import METRICS_DIR

FAIRNESS_ROWS: list[tuple[str, str, str]] = [
    ("age_group", "0-17", "Age 0-17"),
    ("age_group", "18-64", "Age 18-64"),
    ("age_group", "65+", "Age 65+"),
    ("gender", "F", "Female"),
    ("gender", "M", "Male"),
]
FINE_AGE_ROWS: list[tuple[str, str, str]] = [
    ("age_band", b, f"Age {b}") for b in ("0-17", "18-34", "35-49", "50-64", "65+")
]


def load_metrics(name: str, metrics_dir: str | Path = METRICS_DIR) -> dict[str, Any]:
    """Read one metrics JSON file.

    Args:
        name: File name, e.g. ``"fairness.json"``.
        metrics_dir: Directory holding the metrics.

    Returns:
        Parsed JSON.
    """
    return json.loads((Path(metrics_dir) / name).read_text(encoding="utf-8"))


def _ci(ci: list[float], digits: int = 2) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "n/a"


def fairness_table(
    fairness: dict[str, Any],
    split: str = "test",
    rows: list[tuple[str, str, str]] | None = None,
    with_ci: bool = True,
) -> str:
    """Markdown fairness table for one split.

    Args:
        fairness: Parsed ``fairness.json``.
        split: ``"test"`` or ``"val_a"``.
        rows: ``(attribute, group, label)`` rows; defaults to the README groups.
        with_ci: Add 95% intervals under each metric.

    Returns:
        Markdown table.
    """
    rows = rows or FAIRNESS_ROWS
    head = "| Group | n | No-show rate | Flagged | Recall | Precision | Calibration gap |"
    lines = [head, "|---|---|---|---|---|---|---|"]
    for attr, group, label in rows:
        m = fairness[split]["groups"][attr][group]
        c = m["ci95"]
        rec, prec, gap = (
            (f"{m['recall']:.2f} {_ci(c['recall'])}"),
            (f"{m['precision']:.2f} {_ci(c['precision'])}"),
            (f"{m['calibration_gap']:+.3f} {_ci(c['calibration_gap'], 3)}"),
        )
        if not with_ci:
            rec, prec, gap = (
                f"{m['recall']:.2f}",
                f"{m['precision']:.2f}",
                f"{m['calibration_gap']:+.3f}",
            )
        lines.append(
            f"| {label} | {m['n']:,} | {m['no_show_rate']:.1%} | {m['flag_rate']:.1%} "
            f"| {rec} | {prec} | {gap} |"
        )
    return "\n".join(lines) + "\n"


def ablation_table(ablation: dict[str, Any], split: str = "test") -> str:
    """Markdown ablation table for one split.

    Args:
        ablation: Parsed ``ablation.json``.
        split: ``"test"`` or ``"val_a"``.

    Returns:
        Markdown table with metrics and differences versus the full model.
    """
    lines = [
        "| Variant | ROC-AUC | PR-AUC | Brier (raw) | Brier (cal.) | Recall @ thr. | "
        "Precision @ thr. | Flagged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    names = {
        "full": "Full model",
        "without_sms_received": "Without `sms_received`",
        "without_lead_ge_3d": "Without `lead_ge_3d`",
        "without_both": "Without both",
    }
    for key, label in names.items():
        v = ablation["variants"][key]
        m = v[split]
        d = v.get("difference_vs_full", {}).get(split)

        def cell(metric: str, digits: int, m=m, d=d) -> str:
            base = f"{m[metric]:.{digits}f}"
            return f"{base} ({d[metric]:+.{digits}f})" if d else base

        lines.append(
            f"| {label} | {cell('roc_auc', 3)} | {cell('pr_auc', 3)} "
            f"| {cell('brier_uncalibrated', 4)} | {cell('brier_calibrated', 4)} "
            f"| {cell('recall_at_threshold', 3)} | {cell('precision_at_threshold', 3)} "
            f"| {cell('flag_rate_at_threshold', 3)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI: print the fairness and ablation tables from the saved metrics."""
    fair = load_metrics("fairness.json")
    abl = load_metrics("ablation.json")
    print("## Fairness (test)\n")
    print(fairness_table(fair))
    print("## Fairness by fine age band (test)\n")
    print(fairness_table(fair, rows=FINE_AGE_ROWS))
    print("## Ablation (test; differences vs full in brackets)\n")
    print(ablation_table(abl, "test"))
    print("## Ablation (val_a)\n")
    print(ablation_table(abl, "val_a"))


if __name__ == "__main__":
    main()
