"""Drift report: PSI of logged inputs against the training reference.

Scheduled use (cron, Task Scheduler, CI)::

    python -m noshow.monitoring.report --log logs/predictions.jsonl

Writes ``reports/drift/drift_report.json`` and ``.html``. Exit code 0 = ok or not enough
data, 1 = a feature's PSI reached ``--fail-above``.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from noshow.api.prediction_log import read_log
from noshow.config import PROJECT_ROOT
from noshow.monitoring.psi import MAJOR, MODERATE, feature_psi, interpret
from noshow.monitoring.reference import REFERENCE_FILE

DRIFT_DIR = PROJECT_ROOT / "reports" / "drift"
MIN_ROWS = 200
SIM_BANNER = (
    "SIMULATED DRIFT DEMO. These inputs were artificially shifted to show what the report "
    "looks like. This is not real drift and says nothing about the model in use."
)


def build_report(
    current: pd.DataFrame,
    reference: dict[str, Any],
    min_rows: int = MIN_ROWS,
    simulated: bool = False,
    note: str = "",
) -> dict[str, Any]:
    """Compute PSI per feature.

    Args:
        current: Logged (or simulated) model inputs, one row per prediction.
        reference: Output of :func:`noshow.monitoring.psi.build_reference` (or its JSON).
        min_rows: Below this many rows PSI is not reported (too noisy).
        simulated: Mark the report as a simulated-drift demo.
        note: Free-text description (e.g. what was shifted).

    Returns:
        JSON-serialisable report dict.
    """
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "simulated": simulated,
        "banner": SIM_BANNER if simulated else "",
        "note": note,
        "reference_rows": reference["n_rows"],
        "current_rows": len(current),
        "min_rows": min_rows,
        "reading_guide": f"PSI < {MODERATE} stable, < {MAJOR} moderate shift, otherwise major "
        "shift: a common convention, not a statistical or clinical test.",
        "features": [],
    }
    if len(current) < min_rows:
        report["status"] = "insufficient_data"
        report["max_psi"] = None
        return report
    rows = []
    for name, profile in reference["features"].items():
        if name in current.columns:
            v = feature_psi(profile, current[name])
            rows.append({"feature": name, "psi": v, "reading": interpret(v)})
    rows.sort(key=lambda r: -r["psi"])
    report["features"] = rows
    report["max_psi"] = rows[0]["psi"] if rows else None
    report["status"] = "ok"
    return report


def to_html(report: dict[str, Any]) -> str:
    """Render a self-contained HTML page for a report.

    Args:
        report: Output of :func:`build_report`.

    Returns:
        HTML string.
    """
    e = html.escape
    banner = (
        '<p style="background:#fde68a;border:2px solid #b45309;padding:10px;font-weight:bold">'
        f"{e(report['banner'])}</p>"
        if report["simulated"]
        else ""
    )
    if report["status"] == "insufficient_data":
        body = (
            f"<p>Only {report['current_rows']} logged predictions; at least "
            f"{report['min_rows']} are needed. No PSI reported.</p>"
        )
    else:
        top = max((r["psi"] for r in report["features"]), default=0.0) or 1.0
        rows = "".join(
            f"<tr><td>{e(r['feature'])}</td><td>{r['psi']:.3f}</td><td>{e(r['reading'])}</td>"
            f'<td><div style="background:#4b6cb7;height:10px;width:{100 * r["psi"] / top:.0f}%">'
            "</div></td></tr>"
            for r in report["features"]
        )
        body = (
            f"<table><tr><th>Feature</th><th>PSI</th><th>Reading</th><th></th></tr>{rows}</table>"
        )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Drift report</title>"
        "<style>body{font-family:sans-serif;max-width:800px;margin:2em auto}"
        "td,th{padding:4px 10px;text-align:left}td:last-child{width:200px}</style></head><body>"
        f"<h1>Input drift report</h1>{banner}"
        "<p><b>Decision support only.</b> Compares logged model inputs with the training "
        f"distribution ({report['reference_rows']} rows).</p>"
        f"<p>Generated {e(report['generated_at'])}; {report['current_rows']} current rows.</p>"
        f"<p>{e(report['note'])}</p>{body}<p><small>{e(report['reading_guide'])}</small></p>"
        "</body></html>"
    )


def write_report(report: dict[str, Any], out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save ``<stem>.json`` and ``<stem>.html``.

    Args:
        report: Output of :func:`build_report`.
        out_dir: Directory (created if needed).
        stem: File name without extension.

    Returns:
        ``(json_path, html_path)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, hp = out_dir / f"{stem}.json", out_dir / f"{stem}.html"
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    hp.write_text(to_html(report), encoding="utf-8")
    return jp, hp


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        Exit code: 1 if any PSI reaches ``--fail-above``, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default=str(PROJECT_ROOT / "logs" / "predictions.jsonl"))
    ap.add_argument("--reference", default=str(REFERENCE_FILE))
    ap.add_argument("--out-dir", default=str(DRIFT_DIR))
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    ap.add_argument("--fail-above", type=float, default=MAJOR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger(__name__)

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    records = read_log(args.log)
    current = pd.DataFrame([r["features"] for r in records])
    report = build_report(current, reference, args.min_rows)
    jp, hp = write_report(report, Path(args.out_dir), "drift_report")
    log.info("Wrote %s and %s (status=%s, max_psi=%s)", jp, hp, report["status"], report["max_psi"])
    if report["max_psi"] is not None and report["max_psi"] >= args.fail_above:
        log.warning("Drift alert: max PSI %.3f >= %.3f", report["max_psi"], args.fail_above)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
