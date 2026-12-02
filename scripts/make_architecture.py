"""Draw docs/architecture.png: ``python scripts/make_architecture.py``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"
COLORS = {
    "data": "#e8eef7",
    "model": "#e6f2e6",
    "serve": "#fdf1dc",
    "rag": "#f3e6f5",
    "ext": "#eeeeee",
}


def box(ax, x, y, w, h, text, kind, size=9):
    """Draw a labelled rounded box centred at (x, y)."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            fc=COLORS[kind],
            ec="#444444",
            lw=1,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


def arrow(ax, a, b, text="", dashed=False):
    """Draw an arrow from point a to point b with an optional label."""
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.1,
            color="#333333",
            linestyle="--" if dashed else "-",
        )
    )
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.16, text, ha="center", fontsize=7.5)


def main() -> None:
    """Render and save the diagram."""
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.1, 7.6)
    ax.axis("off")
    title = "No-show risk + clinical assistant: architecture"
    ax.text(6.5, 7.3, title, ha="center", fontsize=13, weight="bold")
    ax.text(
        6.5,
        6.95,
        "Decision support only, not diagnosis",
        ha="center",
        fontsize=9.5,
        color="#a00000",
    )

    ax.text(0.2, 6.5, "Offline: build the model (needs the Kaggle CSV)", fontsize=9, weight="bold")
    box(ax, 1.5, 5.7, 2.2, 0.9, "Kaggle CSV\ndata/raw (gitignored)", "ext")
    box(ax, 4.2, 5.7, 2.3, 0.9, "Clean + features\nno leakage tests", "data")
    box(ax, 6.9, 5.7, 2.3, 0.9, "Time-based split\nby appointment date", "data")
    box(ax, 9.6, 5.7, 2.5, 0.9, "LightGBM + Platt\n+ validated threshold", "model")
    box(ax, 12.0, 5.7, 1.7, 0.9, "Model artifact\nSHA-256 checked", "model", 8.5)
    for a, b in [(2.6, 3.05), (5.35, 5.75), (8.05, 8.35), (10.85, 11.15)]:
        arrow(ax, (a, 5.7), (b, 5.7))

    ax.text(0.2, 4.45, "Serving", fontsize=9, weight="bold")
    api = "FastAPI service\n/predict  /explain  /health\nSHAP drivers, notice on every reply"
    box(ax, 9.6, 3.6, 3.2, 1.1, api, "serve")
    arrow(ax, (12.0, 5.25), (10.9, 4.15), "mounted read-only")
    box(ax, 12.0, 2.2, 1.9, 0.9, "Prediction log\nJSONL, no identifiers", "serve", 8.5)
    box(ax, 11.0, 0.9, 2.4, 0.9, "PSI drift report\nJSON + HTML", "serve")
    arrow(ax, (10.9, 3.2), (12.0, 2.7))
    arrow(ax, (11.8, 1.75), (11.4, 1.35))

    ui = "Streamlit UI\nscenario form, risk bar,\ndrivers chart, permanent banner"
    box(ax, 4.2, 3.6, 3.4, 1.1, ui, "serve")
    arrow(ax, (5.95, 3.6), (8.0, 3.6), "HTTP only")
    ax.text(7.0, 3.1, "UI never loads the model", ha="center", fontsize=7.5, style="italic")

    ax.text(0.2, 2.65, "Guidance panel (runs in the UI process)", fontsize=9, weight="bold")
    guard = (
        "Guardrails + retrieval\nrefuse diagnosis / dosing /\npatient-specific; cite title + URL"
    )
    box(ax, 5.4, 1.75, 3.6, 1.0, guard, "rag", 8.5)
    arrow(ax, (5.4, 3.05), (5.4, 2.25))
    box(ax, 5.4, 0.45, 2.2, 0.7, "ChromaDB index\n(local volume)", "rag", 8.5)
    arrow(ax, (5.4, 1.25), (5.4, 0.8), "retrieve")
    box(ax, 1.5, 1.9, 2.3, 0.7, "5 public NICE pages\nfetched locally", "ext", 8.5)
    box(ax, 1.5, 0.6, 2.3, 0.7, "Ingest script\n(URL list only in repo)", "rag", 8.5)
    arrow(ax, (1.5, 1.55), (1.5, 0.95))
    arrow(ax, (2.65, 0.55), (4.3, 0.5), "build index")
    box(ax, 8.6, 1.2, 1.9, 0.7, "Optional local\nOllama (opt-in)", "ext", 8.5)
    arrow(ax, (7.2, 1.6), (7.65, 1.35), dashed=True)

    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
