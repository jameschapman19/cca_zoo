"""Plot the row-anchored head against its control and version 0 on flow tasks.

Panels 1 and 2: excess nats per cell over the exact density, for whole held-out
rows and for the second view given the first, against context size, for every
model and the copula. Panel 3: how much the four-component mixture gains over
one Gaussian, for the anchored head (over its control) and for version 0's
column head (K = 4 over K = 1), with the ceiling: the most four components
can gain on whole rows given unlimited data. All average over view widths.

Run: python plot_anchored.py eval/evaluation.json mixture_ceiling.json out.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from plot_joint import GRID, INK, MUTED, ROWS, SERIES, WIDTHS, labels, style

MODELS = {
    "anchored": ("anchored K = 4", SERIES[0]),
    "ctrlK1": ("control K = 1", SERIES[1]),
    "v0K4": ("v0 K = 4", SERIES[2]),
    "v0K1": ("v0 K = 1", SERIES[3]),
}


def mean(cells: dict, name: str, metric: str, rows: int) -> float:
    """A metric on flow tasks, averaged over view widths."""
    return sum(cells[f"flow/{w}/{rows}"][name][metric] for w in WIDTHS) / len(WIDTHS)


def main() -> None:
    """Draw the three panels."""
    cells = json.loads(Path(sys.argv[1]).read_text())["cells"]
    ceiling = json.loads(Path(sys.argv[2]).read_text())
    room = sum(
        sum(ceiling[f"flow/{w}"]["4"]) / len(ceiling[f"flow/{w}"]["4"]) for w in WIDTHS
    ) / len(WIDTHS)
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    for ax, (metric, title) in zip(
        axes[:2], (("joint", "Whole rows"), ("given", "View 2 given view 1"))
    ):
        items = []
        copula = [mean(cells, "copula", f"{metric}_excess", r) for r in ROWS]
        ax.plot(ROWS, copula, color=MUTED, lw=1.5, ls="--")
        items.append((copula[-1], "copula", MUTED))
        for name, (label, colour) in MODELS.items():
            ys = [mean(cells, name, f"{metric}_excess", r) for r in ROWS]
            ax.plot(ROWS, ys, color=colour, lw=2, marker="o", ms=4)
            items.append((ys[-1], label, colour))
        style(ax, f"Flow tasks: {title.lower()}")
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=ROWS[-1] * 2.6)
        labels(ax, items, ROWS[-1])
    axes[0].set_ylabel("excess nats per cell over the truth (lower is better)")

    ax = axes[2]
    gains = [
        ("anchored, whole rows", "ctrlK1", "anchored", "joint", SERIES[0], "-"),
        ("anchored, view 2 | view 1", "ctrlK1", "anchored", "given", SERIES[0], ":"),
        ("v0, whole rows", "v0K1", "v0K4", "joint", SERIES[2], "-"),
    ]
    items = []
    for label, one, four, metric, colour, ls in gains:
        ys = [
            mean(cells, one, f"{metric}_excess", r)
            - mean(cells, four, f"{metric}_excess", r)
            for r in ROWS
        ]
        ax.plot(ROWS, ys, color=colour, lw=2, ls=ls, marker="o", ms=4)
        items.append((ys[-1], label, colour))
    ax.plot(ROWS, [room] * len(ROWS), color=INK, lw=1, ls="--")
    ax.plot(ROWS, [0] * len(ROWS), color=GRID, lw=1)
    ax.annotate(f"ceiling, whole rows: {room:.3f}", (ROWS[0], room),
                xytext=(0, 5), textcoords="offset points", fontsize=9,
                color=INK)  # fmt: skip
    style(ax, "Gain from four components")
    ax.set_xlim(right=ROWS[-1] * 3.2)
    ax.set_ylabel("nats per cell gained over one Gaussian")
    labels(ax, items, ROWS[-1])
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=200)


if __name__ == "__main__":
    main()
