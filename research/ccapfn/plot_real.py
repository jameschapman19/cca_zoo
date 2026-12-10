"""Plot the joint heads' leads over the copula on real OpenML-CTR23 tables.

Figure 1: the median lead over tables against context size, with the
interquartile range, for each query, at width 4 (every table). Figure 2: each
table's lead on whole rows at 256 context rows, sorted.

Run: python plot_real.py eval/evaluation.json leads.png tables.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_joint import GRID, INK, MUTED, QUERIES, ROWS, SERIES, labels, style

MODELS = {
    "anchored": ("anchored K = 4", SERIES[0]),
    "ctrlK1": ("control K = 1", SERIES[1]),
}
WIDTH = 4


def leads(cells: dict, model: str, query: str, rows: int) -> dict[str, float]:
    """Each table's lead over the copula at WIDTH and ``rows``."""
    out = {}
    for key, cell in cells.items():
        table, width, n = key.rsplit("/", 2)
        if int(width) == WIDTH and int(n) == rows:
            ll = cell["loglik"]
            out[table] = ll[model][query] - ll["copula"][query]
    return out


def main() -> None:
    """Draw both figures."""
    cells = json.loads(Path(sys.argv[1]).read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    for ax, (query, title) in zip(axes, QUERIES.items()):
        items = []
        ax.axhline(0, color=INK, lw=1)
        for model, (label, colour) in MODELS.items():
            values = [list(leads(cells, model, query, r).values()) for r in ROWS]
            q1, median, q3 = np.percentile(values, [25, 50, 75], axis=1)
            ax.fill_between(ROWS, q1, q3, color=colour, alpha=0.15, lw=0)
            ax.plot(ROWS, median, color=colour, lw=2, marker="o", ms=4)
            items.append((median[-1], label, colour))
        style(ax, title)
        ax.set_xlim(right=ROWS[-1] * 3.0)
        labels(ax, items, ROWS[-1])
    n = len(leads(cells, "anchored", "joint", ROWS[0]))
    axes[0].set_ylabel(
        f"lead over the copula, nats per cell\n(median and IQR, {n} tables)"
    )
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=200)

    fig, ax = plt.subplots(figsize=(13.33, 5.6))
    by = {m: leads(cells, m, "joint", ROWS[-1]) for m in MODELS}
    order = sorted(by["anchored"], key=by["anchored"].get)
    y = np.arange(len(order))
    for i in y:
        pair = [by[m][order[i]] for m in MODELS]
        ax.plot(pair, [i, i], color=GRID, lw=1.5, zorder=1)
    for model, (label, colour) in MODELS.items():
        ax.scatter([by[model][t] for t in order], y, s=40, color=colour,
                   edgecolor="white", lw=1, zorder=2, label=label)  # fmt: skip
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, [t.replace("_", " ") for t in order], fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(
        f"lead over the copula on whole rows, nats per cell ({ROWS[-1]} rows)"
    )
    ax.set_title("Each table", loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=200)


if __name__ == "__main__":
    main()
