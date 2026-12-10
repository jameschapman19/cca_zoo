"""Plot the row-anchored head against its control on every task kind.

One panel per kind: excess nats per cell over the exact density for whole
held-out rows against context size, for anchored K = 4, control K = 1 and the
copula, averaged over view widths.

Run: python plot_allkinds.py eval/evaluation.json out.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from plot_joint import KINDS, MUTED, ROWS, SERIES, labels, mean, style

MODELS = {
    "anchored": ("anchored K = 4", SERIES[0]),
    "ctrlK1": ("control K = 1", SERIES[1]),
}


def main() -> None:
    """Draw one panel per kind."""
    cells = json.loads(Path(sys.argv[1]).read_text())["cells"]
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    for ax, kind in zip(axes, KINDS):
        items = []
        copula = [mean(cells, "copula", "joint_excess", r, (kind,)) for r in ROWS]
        ax.plot(ROWS, copula, color=MUTED, lw=1.5, ls="--")
        items.append((copula[-1], "copula", MUTED))
        for name, (label, colour) in MODELS.items():
            ys = [mean(cells, name, "joint_excess", r, (kind,)) for r in ROWS]
            ax.plot(ROWS, ys, color=colour, lw=2, marker="o", ms=4)
            items.append((ys[-1], label, colour))
        style(ax, f"{kind.capitalize()} tasks")
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=ROWS[-1] * 3.0)
        labels(ax, items, ROWS[-1])
    axes[0].set_ylabel("excess nats per cell over the truth, whole rows")
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=200)


if __name__ == "__main__":
    main()
