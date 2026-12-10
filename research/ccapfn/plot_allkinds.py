"""Plot the row-anchored head against its control on every task kind.

One panel per kind: excess nats per cell over the exact density for whole
held-out rows against context size, for anchored K = 4, control K = 1 and the
copula, averaged over view widths, and the masked head when the evaluation has
it, with its mean order gap noted. Given oracle_floor.py's output, also the
oracle that is handed every nonlinear map and learns only the correlations.

Run: python plot_allkinds.py eval/evaluation.json out.png [oracle_floor.json]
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
    "masked": ("masked, chained", SERIES[3]),
}


def main() -> None:
    """Draw one panel per kind."""
    cells = json.loads(Path(sys.argv[1]).read_text())["cells"]
    floor = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    for ax, kind in zip(axes, KINDS):
        items = []
        copula = [mean(cells, "copula", "joint_excess", r, (kind,)) for r in ROWS]
        ax.plot(ROWS, copula, color=MUTED, lw=1.5, ls="--")
        items.append((copula[-1], "copula", MUTED))
        for name, (label, colour) in MODELS.items():
            if name not in cells[f"{kind}/4/32"]:
                continue
            ys = [mean(cells, name, "joint_excess", r, (kind,)) for r in ROWS]
            ax.plot(ROWS, ys, color=colour, lw=2, marker="o", ms=4)
            items.append((ys[-1], label, colour))
        if floor:
            oracle = [
                sum(floor[f"{kind}/{w}/{r}"]["shrunk"] for w in (4, 8)) / 2
                for r in ROWS
            ]
            anchored = [
                mean(cells, "anchored", "joint_excess", r, (kind,)) for r in ROWS
            ]
            ax.plot(ROWS, oracle, color=SERIES[2], lw=2, marker="o", ms=4)
            ax.fill_between(ROWS, oracle, anchored, color=SERIES[0], alpha=0.1, lw=0)
            items.append((oracle[-1], "oracle maps", SERIES[2]))
        if "masked" in cells[f"{kind}/4/32"]:
            gap = sum(mean(cells, "masked", "order_gap", r, (kind,)) for r in ROWS)
            ax.text(
                0.03, 0.03, f"masked order gap {gap / len(ROWS):.3f} nats per cell",
                transform=ax.transAxes, fontsize=9, color=MUTED,
            )  # fmt: skip
        style(ax, f"{kind.capitalize()} tasks")
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=ROWS[-1] * 3.0)
        labels(ax, items, ROWS[-1])
    axes[0].set_ylabel("excess nats per cell over the truth, whole rows")
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=200)


if __name__ == "__main__":
    main()
