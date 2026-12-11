"""Plot the row-anchored head against its control on every task kind.

One panel per kind: excess nats per cell over the exact density for whole
held-out rows against context size, for anchored K = 4, control K = 1 and the
copula, averaged over view widths, and the masked head when the evaluation has
it, with its mean order gap noted. Given oracle_floor.py's output, also the
oracle that is handed every nonlinear map and learns only the correlations.
``--models`` picks which of the evaluation's models to draw; ten-hour runs are
drawn solid and their shorter starting points dashed in the same colour.

Run: python plot_allkinds.py eval/evaluation.json out.png [--floor oracle_floor.json]
     [--models anchored,anchored10h,masked,masked10h]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_joint import KINDS, MUTED, ROWS, SERIES, labels, mean, style

MODELS = {
    "anchored": ("anchored K = 4", SERIES[0], "-"),
    "ctrlK1": ("control K = 1", SERIES[1], "-"),
    "masked": ("masked, chained", SERIES[3], "-"),
    "anchored10h": ("anchored K = 4, 10 h", SERIES[0], "-"),
    "masked10h": ("masked, chained, 10 h", SERIES[3], "-"),
}


def main() -> None:
    """Draw one panel per kind."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--floor", type=Path)
    parser.add_argument("--models", default="anchored,ctrlK1,masked")
    args = parser.parse_args()
    cells = json.loads(args.evaluation.read_text())["cells"]
    floor = json.loads(args.floor.read_text()) if args.floor else None
    chosen = args.models.split(",")
    gapped = next((m for m in ("masked10h", "masked") if m in chosen), None)
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    for ax, kind in zip(axes, KINDS):
        items = []
        copula = [mean(cells, "copula", "joint_excess", r, (kind,)) for r in ROWS]
        ax.plot(ROWS, copula, color=MUTED, lw=1.5, ls="--")
        items.append((copula[-1], "copula", MUTED))
        for name in chosen:
            label, colour, line = MODELS[name]
            if f"{name}10h" in chosen:
                label, line = f"{label}, 70 min", "--"
            ys = [mean(cells, name, "joint_excess", r, (kind,)) for r in ROWS]
            ax.plot(ROWS, ys, color=colour, lw=2, ls=line, marker="o", ms=4)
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
        if gapped:
            gap = sum(mean(cells, gapped, "order_gap", r, (kind,)) for r in ROWS)
            ax.text(
                0.03, 0.03,
                f"{MODELS[gapped][0]} order gap {gap / len(ROWS):.3f} nats per cell",
                transform=ax.transAxes, fontsize=9, color=MUTED,
            )  # fmt: skip
        style(ax, f"{kind.capitalize()} tasks")
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=ROWS[-1] * 3.0)
        labels(ax, items, ROWS[-1])
    axes[0].set_ylabel("excess nats per cell over the truth, whole rows")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
