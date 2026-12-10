"""Plot a joint-head evaluation: excess nats over the truth, and lead on the copula.

Figure 1 has one panel per kind: each model's and the copula's excess nats per
cell over the exact density of whole held-out rows, against context size. Figure
2 has one panel per query (whole rows, the second view given the first, one
column given the rest): each model's lead on the copula, averaged over kinds.
Both average over view widths. Given training logs, figure 3 has one panel per
kind: each run's validation excess against training minutes, with the copula's.

Run: python plot_joint.py eval/evaluation.json eval [LABEL=run/train_log.json ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
KINDS, WIDTHS, ROWS = ("linear", "monotone", "flow"), (4, 8), (32, 64, 128, 256)
QUERIES = {
    "joint": "Whole rows",
    "given": "View 2 given view 1",
    "single": "One column given the rest",
}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK})


def mean(cells: dict, name: str, metric: str, rows: int, kinds: tuple = KINDS) -> float:
    """A metric averaged over view widths and the given kinds."""
    values = [cells[f"{k}/{w}/{rows}"][name][metric] for k in kinds for w in WIDTHS]
    return sum(values) / len(values)


def style(ax: plt.Axes, title: str) -> None:
    """Shared axes styling: log-2 context sizes, light grid, left title."""
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ROWS, [str(r) for r in ROWS])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("context rows")


def labels(ax: plt.Axes, items: list[tuple[float, str, str]], x: float) -> None:
    """Direct labels right of each line's last point, spread so none overlap."""
    low, high = ax.get_ylim()
    gap = 0.045 * (high - low)
    placed: list[float] = []
    for end, text, color in sorted(items):
        y = max(end, placed[-1] + gap) if placed else end
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                    color=color, va="center", fontsize=10)  # fmt: skip


def main() -> None:
    """Read the evaluation and any training logs, and save the figures."""
    result = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    cells = result["cells"]
    models = [n for n in next(iter(cells.values())) if n != "copula"]

    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    ends = {}
    for ax, kind in zip(axes, KINDS, strict=True):
        ends[ax] = []
        for name, color, dash in [("copula", MUTED, (0, (4, 2)))] + [
            (m, SERIES[i], "-") for i, m in enumerate(models)
        ]:
            ys = [mean(cells, name, "joint_excess", r, (kind,)) for r in ROWS]
            ax.plot(ROWS, ys, color=color, lw=2, ls=dash, marker="o", ms=5)
            ends[ax].append((ys[-1], name, color))
        style(ax, kind.capitalize())
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        labels(ax, ends[ax], ROWS[-1])
    axes[0].set_ylabel("excess nats per cell over the truth")
    fig.suptitle("Whole held-out rows: lower is better", x=0.06, ha="left",
                 fontsize=14, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "excess.png", dpi=200)

    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    for ax, (query, title) in zip(axes, QUERIES.items(), strict=True):
        ax.plot(ROWS, [0] * len(ROWS), color=MUTED, lw=1.2, ls=(0, (4, 2)))
        ends = [(0.0, "copula", MUTED)]
        for i, name in enumerate(models):
            ys = [mean(cells, name, f"{query}_lead", r) for r in ROWS]
            ax.plot(ROWS, ys, color=SERIES[i], lw=2, marker="o", ms=5)
            ends.append((ys[-1], name, SERIES[i]))
        style(ax, title)
        labels(ax, ends, ROWS[-1])
    axes[0].set_ylabel("lead on the copula, nats per predicted cell")
    fig.suptitle("Above zero beats the cross-validated Gaussian copula (all kinds)",
                 x=0.06, ha="left", fontsize=14, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "leads.png", dpi=200)
    if len(sys.argv) > 3:
        training(dict(a.split("=", 1) for a in sys.argv[3:]), out)


def training(logs: dict[str, str], out: Path) -> None:
    """Validation excess on whole rows against training minutes, per kind."""
    runs = {k: json.loads(Path(v).read_text()) for k, v in logs.items()}
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    ends = {}
    last = max(e["minutes"] for log in runs.values() for e in log if "validation" in e)
    for ax, kind in zip(axes, KINDS, strict=True):
        ends[ax] = []
        for i, (name, log) in enumerate(runs.items()):
            points = [(e["minutes"], e["validation"]["excess"]["joint"][kind])
                      for e in log if "validation" in e]  # fmt: skip
            ax.plot(*zip(*points, strict=True), color=SERIES[i], lw=2)
            ends[ax].append((points[-1][1], name, SERIES[i]))
        floor = next(iter(runs.values()))[0]["copula_excess"]["joint"][kind]
        ax.plot([0, last], [floor, floor], color=MUTED, lw=1.2, ls=(0, (4, 2)))
        ends[ax].append((floor, "copula", MUTED))
        ax.set_title(kind.capitalize(), loc="left", fontsize=12, color=INK,
                     fontweight="bold")  # fmt: skip
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("training minutes")
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        labels(ax, ends[ax], last)
    axes[0].set_ylabel("validation excess nats per cell")
    fig.suptitle("Training: whole held-out rows, lower is better", x=0.06,
                 ha="left", fontsize=14, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=200)


if __name__ == "__main__":
    main()
