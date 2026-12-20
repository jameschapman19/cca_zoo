"""Milestone 2: how close the trained PFN gets to the oracle.

Run from the project root: ``python -m experiments.m2_curves RUN_DIR [RUN_DIR ...]``.
Reads each run's ``log.jsonl`` and writes ``results/m2/excess.png``: the NLL above
the oracle over training (left) and against context size at the end (right).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from train import VALIDATION_ROWS

OUT = Path(__file__).resolve().parents[1] / "results" / "m2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"mixed": "#257de0", "observational": "#f47230"}
LABELS = {"mixed": "half interventional", "observational": "observational only"}

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    }
)


def read(run: Path) -> list[dict]:
    """Validation records of a run, in step order."""
    records = [json.loads(line) for line in (run / "log.jsonl").open()]
    return [r for r in records if "validation" in r]


def plot(runs: list[Path], path: Path) -> None:
    """Excess NLL over training, and against context size at the last validation."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200)
    styles = ["-", "--", ":"]
    rows = VALIDATION_ROWS[-1]
    for run, style in zip(runs, styles, strict=False):
        records = read(run)
        steps = [r["step"] for r in records]
        for kind in ("mixed", "observational"):
            excess = [
                r["validation"][f"{kind}/{rows}"]["excess_unconfounded"]
                for r in records
            ]
            left.plot(steps, excess, style, color=SERIES[kind], linewidth=2,
                      label=f"{LABELS[kind]}, {run.name}")  # fmt: skip
            last = records[-1]["validation"]
            for confounding, marker in (("unconfounded", "o"), ("confounded", "s")):
                key = f"excess_{confounding}"
                values = [last[f"{kind}/{n}"][key] for n in VALIDATION_ROWS]
                right.plot(VALIDATION_ROWS, values, style, marker=marker, markersize=7,
                           color=SERIES[kind], linewidth=2)  # fmt: skip
    left.set(
        xlabel="training step", ylabel="NLL above the oracle (nats)", ylim=(0, None)
    )
    left.set_title(f"Unconfounded SCMs, {rows} context rows", loc="left")
    left.legend(frameon=False, fontsize=10)
    right.set(xlabel="context rows", xscale="log", ylim=(0, None))
    right.set_ylim(0, right.get_ylim()[1] * 1.35)  # room for the key above the data
    right.xaxis.set_minor_locator(NullLocator())
    right.set_xticks(VALIDATION_ROWS, [str(n) for n in VALIDATION_ROWS])
    right.set_title("At the end of training", loc="left")
    key = [
        Line2D([], [], color=SERIES[k], linewidth=2, label=LABELS[k]) for k in SERIES
    ] + [
        Line2D([], [], color=MUTED, marker=m, linestyle="", markersize=7, label=c)
        for c, m in (("unconfounded", "o"), ("confounded", "s"))
    ] + [
        Line2D([], [], color=MUTED, linestyle=style, linewidth=2, label=run.name)
        for run, style in zip(runs, styles, strict=False)
    ]  # fmt: skip
    right.legend(handles=key, frameon=False, fontsize=9.5, ncols=2, loc="upper right")
    for ax in (left, right):
        ax.grid(color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How far the PFN's predictions sit above the oracle", x=0.01,
                 ha="left", fontsize=15, fontweight="bold")  # fmt: skip
    fig.text(0.01, 0.005, "The oracle knows the true SCM, so some excess is "
             "unavoidable: it is the price of learning the SCM from the context. "
             "Each run is scored on tasks from its own prior.",
             fontsize=9.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Plot the given runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plot(args.runs, OUT / "excess.png")


if __name__ == "__main__":
    main()
