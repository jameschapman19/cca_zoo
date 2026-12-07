"""Plot ``evaluate.py``'s results: held-out correlation and spectrum error.

Each panel is one nonlinearity. The x-axis is context rows per feature, over
both views, and cells with the same ratio are averaged. Figures are sized for a
slide's content box.

With ``--log``, it also plots the training run's held-out correlation on its
fixed check tasks against ridge CCA on the same tasks.

Run: python plot_evaluation.py run/evaluation.json --log run/train_log.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

KINDS = {"linear": "Linear", "monotone": "Monotone warps", "flow": "Coupling flows"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def _table(results: dict) -> dict[str, dict[str, np.ndarray]]:
    """Metric arrays per kind, by rows per feature, averaged over equal ratios."""
    ratio = {k: int(k.split("/")[2]) / (2 * int(k.split("/")[1])) for k in results}
    ratios = sorted(set(ratio.values()))
    out = {"ratio": np.array(ratios)}
    for kind in KINDS:
        cells = [
            [v for k, v in results.items() if k.split("/")[0] == kind and ratio[k] == r]
            for r in ratios
        ]
        out[kind] = {
            metric: np.array([np.mean([c[metric] for c in cell]) for cell in cells])
            for metric in cells[0][0]
        }
    return out


def _style(ax: plt.Axes, ratios: np.ndarray) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_xlabel("Context rows per feature", color=INK)


def _figure(
    table: dict, series: list[tuple[str, str, str, str]], ylabel: str, title: str
) -> plt.Figure:
    """One panel per kind; series are (metric, label, colour, linestyle)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    ratios = table["ratio"]
    for ax, (kind, name) in zip(axes, KINDS.items()):
        for metric, label, colour, style in series:
            ax.plot(
                ratios,
                table[kind][metric],
                color=colour,
                linestyle=style,
                linewidth=2,
                marker="o" if style == "-" else None,
                markersize=6,
                label=label,
            )
        _style(ax, ratios)
        ax.set_title(name, color=INK, fontsize=13)
    axes[0].set_ylabel(ylabel, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=min(len(series), 3), frameon=False
    )
    fig.suptitle(title, color=INK, fontsize=15, x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return fig


def _training(log: list[dict]) -> plt.Figure:
    """Held-out correlation on the check tasks over training, one panel a kind."""
    baseline = log[0]["ridge CCA (0.1), held-out component 1"]
    checks = [e for e in log[1:] if "held-out component 1" in e]
    hours = np.array([e["minutes"] / 60 for e in checks])
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), sharey=True)
    for ax, kind in zip(axes, baseline):
        ax.plot(
            hours,
            [e["held-out component 1"][kind] for e in checks],
            color=BLUE,
            linewidth=2,
            label="CCAPFN",
        )
        ax.axhline(
            baseline[kind],
            color=ORANGE,
            linewidth=2,
            linestyle="--",
            label="Ridge CCA, shrinkage 0.1",
        )
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        ax.set_xlabel("Training time (hours)", color=INK)
        ax.set_title(KINDS[kind], color=INK, fontsize=13)
    axes[0].set_ylabel("Held-out correlation, first pair", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(
        f"Training on the check tasks ({len(checks)} checks, 32 tasks each)",
        color=INK,
        fontsize=15,
        x=0.06,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


def main() -> None:
    """Read the results and write the figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results")
    parser.add_argument("--out", default=".")
    parser.add_argument("--log", help="a train_log.json, to plot training too")
    args = parser.parse_args()
    table = _table(json.loads(Path(args.results).read_text()))
    out = Path(args.out)
    _figure(
        table,
        [
            ("pfn", "CCAPFN (one forward pass)", BLUE, "-"),
            ("ridge_cv", "Ridge CCA, 5-fold CV", ORANGE, "-"),
            ("copula_cv", "Rank-Gaussian ridge CCA, 5-fold CV", AQUA, "-"),
            ("ridge_best", "Ridge CCA, tuned on test", ORANGE, "--"),
            ("copula_best", "Rank-Gaussian, tuned on test", AQUA, "--"),
            ("rho1", "True first correlation", MUTED, ":"),
        ],
        "Held-out correlation, first pair",
        "First canonical pair on unseen rows",
    ).savefig(out / "heldout_correlation.png", dpi=200)
    _figure(
        table,
        [
            ("pfn_mae", "CCAPFN median estimate", BLUE, "-"),
            ("cv_copula_mae", "5-fold CV rank-Gaussian CCA", AQUA, "-"),
        ],
        "Mean absolute error",
        "Estimating the first canonical correlation",
    ).savefig(out / "spectrum_error.png", dpi=200)
    if args.log:
        _training(json.loads(Path(args.log).read_text())).savefig(
            out / "training.png", dpi=200
        )


if __name__ == "__main__":
    main()
