"""Does the prior cover real tables? The same statistics on both, side by side.

Each table is cut to at most 8 continuous columns and 256 rows, then measured:

- skew: quantile skewness of each column, (q90 + q10 - 2 q50) / (q90 - q10).
- tails: log of each column's 1-99% range over its interquartile range,
  relative to a Gaussian's, so 0 is Gaussian and above 0 is heavier.
- predictability: log10(1 - R^2) of each column predicted from the rest,
  cross-validated, by the better of a linear fit and extremely randomised trees.
  Near -2 or below, the column is almost a function of the others.
- nonlinearity: how much of each column the trees explain beyond the linear fit,
  the gain in cross-validated R^2.
- heteroscedasticity: cross-validated R^2 of the linear fit's absolute residual
  predicted linearly from the other columns. Zero if the noise is constant.
- dependence: mean absolute rank correlation between a table's columns.

Real tables are the OpenML-CTR23 suite, filtered as in evaluate_real.py; prior
tables are drawn at 4 columns per view and 256 rows, every view present.

Run: python prior_coverage.py out_dir [--cache real/pq]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from evaluate_real import continuous, fetch
from plot_joint import GRID, INK, MUTED, SERIES
from prior import CAUSAL, sample
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

ROWS, COLUMNS = 256, 8
GAUSSIAN_TAILS = 4.6527 / 1.3490  # a Gaussian's 1-99% range over its IQR
SOURCES = {
    "real": ("real tables (CTR23)", INK),
    "cca": ("CCA prior", SERIES[1]),
    "causal": ("causal prior", SERIES[0]),
}
PANELS = {
    "skew": ("Skew per column", "quantile skewness"),
    "tails": ("Tail weight per column", "log tail ratio over a Gaussian's"),
    "predictability": ("How predictable each column is", "log10(1 - R²) from the rest"),
    "nonlinearity": ("Nonlinear part per column", "R² gain of trees over linear"),
    "heteroscedasticity": (
        "Noise that varies per column",
        "R² of |residual| from the rest",
    ),
    "dependence": ("Dependence per table", "mean |rank correlation|"),
}


def _r2(y: np.ndarray, predicted: np.ndarray) -> float:
    return 1 - np.mean((y - predicted) ** 2) / np.var(y)


def measure(x: np.ndarray, seed: int) -> dict[str, list[float]]:
    """Every statistic of one table (rows, columns), per column or per table."""
    x = (x - x.mean(0)) / x.std(0)
    q = np.quantile(x, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99], axis=0)
    stats = {
        "skew": list((q[5] + q[1] - 2 * q[3]) / (q[5] - q[1])),
        "tails": list(np.log((q[6] - q[0]) / (q[4] - q[2]) / GAUSSIAN_TAILS)),
        "predictability": [],
        "nonlinearity": [],
        "heteroscedasticity": [],
    }
    folds = KFold(4, shuffle=True, random_state=seed)
    trees = ExtraTreesRegressor(
        64, min_samples_leaf=3, max_features=0.7, random_state=seed
    )
    for j in range(x.shape[1]):
        rest, y = np.delete(x, j, axis=1), x[:, j]
        linear = cross_val_predict(LinearRegression(), rest, y, cv=folds)
        nonlinear = cross_val_predict(trees, rest, y, cv=folds)
        r2_linear, r2_trees = _r2(y, linear), _r2(y, nonlinear)
        stats["predictability"].append(
            np.log10(max(1 - max(r2_linear, r2_trees), 1e-4))
        )
        stats["nonlinearity"].append(max(r2_trees - max(r2_linear, 0), 0))
        spread = np.abs(y - linear)
        varying = cross_val_predict(LinearRegression(), rest, spread, cv=folds)
        stats["heteroscedasticity"].append(max(_r2(spread, varying), 0))
    ranks = np.abs(spearmanr(x).statistic)
    stats["dependence"] = [ranks[np.triu_indices(x.shape[1], 1)].mean()]
    return stats


def real_tables(cache: Path, cuts: int, g: np.random.Generator) -> list[np.ndarray]:
    """``cuts`` random cuts of every suite table with at least 3 usable columns."""
    found = []
    for name, (path, ignored) in sorted(fetch(cache).items()):
        data = continuous(pd.read_parquet(path), ignored)
        if data.shape[1] < 3:
            continue
        for _ in range(cuts):
            picked = g.permutation(data.shape[1])[:COLUMNS]
            order = g.permutation(data.shape[0])[:ROWS]
            found.append(data[np.ix_(order, picked)])
        print(name, data.shape, flush=True)
    return found


def prior_tables(count: int, kind: int | None, seed: int) -> list[np.ndarray]:
    """``count`` prior tables at 4 columns per view, every view present."""
    g = torch.Generator().manual_seed(seed)
    tasks = sample(
        count, ROWS, COLUMNS // 2, 2, 0, g, exact=True, kind=kind, missing=False
    )
    present = tasks.columns.numpy()
    return [t[:, keep] for t, keep in zip(tasks.context.double().numpy(), present)]


def plot(stats: dict[str, dict[str, list[float]]], out: Path) -> None:
    """One panel per statistic: each source's empirical distribution."""
    fig, axes = plt.subplots(2, 3, figsize=(13.33, 5.6), layout="constrained")
    for ax, (key, (title, xlabel)) in zip(axes.flat, PANELS.items()):
        for source, (label, color) in SOURCES.items():
            values = np.sort(stats[source][key])
            share = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, share, where="post", color=color, lw=2, label=label)
        ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
        ax.set_xlabel(xlabel, color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("share of columns")
    axes[1, 0].set_ylabel("share of columns")
    axes[1, 2].set_ylabel("share of tables")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=10)
    fig.savefig(out, dpi=200)


def main() -> None:
    """Measure every source, save the statistics, and plot them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("real/pq"))
    parser.add_argument("--cuts", type=int, default=6, help="cuts of each real table")
    parser.add_argument("--draws", type=int, default=150, help="tables from each prior")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tables = {
        "real": real_tables(args.cache, args.cuts, np.random.default_rng(0)),
        "cca": prior_tables(args.draws, None, 0),
        "causal": prior_tables(args.draws, CAUSAL, 1),
    }
    stats = {}
    for source, found in tables.items():
        merged: dict[str, list[float]] = {key: [] for key in PANELS}
        for i, x in enumerate(found):
            for key, values in measure(x, i).items():
                merged[key] += [float(v) for v in values]
        stats[source] = merged
        summary = {k: round(float(np.median(v)), 3) for k, v in merged.items()}
        print(source, len(found), "tables, medians", summary, flush=True)
    (args.out / "coverage.json").write_text(json.dumps(stats))
    plot(stats, args.out / "coverage.png")


if __name__ == "__main__":
    main()
