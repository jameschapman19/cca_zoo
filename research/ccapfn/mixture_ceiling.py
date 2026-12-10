"""How much a K-component mixture can gain over one Gaussian, given unlimited data.

For each kind and view width, each task's columns go to normal scores through
their empirical CDF over 12000 rows drawn from the task, so the warped marginals
are standard normal to sampling error and extra components cannot gain by
patching marginals. A K-component Gaussian mixture is fitted to those rows and
scored on 4000 more. All K share the warp, so the difference in held-out
log-likelihood from K=1 is an exact gain in nats per cell. It bounds what the
joint head's family can gain with K components; a model sees far fewer rows.

Run: python mixture_ceiling.py results/joint_v0_gpu
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from prior import KINDS, sample
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

FIT, TEST, TASKS, COMPONENTS, WIDTHS = 12000, 4000, 8, (1, 2, 4, 8, 16), (4, 8)
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLOURS = {"linear": "#00b894", "monotone": "#257de0", "flow": "#f47230"}


def normal_scores(fit: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Normal scores of x (n, c) under each column's empirical CDF of fit."""
    n = fit.shape[0]
    levels = (np.arange(n) + 0.5) / n
    cdf = np.stack(
        [np.interp(x[:, j], np.sort(fit[:, j]), levels) for j in range(x.shape[1])], 1
    )
    return norm.ppf(np.clip(cdf, 0.5 / n, 1 - 0.5 / n))


def gains() -> dict[str, dict[int, list[float]]]:
    """Per kind/width: each task's held-out gain of K components over one."""
    g = torch.Generator().manual_seed(11)
    out = {}
    for kind in KINDS:
        for width in WIDTHS:
            t = sample(
                TASKS,
                32,
                width,
                2,
                FIT + TEST,
                g,
                exact=True,
                kind=KINDS[kind],
                missing=False,
            )
            found = {k: [] for k in COMPONENTS}
            for x in t.queries.double().numpy():
                fit, test = (
                    normal_scores(x[:FIT], x[:FIT]),
                    normal_scores(x[:FIT], x[FIT:]),
                )
                score = {
                    k: GaussianMixture(
                        k, reg_covar=1e-6, max_iter=300, n_init=2, random_state=0
                    )
                    .fit(fit)
                    .score(test)
                    / (2 * width)
                    for k in COMPONENTS
                }
                for k in COMPONENTS:
                    found[k].append(score[k] - score[1])
            out[f"{kind}/{width}"] = found
            print(
                kind, width, {k: round(float(np.mean(v)), 4) for k, v in found.items()}
            )
    return out


def plot(result: dict, evaluation: dict, path: Path) -> None:
    """Gain over K=1 against K per width, with the trained K=4 model's gain on flow."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        for kind, colour in COLOURS.items():
            values = result[f"{kind}/{width}"]
            mean = [np.mean(values[str(k)]) for k in COMPONENTS]
            error = [np.std(values[str(k)]) / np.sqrt(TASKS) for k in COMPONENTS]
            ax.errorbar(
                COMPONENTS,
                mean,
                yerr=error,
                color=colour,
                lw=2,
                marker="o",
                ms=5,
                capsize=3,
            )
            if kind == "linear":
                continue  # it lies on monotone: Gaussian dependence in both
            ax.annotate(
                "flow" if kind == "flow" else "linear and monotone",
                (COMPONENTS[-1], mean[-1]),
                xytext=(8, 0),
                color=colour if kind == "flow" else INK,
                textcoords="offset points",
                va="center",
                fontsize=10,
            )
        cells = [evaluation[f"flow/{width}/{r}"] for r in (32, 64, 128, 256)]
        trained = np.mean(
            [c["K1"]["joint_excess"] - c["K4"]["joint_excess"] for c in cells]
        )
        ax.plot([4], [trained], marker="D", ms=9, color=INK, ls="none")
        ax.annotate(
            f"trained K = 4 model on flow: {trained:+.3f}",
            (4, trained),
            xytext=(10, -14),
            textcoords="offset points",
            fontsize=10,
            color=INK,
        )
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(COMPONENTS, [str(k) for k in COMPONENTS])
        ax.minorticks_off()
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.set_title(
            f"{width} columns per view",
            loc="left",
            fontsize=12,
            color=INK,
            fontweight="bold",
        )
        ax.set_xlabel("mixture components K")
    axes[0].set_ylabel("held-out gain over K = 1, nats per cell")
    fig.suptitle(
        "What extra components can gain with unlimited data, and what the trained "
        "model gained",
        x=0.06,
        ha="left",
        fontsize=14,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    """Measure the ceiling, save it, and plot it against the evaluation."""
    out = Path(sys.argv[1])
    result = {
        cell: {str(k): v for k, v in found.items()} for cell, found in gains().items()
    }
    (out / "mixture_ceiling.json").write_text(json.dumps(result, indent=1))
    evaluation = json.loads((out / "evaluation.json").read_text())["cells"]
    plot(result, evaluation, out / "mixture_ceiling.png")


if __name__ == "__main__":
    main()
