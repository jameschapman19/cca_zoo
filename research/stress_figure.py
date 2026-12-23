"""stress.py: EY on residuals against baselines, by sample size and dependence."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROWS = [json.loads(x) for x in (HERE / "stress.jsonl").read_text().splitlines()]
STYLE = {
    "residual": ("EY on residuals", "#257de0"),
    "ace": ("ACECCA (TabICL)", "#f47230"),
    "cca": ("linear CCA", "#666666"),
    "linear": ("networks, linear deflation", "#b5b5b5"),
}


def median(k: int, **where: object) -> float:
    """Median over seeds of |corr| of component ``k`` with its source.

    A component a method did not return counts as zero.
    """
    values = [
        r["match"][k][k] if k < len(r["match"]) else 0.0
        for r in ROWS
        if all(r[key] == value for key, value in where.items())
        and (r["features"], r["bandwidth"], r["ridge"]) == (200, 1.0, 1e-3)
    ]
    return float(np.median(values))


fig, axes = plt.subplots(1, 4, figsize=(12.3, 4.2), sharey=True, layout="constrained")
for ax, design, k, title in [
    (axes[0], "spiral3", 1, "rotated: 2nd of 3"),
    (axes[1], "spiral3", 2, "rotated: 3rd of 3"),
    (axes[2], "trap", 2, "monotone warps: 3rd of 3"),
]:
    for method, (label, colour) in STYLE.items():
        sizes = [300, 1000] if method == "ace" else [300, 1000, 5000]
        values = [median(k, design=design, n=n, method=method) for n in sizes]
        ax.plot(sizes, values, "o-", color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xticks([300, 1000, 5000], ["300", "1,000", "5,000"])
    ax.minorticks_off()
    ax.set_xlabel("training rows")
    ax.set_title(title, size=11)
strengths = [0.3, 0.6, 0.9]
for design, label, marker in [
    ("correlated", "correlated sources", "o"),
    ("mean", "shared mean", "s"),
    ("scale", "shared spread", "^"),
]:
    values = [
        median(1, design=design, c=c, method="residual", n=5000) for c in strengths
    ]
    axes[3].plot(strengths, values, marker + "-", color="#257de0", label=label)
axes[3].legend(frameon=False, loc="lower left", fontsize=9)
axes[3].set_xticks(strengths)
axes[3].set_xlabel("dependence between sources")
axes[3].set_title("EY on residuals, 2nd of 2", size=11)
axes[0].set_ylabel("|correlation| with the true source")
for ax in axes:
    ax.set_ylim(0, 1.08)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
           frameon=False)  # fmt: skip
fig.savefig(HERE / "figures" / "stress.png", dpi=200)
