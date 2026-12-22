"""Figure of overlap.py: what the second component is, against kappa."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from overlap import kappa

HERE = Path(__file__).parent
rows = [json.loads(line) for line in (HERE / "overlap.jsonl").read_text().splitlines()]
shifts = [0.0, 0.5, 1.0, 2.0]
x = np.array([kappa(a) for a in shifts])
fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.4), sharey=True, layout="constrained")
for ax, key, title in zip(
    axes,
    ["u2", "square"],
    ["the real second association", "the square of the first"],
):
    for mode, label, colour in [
        ("0", "plain EY", "#666666"),
        ("1", "gradient penalty, λ = 1", "#f47230"),
        ("free", "κ inside EY", "#257de0"),
    ]:
        values = np.array(
            [
                [r[key] for r in rows if r["a"] == a and r["mode"] == mode]
                for a in shifts
            ]
        )
        # The median, with each of the five seeds: one collapsed plain seed per
        # setting would dominate a mean.
        ax.plot(x, np.median(values, 1), "o-", color=colour, label=label, ms=7)
        ax.plot(np.repeat(x, 5), values.ravel(), ".", color=colour, alpha=0.4)
    ax.set_title(f"second score's correlation with {title}", size=12)
    ax.set_xlabel("alignment κ of the two real associations' gradients")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e8e8e8")
axes[0].set_ylabel("|correlation|, held out")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
           frameon=False)  # fmt: skip
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "overlap.png", dpi=200)
