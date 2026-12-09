"""Validation gap to the classical bar over training, 12-layer CCAPFN on TPU.

Run: python tpu12_validation.py train_log.json out.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "Inter", "font.size": 11})

log = [e for e in json.loads(Path(sys.argv[1]).read_text()) if "validation" in e]
steps = [e["step"] / 1000 for e in log]
fig, ax = plt.subplots(figsize=(13.33, 5.6))
for width, colour, old, label in [
    ("all", BLUE, -0.024, "All widths"),
    ("32", ORANGE, -0.040, "32 columns per view"),
]:
    gaps = [e["validation"]["gap"][width] for e in log]
    ax.plot(
        steps,
        gaps,
        color=colour,
        lw=2,
        marker="o",
        ms=6,
        mec="white",
        mew=1.5,
        label=f"{label}, 12-layer",
    )
    ax.axhline(
        old,
        color=colour,
        lw=1.5,
        ls="--",
        label=f"{label}, 6-layer checkpoint ({old:+.3f})",
    )
    ax.text(
        steps[-1] + 0.25,
        gaps[-1],
        f"{gaps[-1]:+.3f}",
        color=INK,
        fontsize=10,
        va="center",
    )
ax.axhline(0, color=INK, lw=1)
ax.text(
    0.9,
    0.002,
    "classical bar: better of ridge and copula ridge CCA, shrinkage by CV",
    color=MUTED,
    fontsize=10,
    va="bottom",
)
ax.set_xlim(0.5, 17.5)
ax.set_xlabel("Training step (thousands)", color=INK)
ax.set_ylabel(
    "Held-out correlation minus the bar\n(fixed suite: 18 groups of 32 tasks)",
    color=INK,
)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.tick_params(colors=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(MUTED)
ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=10.5)
fig.suptitle(
    "The 12-layer model passed the 6-layer one by step 6k, then gained only slowly",
    x=0.06,
    ha="left",
    fontsize=14,
    color=INK,
)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(sys.argv[2], dpi=200)
