"""Held-out correlation by view width and context size, 12 layers against 6.

Each line averages linear, monotone and flow tasks. Run from research/ccapfn:

    python results/tpu12/tpu12_vs_6layer.py results/tpu12/evaluation.json \
        results/mv_t4/evaluation_components.json out.png "Title"
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
ROWS, WIDTHS, KINDS = (32, 64, 128, 256), (8, 16, 32), ("linear", "monotone", "flow")
plt.rcParams.update({"font.family": "Inter", "font.size": 11})

deep, shallow = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
for key, cell in deep.items():
    assert abs(cell["copula_cv"] - shallow[key]["copula_cv"]) < 1e-9, key
for cell in deep.values():
    cell["bar"] = max(cell["ridge_cv"], cell["copula_cv"])


def mean(results: dict, key: str, width: int, rows: int) -> float:
    """Mean of one result over the three task kinds of a cell."""
    return sum(results[f"{k}/{width}/{rows}"][key] for k in KINDS) / len(KINDS)


SERIES = (
    (
        deep,
        "pfn",
        "12-layer CCAPFN (6-layer grown to 12, +16k steps on TPU)",
        "#257de0",
        "-",
        "o",
    ),
    (
        shallow,
        "pfn",
        "6-layer CCAPFN (44k steps, on the code it was trained with)",
        "#f47230",
        "-",
        "o",
    ),
    (
        deep,
        "bar",
        "Better of ridge and copula ridge CCA, shrinkage by 5-fold CV",
        MUTED,
        "--",
        "s",
    ),
    (
        deep,
        "oracle_best",
        "Oracle: ridge CCA on pre-warp views, best shrinkage",
        MUTED,
        ":",
        None,
    ),
)
fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
for ax, width in zip(axes, WIDTHS):
    ends = [mean(r, key, width, ROWS[-1]) for r, key, *_ in SERIES[:2]]
    # Keep the two end labels at least 0.018 apart.
    gap = max(0.0, 0.018 - abs(ends[0] - ends[1])) / 2
    spot = [e + (gap if e >= o else -gap) for e, o in zip(ends, ends[::-1])]
    for results, key, label, colour, style, marker in SERIES:
        values = [mean(results, key, width, r) for r in ROWS]
        ax.plot(
            ROWS,
            values,
            color=colour,
            ls=style,
            lw=2,
            marker=marker,
            ms=7,
            mec="white",
            mew=1.5,
            label=label,
        )
        if key == "pfn":
            y = spot[0] if results is deep else spot[1]
            ax.text(275, y, f"{values[-1]:.2f}", color=INK, fontsize=10, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ROWS, [str(r) for r in ROWS])
    ax.set_xlim(28, 330)
    ax.set_title(f"{width} columns per view", fontsize=13, color=INK)
    ax.set_xlabel("Context rows", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
axes[0].set_ylabel(
    "Held-out correlation, first pair\n"
    "(128 tasks per cell; linear, monotone, flow averaged)",
    color=INK,
)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10.5)
fig.suptitle(sys.argv[4], x=0.06, ha="left", fontsize=14, color=INK)
fig.tight_layout(rect=(0, 0.11, 1, 0.97))
fig.savefig(sys.argv[3], dpi=200)
