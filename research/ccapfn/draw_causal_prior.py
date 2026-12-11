"""How the causal prior builds a table: the recipe, and real draws of each ingredient.

Each example is the first of 6000 two-column draws whose parameters isolate one
ingredient: the mechanism, noise size, noise shape, groups and warps it needs,
and none of the others.

Run: python draw_causal_prior.py results/causal_prior/how_it_works.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch
from plot_joint import GRID, INK, MUTED, SERIES
from scm import draw

BLUE, ORANGE, GREEN, GOLD = SERIES
PURPLE, RED = "#8250df", "#cf222e"
plt.rcParams.update({"font.size": 11})


def tables(seed: int, count: int) -> tuple[np.ndarray, object]:
    """``count`` two-column tables of 400 rows, ancestral, and their models."""
    g = torch.Generator().manual_seed(seed)
    x, m = draw(torch.tensor([[1, 1]] * count), 1, 400, g, ancestral=True)
    return x.numpy(), m


def pair(x: np.ndarray, m: object, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Table t's first node (the parent, if any) and second node."""
    return x[t, :, int(m.slot[t, 0])], x[t, :, int(m.slot[t, 1])]


fig = plt.figure(figsize=(13.33, 5.6))
left = fig.add_axes([0.0, 0.0, 0.44, 1.0])
left.set_xlim(0, 10)
left.set_ylim(0, 10)
left.axis("off")

left.text(
    0.25,
    9.55,
    "How the causal prior makes one table",
    fontsize=14,
    fontweight="bold",
    color=INK,
    va="top",
)

# Step 1: a random graph of causes.
left.text(
    0.25,
    8.9,
    "1  Draw a random cause-and-effect graph over the columns",
    fontsize=11,
    color=INK,
    fontweight="bold",
    va="top",
)
left.text(
    0.55,
    8.47,
    'Each arrow means "this column helps set that one". At most 5 causes\n'
    "(parents) per column; some columns have none.",
    fontsize=9.5,
    color=MUTED,
    va="top",
)
nodes = {
    "x1": (1.1, 6.85),
    "x2": (2.6, 7.3),
    "x3": (2.2, 6.1),
    "x4": (3.9, 6.65),
    "x5": (5.0, 7.3),
}
edges = [("x1", "x3"), ("x2", "x3"), ("x2", "x4"), ("x3", "x4"), ("x4", "x5")]
for a, b in edges:
    left.add_patch(
        FancyArrowPatch(
            nodes[a],
            nodes[b],
            arrowstyle="-|>",
            mutation_scale=12,
            color=MUTED,
            lw=1.3,
            shrinkA=13,
            shrinkB=13,
        )
    )
for name, (u, v) in nodes.items():
    left.add_patch(plt.Circle((u, v), 0.36, color="white", ec=INK, lw=1.5, zorder=3))
    left.text(u, v, name, ha="center", va="center", fontsize=10, color=INK, zorder=4)
left.text(
    5.75, 6.65, "x4's parents\nare x2 and x3", fontsize=9.5, color=MUTED, va="center"
)

# Step 2: the recipe for one column.
left.text(
    0.25,
    5.6,
    "2  Make each column from its parents, in arrow order",
    fontsize=11,
    color=INK,
    fontweight="bold",
    va="top",
)
parts = [
    ("x4 = ", INK),
    ("f(x2, x3)", BLUE),
    (" + ", INK),
    ("\N{GREEK SMALL LETTER SIGMA}", ORANGE),
    (" · ( ", INK),
    ("o", PURPLE),
    (" + ", INK),
    ("h(x2, x3)", GREEN),
    (" · ", INK),
    ("e", RED),
    (" )", INK),
]
renderer = fig.canvas.get_renderer()
u = 0.55
for text, color in parts:
    t = left.text(
        u,
        4.75,
        text,
        fontsize=15,
        color=color,
        va="center",
        fontweight="normal" if color == INK else "bold",
    )
    u = t.get_window_extent(renderer).transformed(left.transData.inverted()).x1
key = [
    ("f", BLUE, "its typical value: a line, wiggles, or interactions of the parents"),
    (
        "\N{GREEK SMALL LETTER SIGMA}",
        ORANGE,
        "how much noise: from mostly noise down to almost none",
    ),
    ("o", PURPLE, "a shift for the row's hidden group, if the table has groups"),
    ("h", GREEN, "makes the noise grow or shrink as the parents change"),
    ("e", RED, "the noise's shape: bell, skewed, heavy-tailed or two-humped"),
]
for i, (symbol, color, text) in enumerate(key):
    v = 4.12 - 0.36 * i
    left.text(
        0.75,
        v,
        symbol,
        fontsize=11,
        color=color,
        fontweight="bold",
        va="center",
        ha="center",
    )
    left.text(1.1, v, text, fontsize=9.5, color=INK, va="center")

# Step 3: after all columns exist.
left.text(
    0.25,
    2.0,
    "3  Then, in some tables, bend each column by its own random\n"
    "    monotone curve, and give every column a random scale and shift",
    fontsize=11,
    color=INK,
    fontweight="bold",
    va="top",
)
left.text(
    0.55,
    1.05,
    "Every step can be undone, so the exact probability of any row is known.",
    fontsize=9.5,
    color=MUTED,
    va="top",
)

# Right: real draws, one ingredient each.
x, m = tables(0, 6000)
has = m.parents[:, 1, 0]
plain = (
    (torch.isfinite(m.log_pi).sum(1) == 1) & ~m.warped.any(1) & ~m.bimodal.any(1)
    & (m.kappa[:, 1] == 0)
)  # fmt: skip
noise = m.sigma[:, 1] / m.std[:, 1]  # the child's noise relative to its spread
groups = m.offset[:, :, :2].diff(dim=-1).abs()[..., 0].max(1).values
examples = [
    ("Wiggles: not a line", BLUE, "scatter",
     has & plain & (m.mix[:, 1, 1] > 0.8) & (noise > 0.1)),
    ("Almost no noise: a tight curve", ORANGE, "scatter",
     has & plain & (m.mix[:, 1, 2] > 0.8) & (noise < 0.02)),
    ("Noise that fans out", GREEN, "scatter",
     has & (torch.isfinite(m.log_pi).sum(1) == 1) & ~m.warped.any(1) & ~m.bimodal.any(1)
     & (m.kappa[:, 1] > 1.0) & (m.mix[:, 1, 0] > 0.7) & (noise > 0.3)
     & (m.tail[:, 1] == 1)),
    ("Hidden groups", PURPLE, "scatter",
     (torch.isfinite(m.log_pi).sum(1) == 2) & ~m.warped.any(1) & ~m.bimodal.any(1)
     & (groups > 4) & (m.log_pi.exp()[:, :2].min(1).values > 0.3)),
    ("Two-humped noise", RED, "hist",
     (torch.isfinite(m.log_pi).sum(1) == 1) & ~m.warped.any(1) & m.bimodal[:, 0]
     & (m.split[:, 0] > 2)),
    ("Skewed, heavy-tailed noise", RED, "hist",
     (torch.isfinite(m.log_pi).sum(1) == 1) & ~m.warped.any(1) & ~m.bimodal[:, 0]
     & (m.tail[:, 0] < 0.6) & (m.skew[:, 0] > 0.7)),
]  # fmt: skip
for i, (title, color, form, chosen) in enumerate(examples):
    t = int(chosen.nonzero()[0])
    col, row = i % 3, i // 3
    ax = fig.add_axes([0.475 + col * 0.177, 0.53 - row * 0.455, 0.15, 0.33])
    a, b = pair(x, m, t)
    if form == "scatter":
        ax.scatter(a, b, s=5, color=color, alpha=0.6, lw=0)
        ax.set_xlabel("parent", color=MUTED, fontsize=9)
        ax.set_ylabel("child", color=MUTED, fontsize=9)
    else:
        ax.hist(a, 40, color=color, alpha=0.8, ec="white", lw=0.5)
        ax.set_xlabel("column value", color=MUTED, fontsize=9)
        ax.set_ylabel("rows", color=MUTED, fontsize=9)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(GRID)
fig.text(
    0.475,
    0.975,
    "Real draws from the prior, 400 rows each",
    fontsize=12,
    color=INK,
    fontweight="bold",
    va="top",
)
fig.savefig(sys.argv[1], dpi=200)
