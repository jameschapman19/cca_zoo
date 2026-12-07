"""Draw CCAPFN's training setup: the prior, the joint table and model, the losses.

The figure is sized for a slide's content box and drawn with three views; the
model takes any number.

Run: python draw_setup.py figures/setup.png
"""

# ruff: noqa: RUF001  (figure text uses typographic dashes and signs)

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

Color = str | tuple[float, float, float]
Row = tuple[float, list[int], str]  # top edge, views shown, kind

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
PANEL, MASK, WHITE = "#f6f8fa", "#e1e6eb", "#ffffff"
VIEWS = ("#257de0", "#f47230", "#00b894")
W, H = 13.33, 5.6
CELL, GAP = 0.22, 0.07  # table cell size and the gap between views, inches
LINE = 0.17  # height of a line of 9-point text, inches
PANELS = ((0.12, 3.3), (3.55, 9.6), (9.85, 13.21))
BOTTOM, TOP = 0.62, 5.5


def tint(color: str, amount: float) -> tuple[float, float, float]:
    """``color`` mixed with white, ``amount`` of the way to the colour."""
    return tuple(1 - amount * (1 - c) for c in to_rgb(color))


def box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: Color = WHITE,
    ec: Color = GRID,
    lw: float = 1.0,
    r: float = 0.06,
) -> None:
    """A rounded rectangle with its lower left corner at (x, y)."""
    style = f"round,pad=0,rounding_size={r}"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))


def say(
    ax: Axes,
    x: float,
    y: float,
    s: str,
    size: float = 9,
    color: Color = MUTED,
    weight: str = "normal",
    ha: str = "left",
    va: str = "center",
    zorder: int = 5,
) -> None:
    """Text, muted 9-point by default."""
    ax.text(
        x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
        linespacing=1.35, zorder=zorder,
    )  # fmt: skip


def title(ax: Axes, x: float, y: float, s: str) -> None:
    """A box's name."""
    say(ax, x, y, s, 10, INK, "semibold")


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: Color = MUTED,
    lw: float = 1.0,
) -> None:
    """A straight arrow from ``start`` to ``end``."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def badge(ax: Axes, x: float, y: float, n: int) -> None:
    """A numbered marker tying a part of the table to a layer's block."""
    ax.add_patch(Circle((x, y), 0.095, fc=WHITE, ec=INK, lw=1.1, zorder=6))
    say(ax, x, y - 0.005, str(n), 8, INK, "bold", ha="center", zorder=7)


def step(
    ax: Axes,
    x: float,
    top: float,
    w: float,
    name: str,
    detail: str,
    mark: int | None = None,
) -> float:
    """A box with a bold name over muted detail; returns its bottom edge."""
    h = 0.25 + LINE * (detail.count("\n") + 1) + 0.08
    box(ax, x, top - h, w, h)
    indent = 0.12
    if mark is not None:
        badge(ax, x + 0.2, top - 0.16, mark)
        indent = 0.36
    title(ax, x + indent, top - 0.16, name)
    say(ax, x + indent, top - 0.25, detail, va="top")
    return top - h


def swatches(ax: Axes, x: float, y: float, colors: list[Color]) -> None:
    """Small squares naming which table cells a head reads."""
    for i, color in enumerate(colors):
        ax.add_patch(Rectangle((x + i * 0.13, y - 0.05), 0.1, 0.1, fc=color, ec="none"))


def prior(ax: Axes, x0: float, x1: float) -> None:
    """Panel 1: factors shared by subsets of views, then each view's maps."""
    say(ax, x0 + 0.15, 5.22, "Prior: fresh tasks every step", 12.5, INK, "bold")
    say(ax, x0 + 0.15, 4.93, "≤ 4 latent factors, each shared by ≥ 2 random views")
    mid, spread = (x0 + x1) / 2, 1.06
    xs = [mid - spread, mid, mid + spread]
    for f, shared in {0: (0, 1, 2), 1: (0, 1), 2: (1, 2)}.items():
        for v in shared:
            ax.plot([xs[f], xs[v]], [4.37, 4.02], color=MUTED, lw=1.1, zorder=1)
    for f in range(3):
        ax.add_patch(Circle((xs[f], 4.5), 0.15, fc=WHITE, ec=INK, lw=1.1, zorder=2))
        say(ax, xs[f], 4.5, f"$z_{f + 1}$", 10, INK, ha="center")
        fill = tint(VIEWS[f], 0.25)
        box(ax, xs[f] - 0.42, 3.7, 0.84, 0.32, fc=fill, ec=VIEWS[f], lw=1.2)
        say(ax, xs[f], 3.86, f"view {f + 1}", 9.5, INK, "medium", ha="center")
    say(ax, x0 + 0.15, 3.52, "each view, independently:")
    x, w, top = x0 + 0.15, x1 - x0 - 0.3, 3.38
    steps = (
        ("Canonical coordinates", "factor coordinates plus independent noise"),
        ("Linear mixing", "power-law variances, random rotation"),
        ("Coupling flow  (flow tasks)", "columns shift by random functions of others"),
        (
            "Monotone warp  (monotone, flow)",
            "a random smooth increasing map per column",
        ),
    )
    for i, (name, detail) in enumerate(steps):
        bottom = step(ax, x, top, w, name, detail)
        if i < len(steps) - 1:
            arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.08))
        top = bottom - 0.08
    say(
        ax, x, 0.84,
        "16–256 context rows, 2–32 features per view,\n"
        "views missing from some rows, 64 held-out rows",
    )  # fmt: skip


def cell(x: float, y: float, fill: Color, zorder: int = 1) -> Rectangle:
    """A table cell whose top left corner is at (x, y)."""
    size = CELL - 0.03
    return Rectangle(
        (x + 0.015, y - CELL + 0.015), size, size, fc=fill, ec="none", zorder=zorder
    )


def table(ax: Axes, gx: float, top: float) -> tuple[list[float], list[Row]]:
    """The joint table: context rows, held-out rows and the summary token.

    Returns the cells' left edges and the rows.
    """
    views, width = len(VIEWS), 3
    cols = [
        gx + v * (width * CELL + GAP) + c * CELL
        for v in range(views)
        for c in range(width)
    ]
    rows, y = [], top
    for r in range(4):  # the third context row is missing view 3
        shown = [v for v in range(views) if not (r == 2 and v == 2)]
        rows.append((y, shown, "context"))
        y -= CELL
    y -= 0.3
    for _ in range(4):
        rows.append((y, list(range(views)), "held-out"))
        y -= CELL
    rows.append((y - 0.14, [], "summary"))
    for y, shown, kind in rows:
        for j, x in enumerate(cols):
            v = j // width
            if kind == "summary":
                fill = MUTED
            else:
                fill = tint(VIEWS[v], 0.55) if v in shown else MASK
            ax.add_patch(cell(x, y, fill))
    for v in range(views):
        centre = cols[v * width] + 1.5 * CELL
        say(ax, centre, top + 0.14, f"view {v + 1}", 9, INK, "medium", ha="center")
    return cols, rows


def bracket(
    ax: Axes, x: float, top: float, bottom: float, name: str, lines: list[str]
) -> None:
    """A row group's bracket and label, right-aligned to its left."""
    ax.plot(
        [x + 0.05, x, x, x + 0.05],
        [top - 0.02, top - 0.02, bottom + 0.02, bottom + 0.02],
        color=MUTED,
        lw=1.0,
    )
    y = (top + bottom) / 2 + LINE * len(lines) / 2
    say(ax, x - 0.08, y, name, 9.5, INK, "semibold", ha="right")
    say(ax, x - 0.08, y - 0.1, "\n".join(lines), ha="right", va="top")


def outline(ax: Axes, x: float, y: float, w: float, h: float) -> None:
    """A dark rounded outline around some cells."""
    style = "round,pad=0,rounding_size=0.05"
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=style, fc="none", ec=INK, lw=1.5, zorder=3
        )
    )


def model(ax: Axes, x0: float, x1: float) -> None:
    """Panel 2: the table, which cells a cell attends to, and the layer stack."""
    say(ax, x0 + 0.15, 5.22, "Model: one table, one transformer", 12.5, INK, "bold")
    gx = x0 + 1.5
    cols, rows = table(ax, gx, 4.62)
    right = cols[-1] + CELL
    context = [r for r in rows if r[2] == "context"]
    held = [r for r in rows if r[2] == "held-out"]
    bracket(
        ax, gx - 0.1, context[0][0], context[-1][0] - CELL, "context rows",
        ["every view shown,", "unless missing;", "cached at fit"],
    )  # fmt: skip
    bracket(
        ax, gx - 0.1, held[0][0], held[-1][0] - CELL, "held-out rows",
        ["each row once;", "a cell sees only", "its own view"],
    )  # fmt: skip
    say(
        ax, gx - 0.1, rows[-1][0] - CELL / 2, "summary token", 9.5, INK, "semibold",
        ha="right",
    )  # fmt: skip
    # One held-out cell of view 3: its own view's cells, and the context above it.
    ty, tx = held[0][0], cols[7]
    low = context[-1][0] - CELL
    ax.add_patch(cell(tx, ty, VIEWS[2], zorder=2))
    own = cols[6]
    outline(ax, own - 0.03, ty - CELL - 0.02, right - own + 0.06, CELL + 0.04)
    outline(ax, tx - 0.02, low - 0.02, CELL + 0.04, 4 * CELL + 0.04)
    arrow(ax, (tx + CELL / 2, ty - 0.03), (tx + CELL / 2, low - 0.03), INK, 1.3)
    badge(ax, right + 0.17, ty - CELL / 2, 1)
    badge(ax, tx + CELL / 2, (ty + low) / 2, 2)
    # The layer stack.
    sx = right + 0.42
    sw = x1 - 0.15 - sx
    say(ax, sx, 4.75, "× 6 layers", 10.5, INK, "bold")
    say(ax, sx, 4.52, "d = 128, 4 heads, residual")
    top = 4.32
    blocks = (
        ("Across a row's cells", "context: the whole row;\nheld-out: its own view", 1),
        ("Across rows", "a row attends only to\nthe cached context rows", 2),
        ("MLP", "on each cell", None),
    )
    for i, (name, detail, mark) in enumerate(blocks):
        bottom = step(ax, sx, top, sw, name, detail, mark)
        if i < len(blocks) - 1:
            arrow(ax, (sx + sw / 2, bottom), (sx + sw / 2, bottom - 0.12))
        top = bottom - 0.12
    say(
        ax, x0 + 0.15, 1.92,
        "A cell's token is its value, standardised by the context rows, or a mask "
        "where it is hidden.\nView and column embeddings are drawn at random for "
        "every task, so the model takes any\nnumber of views of any widths, in any "
        "order. A held-out cell sees only its own view in\nits row, so a view's "
        "score never sees that row's other views, as a CCA projection\nmust not. "
        "Fit runs the context rows once and keeps each layer's keys and values;\n"
        "transform then scores any number of new rows against them.",
        va="top",
    )  # fmt: skip


def losses(ax: Axes, x0: float, x1: float) -> float:
    """Panel 3: the score head and EY loss; the spectrum and membership heads.

    Returns the bottom edge of the box the ground truth feeds.
    """
    say(ax, x0 + 0.15, 5.22, "Heads and losses", 12.5, INK, "bold")
    x, w = x0 + 0.15, x1 - x0 - 0.3
    bottom = step(
        ax, x, 4.95, w, "Score head",
        "mean of a held-out row's cells in each view\n→ K = 4 scores per row and view",
    )  # fmt: skip
    swatches(ax, x + w - 0.46, 4.79, [tint(c, 0.55) for c in VIEWS])
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.14))
    top = bottom - 0.14
    box(ax, x, top - 1.55, w, 1.55, ec=INK, lw=1.3)
    title(ax, x + 0.12, top - 0.17, "Eckart–Young loss on held-out rows")
    say(
        ax, x + w / 2, top - 0.58,
        r"$\frac{1}{(M-1)^2}\sum_{j=1}^{K}(-2\,\mathrm{tr}\,A_j + \|B_j\|_F^2)$",
        12, INK, ha="center",
    )  # fmt: skip
    say(
        ax, x + 0.12, top - 0.88,
        "$A_j$, $B_j$: cross- and within-view covariances of\nthe first $j$ scores. "
        "Its minimum is at CCA's\ndirections, uncorrelated within each view",
        va="top",
    )  # fmt: skip
    top -= 1.55 + 0.16
    bottom = step(
        ax, x, top, w, "Spectrum and membership heads",
        "from the summary token: quantiles of each\neigenvalue, the chance it is "
        "real, and which\nviews share each component",
    )  # fmt: skip
    swatches(ax, x + w - 0.46, top - 0.16, [MUTED] * 3)
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.14))
    return step(
        ax, x, bottom - 0.14, w, "Pinball and cross-entropy",
        "against the prior's exact answer, added\nto the Eckart–Young loss",
    )  # fmt: skip


def draw(path: Path) -> None:
    """Draw the figure to ``path``, and as SVG beside it."""
    plt.rcParams.update(
        {
            "font.family": "Inter",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Inter",
            "mathtext.it": "Inter:italic",
            "mathtext.bf": "Inter:bold",
        }
    )
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    for a, b in PANELS:
        box(ax, a, BOTTOM, b - a, TOP - BOTTOM, fc=PANEL, ec="none", r=0.1)
    for (_, a), (b, _) in pairwise(PANELS):
        x = (a + b) / 2
        tip = [(x - 0.06, 3.16), (x + 0.08, 3.0), (x - 0.06, 2.84)]
        ax.add_patch(Polygon(tip, fc=MUTED, ec="none"))
    prior(ax, *PANELS[0])
    model(ax, *PANELS[1])
    target = losses(ax, *PANELS[2])
    # The prior's exact answer trains the spectrum and membership heads.
    start, end = sum(PANELS[0]) / 2, sum(PANELS[2]) / 2
    ax.plot([start, start, end], [BOTTOM, 0.32, 0.32], color=MUTED, lw=1.2)
    arrow(ax, (end, 0.32), (end, target), lw=1.2)
    ax.text(
        (start + end) / 2, 0.32,
        "exact ground truth from the prior: eigenvalues and which views share "
        "each component",
        fontsize=9, color=MUTED, ha="center", va="center",
        bbox={"fc": WHITE, "ec": "none", "pad": 3},
    )  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".svg"))


def main() -> None:
    """Parse the output path and draw."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    draw(parser.parse_args().out)


if __name__ == "__main__":
    main()
