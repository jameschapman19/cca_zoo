"""Draw how context reaches a held-out cell in the CCAPFN and in Kumo-as-a-CCAPFN.

Two figures with the same table and routes, sized for a slide's content box: the
CCAPFN works on cells throughout and averages a view's cells into its score;
Kumo works on cells for four layers, then squeezes rows into vectors.

Run: python draw_paths.py figures/paths
"""

# ruff: noqa: RUF001  (figure text uses typographic dashes and signs)

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from draw_kumo import KUMO, KUMO_EDGE, rounded, square
from draw_setup import INK, MUTED, PANEL, VIEWS, WHITE, arrow, badge, box, say, tint
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

W, H = 13.33, 5.6
PANELS = ((0.12, 4.0), (4.2, 8.95), (9.15, 13.21))
BOTTOM, TOP = 0.35, 4.9
CELL, LINE = 0.25, 0.17
Block = tuple[str, str, bool, tuple[int, ...]]  # name, detail, pretrained, routes


def outline(ax: Axes, x: float, y: float, w: float, h: float, ls: object = "-") -> None:
    """An unfilled ink rectangle marking cells, lower left corner at (x, y)."""
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=1.4, ls=ls, zorder=5))


def table(ax: Axes, x0: float, routes: list[str]) -> None:
    """Context rows and a held-out row of two views, with the routes marked."""
    say(ax, x0 + 0.15, TOP - 0.22, "Routes into a held-out cell", 11, INK, "bold")
    gx, top = x0 + 1.2, 4.2
    cols = [(gx + c * CELL, 0) for c in range(4)]
    cols += [(gx + 4 * CELL + 0.12 + c * CELL, 1) for c in range(3)]
    right = cols[-1][0] + CELL
    rows = [top - r * CELL for r in range(5)]
    held = rows[-1] - CELL - 0.3
    for y in [*rows, held]:
        for cx, v in cols:
            square(ax, cx + 0.015, y - CELL + 0.015, tint(VIEWS[v], 0.45), CELL - 0.03)
    for v, (start, end) in enumerate(((0, 4), (4, 7))):
        mid = (cols[start][0] + cols[end - 1][0] + CELL) / 2
        say(ax, mid, top + 0.14, f"view {v + 1}", 9, INK, "medium", ha="center")
    for name, hi, lo in (
        ("context\nrows", rows[0], rows[-1] - CELL),
        ("held-out\nrow", held, held - CELL),
    ):
        ax.plot(
            [gx - 0.06, gx - 0.11, gx - 0.11, gx - 0.06],
            [hi - 0.02, hi - 0.02, lo + 0.02, lo + 0.02],
            color=MUTED,
            lw=1.0,
        )
        say(ax, gx - 0.18, (hi + lo) / 2, name, 9.5, INK, "semibold", ha="right")  # fmt: skip
    # 1: a context row, whole.
    outline(ax, gx, rows[1] - CELL, right - gx, CELL)
    badge(ax, right + 0.17, rows[1] - CELL / 2, 1)
    # 2: down a column, from a held-out cell to the context cells above it.
    cx = cols[1][0]
    outline(ax, cx, rows[-1] - CELL, CELL, 5 * CELL, ls=(0, (3, 2)))
    arrow(ax, (cx + CELL / 2, held - 0.04), (cx + CELL / 2, rows[-1] - CELL - 0.03),
          INK, 1.3)  # fmt: skip
    badge(ax, cx - 0.17, held + 0.16, 2)
    # 3: the held-out row's own view.
    outline(ax, gx, held - CELL, 4 * CELL, CELL)
    badge(ax, gx + 2 * CELL, held - CELL - 0.19, 3)
    y = held - CELL - 0.52
    for n, text in enumerate(routes, 1):
        badge(ax, x0 + 0.3, y, n)
        say(ax, x0 + 0.5, y, text)
        y -= LINE * (text.count("\n") + 1) + 0.1


def pipeline(ax: Axes, x0: float, x1: float, blocks: list[Block],
             spans: list[tuple[int, int, str]]) -> None:  # fmt: skip
    """The model's stages top to bottom, with brackets naming what they work on."""
    x, w, y = x0 + 0.15, x1 - x0 - 1.15, TOP - 0.1
    edges = []
    for i, (name, detail, pretrained, routes) in enumerate(blocks):
        h = 0.25 + LINE * (detail.count("\n") + 1) + 0.08
        fill, edge = (KUMO, KUMO_EDGE) if pretrained else (WHITE, INK)
        rounded(ax, x, y - h, w, h, fill, edge, "-")
        say(ax, x + 0.12, y - 0.16, name, 10, INK, "semibold")
        for j, n in enumerate(routes):
            badge(ax, x + w - 0.18 - 0.24 * (len(routes) - 1 - j), y - 0.16, n)
        say(ax, x + 0.12, y - 0.25, detail, va="top")
        edges.append((y, y - h))
        y -= h
        if i < len(blocks) - 1:
            arrow(ax, (x + w / 2, y), (x + w / 2, y - 0.2))
            y -= 0.2
    for first, last, label in spans:
        hi, lo = edges[first][0] - 0.04, edges[last][1] + 0.04
        bx = x + w + 0.1
        ax.plot([bx, bx + 0.06, bx + 0.06, bx], [hi, hi, lo, lo], color=MUTED, lw=1.0)
        say(ax, bx + 0.14, (hi + lo) / 2, label, 9, INK, "medium")


def notes(ax: Axes, x0: float, heading: str, text: str) -> None:
    """The panel that says what the routes mean for linear CCA."""
    say(ax, x0 + 0.15, TOP - 0.22, heading, 11, INK, "bold")
    say(ax, x0 + 0.15, TOP - 0.45, text, 9.5, INK, va="top")


def figure(
    path: Path,
    headline: str,
    routes: list[str],
    blocks: list[Block],
    spans: list[tuple[int, int, str]],
    heading: str,
    text: str,
    key: str,
) -> None:
    """One figure: table and routes, the stages, and what it means."""
    plt.rcParams.update({"font.family": "Inter"})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    say(ax, 0.27, 5.28, headline, 13, INK, "bold")
    for a, b in PANELS:
        box(ax, a, BOTTOM, b - a, TOP - BOTTOM, fc=PANEL, ec="none", r=0.1)
    table(ax, PANELS[0][0], routes)
    pipeline(ax, *PANELS[1], blocks, spans)
    notes(ax, PANELS[2][0], heading, text)
    say(ax, 0.27, 0.17, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def draw(stem: Path) -> None:
    """Both figures, as ``stem``_ccapfn and ``stem``_kumo, PNG and SVG."""
    shared = [
        "a context cell attends across its whole row,\nboth views",
        "a held-out cell attends down its own column\nto the context cells",
        "a held-out cell attends across its own\nview's cells only",
    ]
    figure(
        stem.with_name(stem.name + "_ccapfn.png"),
        "CCAPFN: every layer works on cells, and a view's score averages its cells",
        shared,
        [
            (
                "Cell tokens",
                "one per cell: a linear map of its value,\n"
                "plus random column and view codes",
                False,
                (),
            ),
            (
                "6 layers on cells",
                "each layer: across cells (context rows whole,\n"
                "held-out rows by view), then down columns",
                False,
                (1, 3, 2),
            ),
            (
                "Average each view's cells",
                "a held-out row gives one vector per view",
                False,
                (),
            ),
            ("Score head", "a linear map to K = 4 scores per view", False, ()),
        ],
        [(0, 1, "on cells"), (2, 3, "per view")],
        "Why linear CCA comes naturally",
        "Context reaches a held-out cell six times,\n"
        "always down its own column, from context\n"
        "cells that have already mixed their rows.\n\n"
        "So each column can learn its own weight\n"
        "against the rows' shared signal, and the\n"
        "score averages the view's cells: the shape\n"
        "of linear CCA, a weighted sum Σ wⱼ xⱼ.\n\n"
        "Nonlinear structure has to be built on top\n"
        "of that, which is where it has been weaker.",
        "Every block is trained from scratch on the prior.",
    )
    figure(
        stem.with_name(stem.name + "_kumo.png"),
        "Kumo as a CCAPFN: four layers on cells, then twelve on whole rows",
        [
            *shared[:1],
            "a held-out cell attends down its own column\n"
            "to the context cells, via 128 inducing points",
            shared[2],
            "a held-out view's vector attends to the\ncontext rows' vectors",
        ],
        [
            (
                "Cell tokens",
                "one per column, mixing it with two others,\n"
                "as Fourier features of the values",
                True,
                (),
            ),
            (
                "4 layers on cells",
                "each layer: down columns, then across cells\n"
                "with 4 readout tokens per row or view",
                True,
                (2, 1, 3),
            ),
            (
                "Squeeze to vectors",
                "readout tokens → one 512-d vector per context\n"
                "row, and per view of a held-out row",
                True,
                (),
            ),
            (
                "12 layers on rows",
                "each vector attends to the context rows'\n"
                "vectors, with no labels, unlike pretraining",
                True,
                (4,),
            ),
            ("Score head", "a linear map to K = 4 scores per view", False, ()),
        ],
        [(0, 1, "on cells"), (2, 4, "on rows")],
        "Why linear CCA is harder here",
        "Context reaches a held-out cell only four\n"
        "times down its column, and through 128\n"
        "inducing points. From layer 2 the context\n"
        "cells carry whole rows, as in the CCAPFN.\n\n"
        "Then each row is squeezed into one vector,\n"
        "and the last 12 layers compare only whole\n"
        "vectors, so each column's weight has to\n"
        "survive the squeeze.\n\n"
        "Tokens mix three columns and encode values\n"
        "as waves: well suited to the shape of a\n"
        "distribution, less direct for weighted sums.",
        "Blue: Kumo Tabular small's pretrained weights.   White: new, trained "
        "from scratch.",
    )


def main() -> None:
    """Parse the output stem and draw."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stem", type=Path)
    draw(parser.parse_args().stem)


if __name__ == "__main__":
    main()
