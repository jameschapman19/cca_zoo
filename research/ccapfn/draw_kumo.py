"""Draw how a pretrained Kumo Tabular (small) becomes a CCAPFN.

The figure is sized for a slide's content box and drawn with two views.

Run: python draw_kumo.py figures/kumo_wiring.png
"""

# ruff: noqa: RUF001  (figure text uses typographic dashes and signs)

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
from draw_setup import INK, MUTED, PANEL, VIEWS, WHITE, arrow, box, say, tint
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

W, H = 13.33, 5.6
PANELS = ((0.12, 2.85), (3.05, 7.0), (7.2, 10.25), (10.45, 13.21))
BOTTOM, TOP = 0.75, 5.5
LINE = 0.17
CELL = 0.15
TOKEN = 0.13
KUMO, KUMO_EDGE = "#e4ecf7", "#8aa4c8"  # blocks whose weights come from Kumo
DASHED = (0, (4, 2.5))


def rounded(
    ax: Axes, x: float, y: float, w: float, h: float, fc: str, ec: str, ls: object
) -> None:
    """A rounded rectangle with its lower left corner at (x, y)."""
    style = "round,pad=0,rounding_size=0.06"
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.2, ls=ls, zorder=2
        )
    )


def block(
    ax: Axes,
    x: float,
    top: float,
    w: float,
    name: str,
    detail: str,
    kind: str,
    extra: float = 0.0,
) -> float:
    """A named block styled by where its weights come from; returns its bottom.

    ``kind`` is ``"kumo"`` (pretrained, unchanged), ``"masked"`` (pretrained,
    with a new attention mask) or ``"new"`` (ours). ``extra`` leaves room
    below the text for a drawing.
    """
    h = 0.25 + LINE * (detail.count("\n") + 1) + 0.1 + extra
    if kind == "new":
        rounded(ax, x, top - h, w, h, WHITE, INK, "-")
    else:
        rounded(ax, x, top - h, w, h, KUMO, KUMO_EDGE,
                DASHED if kind == "masked" else "-")  # fmt: skip
    say(ax, x + 0.12, top - 0.16, name, 10, INK, "semibold")
    say(ax, x + 0.12, top - 0.25, detail, va="top")
    return top - h


def heading(ax: Axes, x0: float, name: str, sub: str) -> None:
    """A panel's title and subtitle."""
    say(ax, x0 + 0.15, 5.22, name, 12.5, INK, "bold")
    say(ax, x0 + 0.15, 4.95, sub)


def square(
    ax: Axes, x: float, y: float, fill: str | tuple[float, ...], size: float
) -> None:
    """A token or cell with its lower left corner at (x, y)."""
    ax.add_patch(Rectangle((x, y), size, size, fc=fill, ec="none", zorder=3))


def table(ax: Axes, x0: float) -> None:
    """Panel 1: two views, columns grouped in threes, context and held-out rows."""
    heading(ax, x0, "Table in", "two views; more work the same way")
    gx, top = x0 + 1.05, 4.38
    lefts, x = [], gx
    for v, groups in enumerate((2, 1)):
        start = x
        for _ in range(groups):
            lefts.extend((x + c * CELL, v) for c in range(3))
            x += 3 * CELL + 0.05
        say(ax, (start + x - 0.05) / 2, top + 0.13, f"view {v + 1}", 9, INK,
            "medium", ha="center")  # fmt: skip
        x += 0.08
    rows = [top - r * CELL for r in range(4)]
    held = [top - 4 * CELL - 0.25 - r * CELL for r in range(2)]
    for y in rows + held:
        for cx, v in lefts:
            square(ax, cx + 0.01, y - CELL + 0.01, tint(VIEWS[v], 0.55), CELL - 0.02)
    for name, ys in (("context\nrows", rows), ("held-out\nrows", held)):
        hi, lo = ys[0], ys[-1] - CELL
        ax.plot([gx - 0.05, gx - 0.1, gx - 0.1, gx - 0.05],
                [hi - 0.02, hi - 0.02, lo + 0.02, lo + 0.02],
                color=MUTED, lw=1.0)  # fmt: skip
        say(ax, gx - 0.17, (hi + lo) / 2, name, 9.5, INK, "semibold", ha="right")
    say(
        ax, x0 + 0.15, 2.85,
        "Each view is padded to a multiple\nof three columns, so a token\n"
        "never mixes views.\n\nNew: a random view embedding\non every token, "
        "starting at zero,\nso training begins from Kumo's\nown function.",
        va="top",
    )  # fmt: skip


def tokens(ax: Axes, x: float, y: float, views: list[int]) -> float:
    """Four readout tokens, then the views' column tokens; returns the end."""
    for _ in range(4):
        square(ax, x, y, MUTED, TOKEN)
        x += TOKEN + 0.02
    for v in views:
        for _ in range(2 if v == 0 else 1):
            square(ax, x, y, VIEWS[v], TOKEN)
            x += TOKEN + 0.02
    return x


def ring(ax: Axes, start: float, end: float, y: float) -> None:
    """A dark outline around tokens that attend to one another."""
    style = "round,pad=0,rounding_size=0.04"
    ax.add_patch(
        FancyBboxPatch(
            (start - 0.04, y - 0.04), end - start + 0.055, TOKEN + 0.08,
            boxstyle=style, fc="none", ec=INK, lw=1.2, zorder=4,
        )
    )  # fmt: skip


def encoder(ax: Axes, x0: float, x1: float) -> None:
    """Panel 2: column-wise induced attention, then row-wise attention."""
    heading(ax, x0, "Stage 1: Kumo row encoder",
            "pretrained · 4 layers · 128 channels · 4 heads")  # fmt: skip
    x, w = x0 + 0.15, x1 - x0 - 0.3
    bottom = block(
        ax, x, 4.72, w, "Down each column",
        "every cell, context or held-out, reads its column\n"
        "through 128 inducing points built from context rows",
        "kumo",
    )  # fmt: skip
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.12))
    top = bottom - 0.12
    bottom = block(
        ax, x, top, w, "Across each row  (new mask for held-out rows)",
        "a row's column tokens and four readout tokens attend",
        "masked", extra=1.3,
    )  # fmt: skip
    start = x + 1.02
    y = top - 0.72
    say(ax, x + 0.12, y + TOKEN / 2, "context row", 9, INK, "medium")
    end = tokens(ax, start, y, [0, 1])
    ring(ax, start, end, y)
    say(ax, end + 0.1, y + TOKEN / 2, "→ one embedding")
    y -= 0.42
    say(ax, x + 0.12, y + TOKEN / 2, "held-out row", 9, INK, "medium")
    left = start
    for v in (0, 1):
        end = tokens(ax, left, y, [v])
        ring(ax, left, end, y)
        left = end + 0.12
    say(ax, left - 0.02, y + TOKEN / 2, "→ per view")
    say(ax, x + 0.12, y - 0.2,
        "a view's tokens and its own readout tokens\nsee only each other",
        va="top")  # fmt: skip
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.12))
    block(
        ax, x, bottom - 0.12, w, "Readout",
        "4 readout tokens × 128 = 512 numbers per row,\nor per view of a "
        "held-out row. Kumo's label input\nis dropped: there is no target.",
        "masked",
    )  # fmt: skip


def icl(ax: Axes, x0: float, x1: float) -> None:
    """Panel 3: rows attend to the context rows; a new summary token."""
    heading(ax, x0, "Stage 2: Kumo in-context",
            "pretrained · 12 layers · 512 channels")  # fmt: skip
    x, w = x0 + 0.15, x1 - x0 - 0.3
    bar, h, step = 0.9, 0.13, 0.18
    bx = x + 0.8
    y = 4.62
    context = []
    for _ in range(4):
        for v in (0, 1):
            fill = tint(VIEWS[v], 0.55)
            corner = (bx + v * bar / 2, y)
            ax.add_patch(Rectangle(corner, bar / 2, h, fc=fill, ec="none", zorder=3))
        context.append(y)
        y -= step
    y -= 0.2
    queries = []
    for _ in range(2):
        for v in (0, 1):
            ax.add_patch(Rectangle((bx, y), bar, h, fc=VIEWS[v], ec="none", zorder=3))
            queries.append(y)
            y -= step
    summary = y - 0.2
    ax.add_patch(Rectangle((bx, summary), bar, h, fc=INK, ec="none", zorder=3))
    middle = (context[0] + context[-1] + h) / 2
    say(ax, bx - 0.08, middle, "context\nrows", 9, INK, "medium", ha="right")
    middle = (queries[0] + queries[-1] + h) / 2
    say(ax, bx - 0.08, middle, "held-out\nviews", 9, INK, "medium", ha="right")
    say(ax, bx - 0.08, summary + h / 2, "summary\n(new)", 9, INK, "medium", ha="right")
    rx = bx + bar + 0.1
    ax.plot([rx, rx + 0.12, rx + 0.12], [summary + h / 2] * 2 + [context[-1]],
            color=INK, lw=1.2)  # fmt: skip
    ax.plot([rx, rx + 0.12], [middle] * 2, color=INK, lw=1.2)
    arrow(ax, (rx + 0.12, context[-1]), (rx + 0.12, context[0] + h), INK, 1.2)
    say(ax, rx + 0.2, (context[0] + summary) / 2, "attend to\ncontext\nrows only")
    block(
        ax, x, summary - 0.2, w, "Fit, then transform",
        "fit runs the context once and keeps\neach layer's keys and values, as\n"
        "Kumo's own cache does; transform\nscores any number of new rows",
        "kumo",
    )  # fmt: skip


def heads(ax: Axes, x0: float, x1: float) -> None:
    """Panel 4: our heads and losses on top of the borrowed body."""
    heading(ax, x0, "Heads and losses", "ours, as in the CCAPFN")
    x, w = x0 + 0.15, x1 - x0 - 0.3
    bottom = block(
        ax, x, 4.72, w, "Score head",
        "a linear map of each held-out\nview's embedding → K = 4 scores",
        "new",
    )  # fmt: skip
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.12))
    bottom = block(ax, x, bottom - 0.12, w, "Eckart–Young loss",
                   "on held-out rows, as now", "new")  # fmt: skip
    bottom = block(
        ax, x, bottom - 0.25, w, "Spectrum and membership",
        "from the summary token: quantiles,\nreality, which views share each",
        "new",
    )  # fmt: skip
    arrow(ax, (x + w / 2, bottom), (x + w / 2, bottom - 0.12))
    bottom = block(ax, x, bottom - 0.12, w, "Pinball and cross-entropy",
                   "against the prior's exact answer", "new")  # fmt: skip
    say(ax, x, bottom - 0.2, "Kumo's 999-quantile regression\nhead is dropped.",
        va="top")  # fmt: skip


def legend(ax: Axes) -> None:
    """What each block style means, and the proof of concept, under the panels."""
    items = (
        ("Kumo Tabular small, pretrained", KUMO, KUMO_EDGE, "-"),
        ("pretrained, new attention mask", KUMO, KUMO_EDGE, DASHED),
        ("new, ours", WHITE, INK, "-"),
    )
    x = 0.3
    for name, fill, edge, style in items:
        rounded(ax, x, 0.3, 0.34, 0.2, fill, edge, style)
        say(ax, x + 0.44, 0.4, name, 9.5, INK)
        x += 0.44 + 0.07 * len(name) + 0.35
    say(
        ax, 7.3, 0.4,
        "Proof of concept: same prior and steps on CPU, Kumo-initialised\n"
        "against the same body from random weights and our 6-layer CCAPFN.",
    )  # fmt: skip


def draw(path: Path) -> None:
    """Draw the figure to ``path``, and as SVG beside it."""
    plt.rcParams.update({"font.family": "Inter"})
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
        tip = [(x - 0.05, 3.2), (x + 0.07, 3.06), (x - 0.05, 2.92)]
        ax.add_patch(Polygon(tip, fc=MUTED, ec="none"))
    table(ax, PANELS[0][0])
    encoder(ax, *PANELS[1])
    icl(ax, *PANELS[2])
    heads(ax, *PANELS[3])
    legend(ax)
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
