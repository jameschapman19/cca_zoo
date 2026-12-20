"""Figure for nearexact.json: the variance floor against the cluster count.

Run from research/ccapfn: python results/tabjoint_longer/plot_nearexact.py
"""

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
NEAR = ("video_transcoding", "naval_propulsion_plant", "miami_housing")
OTHER = ("abalone", "california_housing", "kin8nm")
CLUSTERS = ("4", "16", "64", "128")
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE, GREY = "#2F6DB5", "#C4661F", "#8C959F"


def at_256(found: dict, table: str, key: str) -> float:
    """A scorer's gain per cell, averaged over 8 and 16 columns at 256 rows."""
    return st.mean(found[f"{table}/{w}/256"][key] for w in (4, 8))


def best(found: dict, table: str, floor: str, k: str | None = None) -> float:
    """The best cluster fit over shrinkage (and cluster count unless k is set)."""
    cells = [found[f"{table}/{w}/256"] for w in (4, 8)]
    keys = [
        key for key in cells[0]
        if key.startswith(f"{floor}/em/") and (k is None or key.split("/")[2] == k)
    ]  # fmt: skip
    return max(st.mean(c[key] for c in cells) for key in keys)


def main() -> None:
    """Left: each table's gain from lowering the floor. Right: cluster count."""
    found = json.loads((HERE / "nearexact.json").read_text())
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    tables = (*NEAR, *OTHER)
    for i, t in enumerate(tables):
        y = len(tables) - 1 - i + (0.6 if t in NEAR else 0)
        old, new = best(found, t, "0.0001"), best(found, t, "1e-06")
        bumps = at_256(found, t, "1e-06/parzen")
        left.plot([old, new], [y, y], color=BLUE, lw=2, alpha=0.5)
        left.scatter([old], [y], s=60, color=GREY, zorder=3)
        left.scatter([new], [y], s=60, color=BLUE, zorder=3)
        left.scatter([bumps], [y], s=70, marker="D", color=ORANGE, zorder=3)
        left.text(-0.32, y, t.replace("_", " "), ha="right", va="center",
                  color=INK, fontsize=9.5)  # fmt: skip
    left.text(-0.32, 6.0, "near-exact tables", ha="right", color=MUTED, fontsize=9)
    left.text(-0.32, 2.45, "tables where trained clusters win", ha="right",
              color=MUTED, fontsize=9)  # fmt: skip
    left.scatter([], [], s=60, color=GREY, label="clusters, floor 1e-4 (now)")
    left.scatter([], [], s=60, color=BLUE, label="clusters, floor 1e-6")
    left.scatter([], [], s=70, marker="D", color=ORANGE,
                 label="one bump per row, floor 1e-6")  # fmt: skip
    left.legend(loc="lower right", frameon=False, fontsize=9)
    left.axvline(0, color=INK, lw=1)
    left.set_xlim(-0.3, 1.8)
    left.set_yticks([])
    left.set_ylim(-0.6, 6.5)
    left.set_xlabel("gain over one Gaussian (the copula), nats per cell", color=INK)
    left.set_title(
        "Lowering the floor lets clusters be as thin as near-exact relations,\n"
        "worth up to 0.6 nats per cell on naval propulsion",
        loc="left", color=INK, fontsize=11,
    )  # fmt: skip

    for t, colour in zip(NEAR, (BLUE, ORANGE, GREY), strict=True):
        y = [best(found, t, "1e-06", k) for k in CLUSTERS]
        right.plot(range(4), y, "-o", color=colour, lw=2, ms=7)
        right.annotate(t.replace("_", " "), (3, y[-1]), xytext=(8, 0),
                       textcoords="offset points", color=INK, fontsize=9,
                       va="center")  # fmt: skip
    right.set_xticks(range(4), CLUSTERS)
    right.set_xlim(-0.3, 4.6)
    right.set_xlabel("clusters", color=INK)
    right.set_ylabel("gain over the copula, nats per cell", color=INK)
    right.set_title(
        "Doubling 64 clusters to 128 adds nothing;\n"
        "naval propulsion does best with 16 (floor 1e-6)",
        loc="left", color=INK, fontsize=11,
    )  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x" if ax is left else "y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    left.spines["left"].set_visible(False)
    fig.text(
        0.01, 0.01,
        "Plain EM, no network; 256 context rows, 8 and 16 columns, kernel marginals. "
        "Clusters: best over shrinkage (and count, left) picked on held-out rows; "
        "row bumps: scale picked by leave-one-out on the context.",
        color=MUTED, fontsize=8,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "nearexact.png", dpi=200)


if __name__ == "__main__":
    main()
