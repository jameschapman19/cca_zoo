"""Plot the kernel head with and without power laws in n, past its training sizes.

Run from research/ccapfn: python results/kernel_rates/summarise.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BLUE, ORANGE, GREY, INK, MUTED, RULE = (
    "#2F6DB5", "#C8691C", "#9AA3AE", "#1F2328", "#5A6270", "#C8CDD5",
)  # fmt: skip
KINDS = ("linear", "monotone", "flow", "causal")
ROWS = (128, 256, 512, 1024)
LINES = {"copula": ("classical copula", GREY), "old": ("kernel head", ORANGE),
         "new": ("kernel head, power laws in n", BLUE)}  # fmt: skip

cells = {
    **json.loads((HERE / "old.json").read_text())["cells"],
}
new = json.loads((HERE / "new.json").read_text())["cells"]
for key, value in new.items():
    cells[key] = {**cells[key], "new": value["new"]}

fig, axes = plt.subplots(1, 4, figsize=(13.33, 5.6), sharex=True)
for axis, kind in zip(axes, KINDS, strict=True):
    for label, (name, colour) in LINES.items():
        excess = [
            np.mean(
                [
                    v[label]["joint_excess"]
                    for k, v in cells.items()
                    if k.startswith(f"{kind}/") and k.endswith(f"/{rows}")
                ]
            )
            for rows in ROWS
        ]
        axis.plot(ROWS, excess, color=colour, lw=2, marker="o", ms=5, label=name)
    axis.axvspan(ROWS[0] / 1.15, 256 * 1.15, color=RULE, alpha=0.35, lw=0)
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(ROWS, [str(r) for r in ROWS])
    axis.set_title(f"{kind} tasks", loc="left", fontsize=11)
    axis.set_xlabel("context rows")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=RULE, lw=0.6, which="both")
    axis.set_axisbelow(True)
axes[0].set_ylabel(
    "excess over the true density\n(nats per cell, whole rows; log scale)"
)
axes[0].legend(loc="lower left", frameon=False, fontsize=9)
axes[0].text(180, axes[0].get_ylim()[1], "trained", ha="center", va="top",
             color=MUTED, fontsize=9)  # fmt: skip
fig.suptitle(
    "Kernel head with and without power laws in n, past its training sizes",
    x=0.06, ha="left", fontsize=13, weight="bold",
)  # fmt: skip
fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.12, wspace=0.3)
fig.savefig(HERE / "kernel_rates.png", dpi=150)
