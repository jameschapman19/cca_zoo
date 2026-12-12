"""Plot the kernel head against the anchored head after matched training.

Run from research/ccapfn: python results/kernel_vs_anchored/summarise.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BLUE, GREY, INK, MUTED, RULE = "#2F6DB5", "#9AA3AE", "#1F2328", "#5A6270", "#C8CDD5"
KINDS = {"linear": "#7B4FA0", "monotone": "#2E8B57", "flow": "#C8691C", "causal": BLUE}
ROWS = (32, 64, 128, 256)

synthetic = json.loads((HERE / "synthetic.json").read_text())["cells"]
real = json.loads((HERE / "real.json").read_text())

fig, (left, right) = plt.subplots(
    1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": (1, 1.25), "wspace": 0.42}
)
for kind, colour in KINDS.items():
    change = [
        np.mean(
            [
                v["anchored"]["joint_excess"] - v["kernel"]["joint_excess"]
                for k, v in synthetic.items()
                if k.startswith(f"{kind}/") and k.endswith(f"/{rows}")
            ]
        )
        for rows in ROWS
    ]
    left.plot(ROWS, change, color=colour, lw=2, marker="o", ms=6, label=f"{kind} tasks")
left.legend(loc="upper left", frameon=False, fontsize=9)
left.axhline(0, color=MUTED, lw=0.8)
left.set_xscale("log", base=2)
left.set_xticks(ROWS, [str(r) for r in ROWS])
left.set_xlim(28, 290)
left.set_xlabel("context rows")
left.set_ylabel(
    "fall in excess over the true density\n(nats per cell; above 0 favours kernel)"
)
left.set_title("Synthetic tasks: whole rows", loc="left", fontsize=11)

tables = {}
for cell, x in real.items():
    an = np.array(x["tasks"]["anchored"]["joint"])
    ke = np.array(x["tasks"]["kernel"]["joint"])
    tables.setdefault(cell.split("/")[0], []).append(
        ((ke - an).mean(), (ke - an).std() / len(an) ** 0.5)
    )
summary = sorted(((np.mean(v, 0), t) for t, v in tables.items()), key=lambda s: s[0][0])
for i, ((gain, se), table) in enumerate(summary):
    right.barh(i, gain, height=0.62, color=BLUE if gain > 0 else GREY)
    right.errorbar(gain, i, xerr=2 * se, color=INK, lw=0.8, capsize=0)
right.set_yticks(
    range(len(summary)), [t.replace("_", " ") for _, t in summary], fontsize=8
)
right.axvline(0, color=MUTED, lw=0.8)
right.set_xlabel("kernel head minus anchored head (nats per cell; above 0 is better)")
right.set_title(
    "23 real tables: whole rows, mean over settings, ±2 SE", loc="left", fontsize=11
)
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x" if axis is right else "y", color=RULE, lw=0.6)
    axis.set_axisbelow(True)
fig.suptitle(
    "Kernel head against anchored head, same body, data and 70 minutes: "
    "it wins where structure is local",
    x=0.06,
    ha="left",
    fontsize=13,
    weight="bold",
)
fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.12)
fig.savefig(HERE / "kernel_vs_anchored.png", dpi=150)
