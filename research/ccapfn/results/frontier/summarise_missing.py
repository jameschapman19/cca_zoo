"""Imputation workloads: accuracy per missing cell against CPU seconds per task.

Reads results/frontier/missing/held<H>_shard*.json (evaluate_missing, H held-out
rows per task, each row missing its own cells; later passes add models for the
same tasks) and results/missing/evaluation.json for TabPFN refitted per cell,
which was scored at 16 held-out rows on the same tasks. Its cost grows with the
cells to fill, so it is projected to larger workloads by that count; its
accuracy is reported only where it was measured. Writes summary.json and
missing.png in results/frontier/missing.

Run from research/ccapfn: python results/frontier/summarise_missing.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent / "missing"
REFIT = Path(__file__).parent.parent / "missing" / "evaluation.json"
WORKLOADS = (16, 64, 256)
LABELS = {
    "clusters_x4": "cluster head, 4 passes",
    "clusters": "cluster head",
    "tabjoint_x4": "first TabJoint, 4 passes",
    "kernel": "kernel head (own body)",
    "causal": "anchored head (own body)",
    "tabpfn_kernel": "TabPFN marginals + kernel",
    "tabpfn_copula": "TabPFN marginals + copula",
    "tabpfn_nan": "chained TabPFN, NaN",
    "tabpfn_refit": "chained TabPFN, refit per cell",
}
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE, GREY = "#2F6DB5", "#C4661F", "#8C959F"
NOTE = {"textcoords": "offset points", "fontsize": 9, "color": INK}


def cells(held: int) -> dict:
    """One workload's cells from every shard and pass, paired by the copula."""
    out: dict = {}
    for path in sorted(HERE.glob(f"held{held}_*.json")):
        for key, cell in json.loads(path.read_text()).items():
            if key in out:
                mine, theirs = out[key]["tasks"]["copula"], cell["tasks"]["copula"]
                assert np.allclose(mine, theirs, atol=1e-4), (path, key)
                for field in ("loglik", "seconds", "gap"):
                    out[key][field].update(cell[field])
            else:
                out[key] = cell
    return out


def seconds(cell: dict, name: str) -> float:
    """A scorer's seconds per task; K-order NaN ensembles cost one fit per column."""
    return cell["seconds"][name.split("_x")[0] if name.startswith("tabpfn") else name]


def summary() -> dict:
    """Median lead over the copula per missing cell and seconds per task."""
    refit = json.loads(REFIT.read_text())
    out: dict = {}
    for held in WORKLOADS:
        found = cells(held)
        for rows in (64, 256):
            keys = [k for k in found if k.endswith(f"/{rows}")]
            names = [n for n in found[keys[0]]["loglik"] if n != "copula"]
            entry = {}
            for name in names:
                lead = defaultdict(list)
                for k in keys:
                    lead[k.split("/")[0]].append(
                        found[k]["loglik"][name] - found[k]["loglik"]["copula"]
                    )
                entry[name] = {
                    "lead": st.median(st.mean(v) for v in lead.values()),
                    "seconds": st.median(seconds(found[k], name) for k in keys),
                }
            # Refit was scored only at 16 held-out rows, on these same tasks. Its
            # accuracy per cell does not depend on the workload, so it is not
            # projected; its cost grows with the cells to fill, so that is.
            base = [k for k in refit if k.endswith(f"/{rows}")]
            scale = st.median(found[k]["missing_cells"] for k in keys) / st.median(
                refit[k]["missing_cells"] for k in base
            )
            entry["tabpfn_refit"] = {
                "seconds": st.median(refit[k]["seconds"]["tabpfn_refit"] for k in base)
                * scale,
                "projected": held != 16,
            }
            if held == 16:
                lead = defaultdict(list)
                for k in base:
                    assert refit[k]["loglik"]["copula"] == found[k]["loglik"]["copula"]
                    lead[k.split("/")[0]].append(
                        refit[k]["loglik"]["tabpfn_refit"]
                        - refit[k]["loglik"]["copula"]
                    )
                entry["tabpfn_refit"]["lead"] = st.median(
                    st.mean(v) for v in lead.values()
                )
            entry["order gap"] = st.median(found[k]["gap"]["tabpfn_nan"] for k in keys)
            out[f"{held}/{rows}"] = entry
    return out


def colour_of(name: str) -> str:
    """The cluster head in blue, chained TabPFN in orange, the rest in grey."""
    if name.startswith("clusters"):
        return BLUE
    return ORANGE if name.startswith("tabpfn_nan") or name == "tabpfn_refit" else GREY


def plot(result: dict) -> None:
    """Accuracy against cost at the largest workload; cost against workload."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    entry = result["16/256"]
    for name, label in LABELS.items():
        if name not in entry:
            continue
        p = entry[name]
        colour = colour_of(name)
        at = (p["seconds"], p["lead"])
        left.scatter(*at, s=64, color=colour, edgecolor="white", lw=2, zorder=3)
        if name == "clusters":
            left.annotate(label, at, xytext=(-7, -3), ha="right", **NOTE)
        else:
            left.annotate(label, at, xytext=(7, -3), **NOTE)
    nan = [entry[f"tabpfn_nan{s}"]["lead"] for s in ("", "_x2", "_x4", "_x8")]
    left.plot([entry["tabpfn_nan"]["seconds"]] * 4, nan, color=ORANGE, lw=1, ls=":")
    left.annotate("8 orders", (entry["tabpfn_nan"]["seconds"], nan[-1]),
                  xytext=(7, -6), **NOTE)  # fmt: skip
    left.axhline(0, color=INK, lw=1)
    left.set_xscale("log")
    left.set_xlim(0.1, 3000)
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    left.set_xlabel("CPU seconds per task", color=INK)
    left.set_ylabel("lead over the copula, nats per missing cell", color=INK)
    left.set_title(
        "16 held-out rows, 256 context rows: the workload where refit was measured",
        loc="left", color=INK, fontsize=12,
    )  # fmt: skip

    for name, label in LABELS.items():
        if name not in result["16/256"] or name in ("tabpfn_copula", "tabjoint_x4"):
            continue  # same cost as TabPFN marginals + kernel, or as 4 cluster passes
        cost = [result[f"{h}/256"][name]["seconds"] for h in WORKLOADS]
        style = ":" if name == "tabpfn_refit" else "-"
        colour = colour_of(name)
        right.plot(WORKLOADS, cost, style, color=colour, lw=2, marker="o", ms=5)
        right.annotate(label, (WORKLOADS[-1], cost[-1]), xytext=(6, 0), va="center",
                       **NOTE)  # fmt: skip
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(WORKLOADS, [str(h) for h in WORKLOADS])
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    right.set_xlim(12, 1400)
    right.set_xlabel("held-out rows per task, each missing its own cells", color=INK)
    right.set_ylabel("CPU seconds per task", color=INK)
    right.set_title(
        "Cost against workload (refit dotted: scaled from 16)",
        loc="left", color=INK, fontsize=12,
    )  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "missing.png", dpi=200)


def main() -> None:
    """Summarise, plot."""
    result = summary()
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1)[:4000])
    plot(result)


if __name__ == "__main__":
    main()
