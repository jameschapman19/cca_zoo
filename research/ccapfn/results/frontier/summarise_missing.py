"""Imputation workloads: accuracy per missing cell against CPU seconds per task.

Reads results/frontier/missing/held<H>_shard*.json (evaluate_missing, H held-out
rows per task, each row missing its own cells; later passes add models for the
same tasks) and results/missing/evaluation.json for TabPFN refitted per cell,
which was scored at 16 held-out rows; its cost grows with the cells to fill, so
it is projected to larger workloads by that count. Writes summary.json and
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
    "tabjoint_x4": "TabJoint, 4 passes",
    "tabjoint": "TabJoint",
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
                for field in ("loglik", "seconds"):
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
            # Refit was scored on other tasks; it is placed here through its lead
            # over the NaN chain on the same table, and its cost scales with the
            # missing cells, measured at 16 held-out rows.
            base = [k for k in refit if k.endswith(f"/{rows}")]
            over = defaultdict(list)
            for k in base:
                over[k.split("/")[0]].append(
                    refit[k]["loglik"]["tabpfn_refit"]
                    - refit[k]["loglik"]["tabpfn_nan"]
                )
            nan = defaultdict(list)
            for k in keys:
                nan[k.split("/")[0]].append(
                    found[k]["loglik"]["tabpfn_nan"] - found[k]["loglik"]["copula"]
                )
            scale = st.median(found[k]["missing_cells"] for k in keys) / st.median(
                refit[k]["missing_cells"] for k in base
            )
            entry["tabpfn_refit"] = {
                "lead": st.median(
                    st.mean(nan[t]) + st.mean(over[t]) for t in nan if t in over
                ),
                "seconds": st.median(refit[k]["seconds"]["tabpfn_refit"] for k in base)
                * scale,
                "projected": True,
            }
            entry["order gap"] = st.median(found[k]["gap"]["tabpfn_nan"] for k in keys)
            out[f"{held}/{rows}"] = entry
    return out


def plot(result: dict) -> None:
    """Accuracy against cost at the largest workload; cost against workload."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    entry = result["256/256"]
    for name, label in LABELS.items():
        if name not in entry:
            continue
        p = entry[name]
        colour = BLUE if name.startswith("tabjoint") else (
            ORANGE if name.startswith("tabpfn_nan") or name == "tabpfn_refit" else GREY
        )  # fmt: skip
        at = (p["seconds"], p["lead"])
        left.scatter(*at, s=64, color=colour, edgecolor="white", lw=2, zorder=3)
        left.annotate(label, at, xytext=(7, -3), **NOTE)
    nan = [entry[f"tabpfn_nan{s}"]["lead"] for s in ("", "_x2", "_x4", "_x8")]
    left.plot([entry["tabpfn_nan"]["seconds"]] * 4, nan, color=ORANGE, lw=1, ls=":")
    left.annotate("averaged over 8 orders", (entry["tabpfn_nan"]["seconds"], nan[-1]),
                  xytext=(7, 4), **NOTE)  # fmt: skip
    left.axhline(0, color=INK, lw=1)
    left.set_xscale("log")
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    left.set_xlabel(
        "CPU seconds per task (refit projected from another run)", color=INK
    )
    left.set_ylabel("lead over the copula, nats per missing cell", color=INK)
    left.set_title("256 held-out rows, 256 context rows", loc="left", color=INK,
                   fontsize=12)  # fmt: skip

    for name, label in LABELS.items():
        if name not in result["16/256"] or name == "tabpfn_copula":
            continue  # same cost as TabPFN marginals + kernel
        cost = [result[f"{h}/256"][name]["seconds"] for h in WORKLOADS]
        colour = BLUE if name.startswith("tabjoint") else (
            ORANGE if name in ("tabpfn_nan", "tabpfn_refit") else GREY
        )  # fmt: skip
        right.plot(WORKLOADS, cost, color=colour, lw=2, marker="o", ms=5)
        right.annotate(label, (WORKLOADS[-1], cost[-1]), xytext=(6, 0), va="center",
                       **NOTE)  # fmt: skip
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(WORKLOADS, [str(h) for h in WORKLOADS])
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    right.set_xlim(12, 1400)
    right.set_xlabel("held-out rows per task, each missing its own cells", color=INK)
    right.set_ylabel("CPU seconds per task", color=INK)
    right.set_title("Cost against workload", loc="left", color=INK, fontsize=12)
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
