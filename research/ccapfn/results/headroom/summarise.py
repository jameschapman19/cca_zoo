"""Chained TabPFN's lead over each head variant from headroom.py, per table.

Pairs every task with the same task in results/real_baselines (continuous
columns) or results/discrete (discrete columns kept), and writes summary.json
and headroom.png here.

Run from research/ccapfn: python results/headroom/summarise.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent
QUERIES = ("joint", "given", "single")
PLOTTED = ("base", "shapes", "both", "product", "product_tails")  # the figure's
FEWEST = 64  # spare rows below which a setting's tuning is not trusted
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
COLOURS = {"base": "#8C959F", "tuned": "#C4661F", "shapes": "#2F6DB5",
           "levels": "#1F7A4D", "select": "#8250DF", "tails": "#B35900",
           "both": "#0B3D91", "product": "#C4661F",
           "product_tails": "#E8A86E"}  # fmt: skip
NAMES = {
    "base": "trained head",
    "tuned": "+ best table settings",
    "shapes": "+ a bandwidth per column",
    "levels": "+ level kernel for discrete columns",
    "select": "bandwidth per column chosen from the context",
    "tails": "+ best table settings, Student t kernels",
    "both": "+ a bandwidth per column, Student t kernels",
    "product": "product kernels, a bandwidth per column",
    "product_tails": "product kernels, a bandwidth per column, t tails",
}


def read(path: Path) -> dict:
    """One JSON file, or the cells of every shard*.json in a folder, merged."""
    if path.is_file():
        return json.loads(path.read_text())
    out: dict = {}
    for part in sorted(path.glob("shard*.json")):
        out.update(json.loads(part.read_text()))
    return out


def leads(found: dict, base: dict) -> dict:
    """Chained TabPFN's lead (table -> variant -> query), mean over settings."""
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, cell in found.items():
        if cell.get("spare", 256) < FEWEST:  # shards started before the count was kept
            continue
        rival = base[key]["tasks"]["tabpfn"]
        for variant, values in cell.items():
            if variant == "spare":
                continue
            for q in QUERIES:
                lead = np.array(rival[q]) - np.array(values[q])
                groups[key.split("/")[0]][variant][q].append(float(lead.mean()))
    return {
        t: {v: {q: round(st.mean(x), 4) for q, x in qs.items()} for v, qs in vs.items()}
        for t, vs in sorted(groups.items())
    }


def benchmark(name: str, base: Path) -> dict:
    """Per-table leads, their medians and the share of the gap each variant closes."""
    found = {}
    for path in sorted(HERE.glob(f"{name}*.json")):
        found.update(json.loads(path.read_text()))
    tables = leads(found, read(base))
    variants = list(next(iter(tables.values())))
    median = {
        v: {q: round(st.median(tables[t][v][q] for t in tables), 4) for q in QUERIES}
        for v in variants
    }
    closed = {
        v: round(
            st.median(
                1 - tables[t][v]["joint"] / tables[t]["base"]["joint"]
                for t in tables
                if tables[t]["base"]["joint"] > 0.05
            ),
            3,
        )
        for v in variants
    }
    recovered = {
        t: round(
            (tables[t]["base"]["joint"] - tables[t]["select"]["joint"])
            / (tables[t]["base"]["joint"] - tables[t]["shapes"]["joint"]),
            2,
        )
        for t in tables
        if tables[t]["base"]["joint"] - tables[t]["shapes"]["joint"] > 0.02
    }
    return {
        "tables": tables,
        "median": median,
        "share of the gap closed": closed,
        "share of the per-column gain the selector recovers": recovered,
    }


def plot(result: dict) -> None:
    """Per table: chained TabPFN's lead over each variant, both benchmarks."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    titles = {"continuous": "Continuous columns", "discrete": "Discrete columns kept"}
    for ax, (bench, found) in zip(axes, result.items(), strict=True):
        tables = found["tables"]
        order = sorted(tables, key=lambda t: tables[t]["base"]["joint"])
        variants = [v for v in PLOTTED if v in next(iter(tables.values()))]
        for i, t in enumerate(order):
            values = [tables[t][v]["joint"] for v in variants]
            ax.plot([min(values), max(values)], [i, i], color=GRID, lw=3, zorder=1)
            for v in variants:
                ax.scatter(tables[t][v]["joint"], i, s=46, color=COLOURS[v],
                           edgecolor="white", lw=1.5, zorder=3,
                           label=NAMES[v] if i == 0 else None)  # fmt: skip
        ax.set_yticks(range(len(order)), [t.replace("_", " ") for t in order],
                      fontsize=8.5)  # fmt: skip
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("chained TabPFN's lead on whole rows, nats per cell", color=INK)
        ax.set_title(titles[bench], loc="left", color=INK, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(PLOTTED),
               fontsize=9)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "headroom.png", dpi=200)


def main() -> None:
    """Both benchmarks, then the figure."""
    result = {
        "continuous": benchmark("cont", RESULTS / "real_baselines" / "evaluation.json"),
        "discrete": benchmark("disc", RESULTS / "discrete"),
    }
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    for bench, found in result.items():
        print(bench, {v: m["joint"] for v, m in found["median"].items()})
        print("  gap closed", found["share of the gap closed"])
        print(
            "  recovered", found["share of the per-column gain the selector recovers"]
        )
    plot(result)


if __name__ == "__main__":
    main()
