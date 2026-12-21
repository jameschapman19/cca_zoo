"""Contextual anomalies: detection against compute, and the chain's flag lists by order.

Reads results/frontier/anomaly/*.json (evaluate_anomaly outputs; later passes
add models for the same tables) and writes summary.json and anomaly.png there.

Run from research/ccapfn: python results/frontier/summarise_anomaly.py
"""

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent / "anomaly"
LABELS = {
    "clusters_x4": "cluster head, 4 passes",
    "clusters": "cluster head",
    "tabjoint_x4": "first TabJoint, 4 passes",
    "kernel": "kernel head (own body)",
    "causal": "anchored head (own body)",
    "tabpfn_kernel": "TabPFN marginals + kernel",
    "tabpfn_copula": "TabPFN marginals + copula",
    "copula": "Gaussian copula",
}
ORDERS = (1, 2, 4, 8)
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE, GREY = "#2F6DB5", "#C4661F", "#8C959F"
NOTE = {"textcoords": "offset points", "fontsize": 9, "color": INK}


def merged() -> dict:
    """Every table's scores from every pass."""
    tables: dict = {}
    for path in sorted(HERE.glob("*.json")):
        if path.name == "summary.json":
            continue
        for table, cell in json.loads(path.read_text()).items():
            entry = tables.setdefault(table, {"auroc": {}, "seconds": {}})
            if "copula" in entry["auroc"]:
                assert abs(entry["auroc"]["copula"] - cell["auroc"]["copula"]) < 1e-9
            entry["auroc"].update(cell["auroc"])
            entry["seconds"].update(cell["seconds"])
            entry.setdefault("agreement", {}).update(cell.get("agreement", {}))
    return tables


def summary(tables: dict) -> dict:
    """Median AUROC and seconds per task per scorer; the chain per order count."""
    points = {}
    for name in LABELS:
        found = [t for t in tables.values() if name in t["auroc"]]
        if found:
            points[name] = {
                "auroc": st.median(t["auroc"][name] for t in found),
                "seconds": st.median(t["seconds"][name] for t in found),
            }
    for k in ORDERS:
        key = "tabpfn_chain" if k == 1 else f"tabpfn_chain_x{k}"
        # The chain's seconds cover all 8 orders; k of them cost k/8 of that.
        points[f"chain_x{k}"] = {
            "auroc": st.median(t["auroc"][key] for t in tables.values()),
            "seconds": st.median(
                t["seconds"]["tabpfn_chain"] * k / 8 for t in tables.values()
            ),
        }
    agreement = {
        t: v["agreement"]["tabpfn_chain"]
        for t, v in tables.items()
        if "tabpfn_chain" in v["agreement"]
    }
    spread = {
        t: max(v["auroc"]["tabpfn_chain_orders"])
        - min(v["auroc"]["tabpfn_chain_orders"])
        for t, v in tables.items()
    }
    return {
        "points": points,
        "agreement": agreement,
        "median jaccard": st.median(a["jaccard"] for a in agreement.values()),
        "median spearman": st.median(a["spearman"] for a in agreement.values()),
        "largest AUROC spread over orders": max(spread.values()),
    }


def plot(result: dict) -> None:
    """AUROC against seconds per task, and the chain's flag-list overlap per table."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    points = result["points"]
    chain = [points[f"chain_x{k}"] for k in ORDERS]
    left.plot([p["seconds"] for p in chain], [p["auroc"] for p in chain], color=ORANGE,
              lw=2, marker="o", ms=7, zorder=3)  # fmt: skip
    for k, p in zip(ORDERS, chain, strict=True):
        at = (p["seconds"], p["auroc"])
        left.annotate(f"{k}" if k < 8 else "8 orders", at, xytext=(0, -16),
                      ha="center", **NOTE)  # fmt: skip
    left.annotate("chained TabPFN", (chain[0]["seconds"], chain[0]["auroc"]),
                  xytext=(-8, 0), ha="right", va="center", **NOTE)  # fmt: skip
    for name, label in LABELS.items():
        if name in points:
            p = points[name]
            colour = BLUE if name.startswith("clusters") else GREY
            at = (p["seconds"], p["auroc"])
            left.scatter(*at, s=64, color=colour, edgecolor="white", lw=2, zorder=3)
            left.annotate(label, at, xytext=(7, -3), **NOTE)
    left.set_xscale("log")
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    left.set_xlabel(
        "CPU seconds per task (256 context rows, 256 rows scored)", color=INK
    )
    left.set_ylabel("AUROC, median over 23 tables", color=INK)
    left.set_title("Detection against compute", loc="left", color=INK, fontsize=12)

    agreement = result["agreement"]
    order = sorted(agreement, key=lambda t: agreement[t]["jaccard"])
    values = [agreement[t]["jaccard"] for t in order]
    right.barh(range(len(order)), values, color=ORANGE, height=0.7)
    right.set_yticks(
        range(len(order)), [t.replace("_", " ") for t in order], fontsize=8.5
    )
    right.axvline(1, color=INK, lw=1)
    right.annotate("any one joint", (1, len(order) - 0.5), xytext=(-4, 0), ha="right",
                   **NOTE)  # fmt: skip
    right.set_xlim(0, 1.02)
    right.set_xlabel("overlap of the top-10% flag lists between two column orders",
                     color=INK)  # fmt: skip
    right.set_title("Chained TabPFN flags different rows in different orders",
                    loc="left", color=INK, fontsize=12)  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "anomaly.png", dpi=200)


def main() -> None:
    """Merge, summarise, plot."""
    result = summary(merged())
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "agreement"}, indent=1))
    plot(result)


if __name__ == "__main__":
    main()
