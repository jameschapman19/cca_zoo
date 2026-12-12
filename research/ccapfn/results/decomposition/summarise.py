"""Split chained TabPFN's lead into its marginals and its dependence model.

Merges the decomposition shards (TabPFN's marginals with a Gaussian copula,
and with a kernel on its normal scores) and pairs them, cell by cell, with
chained TabPFN (results/real_baselines) and our own-body kernel head after 70
minutes (results/kernel_vs_anchored): every run scores the same tasks, which
the copula's matching scores confirm. Leads are over the copula in nats per
cell, averaged over each table's cells.

Run from research/ccapfn: python results/decomposition/summarise.py
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent
QUERIES = {"joint": "whole rows", "given": "view 2 given view 1"}
SCORERS = {  # name: (label, colour, marker)
    "chained": ("chained TabPFN", "#7A3B0E", "s"),
    "tabpfn_copula": ("TabPFN marginals + copula", "#2E8B57", "o"),
    "tabpfn_kernel": ("TabPFN marginals + kernel", "#7B4FA0", "o"),
    "own_kernel": ("our kernel head (own body, 70 min)", "#2F6DB5", "o"),
}
CLIP = (-0.5, 1.2)


def merged() -> dict:
    """Every cell's log-likelihoods, keyed as in SCORERS plus the copula."""
    cells = {}
    for shard in sorted(HERE.glob("shard*.json")):
        cells |= json.loads(shard.read_text())
    others = {
        "chained": (RESULTS / "real_baselines/evaluation.json", "tabpfn"),
        "own_kernel": (RESULTS / "kernel_vs_anchored/real.json", "kernel"),
    }
    for name, (path, key) in others.items():
        found = json.loads(path.read_text())
        assert found.keys() == cells.keys(), path
        for cell, value in found.items():
            mine, theirs = cells[cell]["loglik"]["copula"], value["loglik"]["copula"]
            assert all(abs(mine[q] - theirs[q]) < 1e-6 for q in QUERIES), cell
            cells[cell]["loglik"][name] = value["loglik"][key]
    return cells


def leads(cells: dict) -> dict:
    """Each table's mean lead over the copula, per scorer and query."""
    tables = sorted({cell.split("/")[0] for cell in cells})
    return {
        table: {
            name: {
                q: float(
                    np.mean(
                        [
                            v["loglik"][name][q] - v["loglik"]["copula"][q]
                            for cell, v in cells.items()
                            if cell.split("/")[0] == table
                        ]
                    )
                )
                for q in QUERIES
            }
            for name in SCORERS
        }
        for table in tables
    }


def summary(found: dict) -> dict:
    """Median and mean over tables of chained TabPFN's lead over each scorer."""
    out = {}
    for q in QUERIES:
        for name in [*list(SCORERS)[1:], "best_consistent"]:
            gaps = [
                by["chained"][q]
                - (
                    max(by[n][q] for n in list(SCORERS)[1:])
                    if name == "best_consistent"
                    else by[name][q]
                )
                for by in found.values()
            ]
            out[f"{q}: chained - {name}"] = {
                "median": round(statistics.median(gaps), 4),
                "mean": round(statistics.mean(gaps), 4),
                "chained ahead": sum(g > 0 for g in gaps),
            }
    return out


def plot(found: dict, path: Path) -> None:
    """Per-table leads over the copula, whole rows and conditionals."""
    order = sorted(found, key=lambda t: found[t]["chained"]["joint"])
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), sharey=True)
    for ax, (q, title) in zip(axes, QUERIES.items(), strict=True):
        for i, table in enumerate(order):
            values = [found[table][n][q] for n in SCORERS]
            ax.plot(
                np.clip([min(values), max(values)], *CLIP),
                [i, i],
                color="#D5D9DF",
                lw=1,
            )
        for name, (label, colour, marker) in SCORERS.items():
            x = np.array([found[t][name][q] for t in order])
            ax.scatter(
                np.clip(x, *CLIP), range(len(order)), s=36, color=colour,
                marker=marker, edgecolor="white", linewidth=1, zorder=3, label=label,
            )  # fmt: skip
            for i in np.nonzero((x < CLIP[0]) | (x > CLIP[1]))[0]:
                right = bool(x[i] > CLIP[1])
                ax.annotate(
                    f"{x[i]:.1f}", (CLIP[right], i), xytext=(6 if right else -6, -3),
                    textcoords="offset points", fontsize=8, color=colour,
                    ha="left" if right else "right",
                )  # fmt: skip
        ax.axvline(0, color="#8A8F98", lw=1)
        ax.set_xlim(CLIP[0] - 0.18, CLIP[1] + 0.18)
        ax.set_title(title)
        ax.set_xlabel(
            "lead over the copula (nats per cell; values beyond the axis printed)"
        )
        ax.grid(axis="x", alpha=0.3, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(order)), [t.replace("_", " ")[:24] for t in order])
    axes[0].tick_params(axis="y", labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(
        "Where chained TabPFN's lead comes from: its marginals or its dependence model",
        x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=200)


def main() -> None:
    """Merge, summarise, plot."""
    found = leads(merged())
    (HERE / "leads.json").write_text(json.dumps(found, indent=1))
    result = summary(found)
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    for key, value in result.items():
        print(key, value)
    plot(found, HERE / "decomposition.png")


if __name__ == "__main__":
    main()
