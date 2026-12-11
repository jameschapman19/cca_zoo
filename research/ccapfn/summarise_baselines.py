"""Merge the real-table baseline runs, pair their tasks, and plot leads over the copula.

Every run of evaluate_real.py with --tasks 16 --held-out 64 scores the same
tasks and keeps each task's score, so runs over different scorers or shards
merge cell by cell. The copula is scored in every run; its per-task scores
must agree, which checks the pairing. Writes the merged evaluation, paired
comparisons of chosen scorers (per cell and pooled per table), and a plot of
each scorer's mean lead over the copula against context rows, per query.

Run: python summarise_baselines.py run0/evaluation.json run1/evaluation.json ...
         --out results/real_baselines
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

QUERIES = {
    "joint": "whole rows",
    "given": "view 2 given view 1",
    "single": "one column",
}
COLOURS = {
    "anchored10h": "#2F6DB5",
    "tabpfn": "#C8691C",
    "tabpfn_copula": "#2E8B57",
    "tabpfn_kernel": "#7B4FA0",
}
NAMES = {
    "anchored10h": "anchored head (ours, 10 h)",
    "tabpfn": "chained TabPFN v2",
    "tabpfn_copula": "TabPFN marginals + copula",
    "tabpfn_kernel": "TabPFN marginals + kernel",
}
PAIRS = (("tabpfn", "anchored10h"), ("tabpfn", "tabpfn_copula"))


def merge(paths: list[Path]) -> dict:
    """Every run's cells, scorers merged; the shared copula scores must agree."""
    merged: dict = {}
    for path in paths:
        for cell, value in json.loads(path.read_text()).items():
            if cell not in merged:
                merged[cell] = value
                continue
            mine, theirs = merged[cell]["tasks"]["copula"], value["tasks"]["copula"]
            for q in mine:
                assert np.allclose(mine[q], theirs[q], atol=1e-4), (cell, q)
            for part in ("loglik", "se", "tasks"):
                merged[cell][part].update(value[part])
    return dict(sorted(merged.items()))


def paired(merged: dict, a: str, b: str) -> dict:
    """``a`` minus ``b`` per task: cells and tables where either leads by > 2 se."""
    out = {}
    for q in QUERIES:
        cells, tables = {}, {}
        for cell, value in merged.items():
            if a not in value["tasks"] or b not in value["tasks"]:
                continue
            diff = np.subtract(value["tasks"][a][q], value["tasks"][b][q])
            cells[cell] = diff
            tables.setdefault(cell.split("/")[0], []).append(diff)

        def verdict(groups: dict) -> dict:
            means = {k: float(np.mean(v)) for k, v in groups.items()}
            ses = {
                k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in groups.items()
            }
            return {
                "count": len(groups),
                "a_ahead": sum(means[k] > 2 * ses[k] for k in groups),
                "b_ahead": sum(means[k] < -2 * ses[k] for k in groups),
                "mean": float(np.mean(list(means.values()))),
                "by": {k: [round(means[k], 4), round(ses[k], 4)] for k in groups},
            }

        tables = {k: np.concatenate(v) for k, v in tables.items()}
        out[q] = {"cells": verdict(cells), "tables": verdict(tables)}
    return out


def leads(merged: dict) -> dict:
    """Mean lead over the copula per scorer, query and context size, over cells."""
    found: dict = {}
    for cell, value in merged.items():
        rows = int(cell.split("/")[2])
        for scorer, scores in value["loglik"].items():
            if scorer == "copula":
                continue
            for q in QUERIES:
                lead = scores[q] - value["loglik"]["copula"][q]
                found.setdefault(scorer, {}).setdefault(q, {}).setdefault(rows, [])
                found[scorer][q][rows].append(lead)
    return found


def plot(found: dict, path: Path) -> None:
    """Each scorer's mean lead over the copula against context rows, per query."""
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    for ax, (q, title) in zip(axes, QUERIES.items(), strict=True):
        for scorer, colour in COLOURS.items():
            if scorer not in found:
                continue
            rows = sorted(found[scorer][q])
            mean = [np.mean(found[scorer][q][r]) for r in rows]
            se = [
                np.std(found[scorer][q][r], ddof=1) / np.sqrt(len(found[scorer][q][r]))
                for r in rows
            ]
            ax.errorbar(rows, mean, yerr=se, color=colour, lw=2, marker="o", ms=5,
                        capsize=3, label=NAMES[scorer])  # fmt: skip
        ax.axhline(0, color="#8A929E", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("context rows")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E3E6EA", lw=0.8)
    axes[0].set_ylabel("lead over the copula (nats per cell)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    if "mixture" in found:
        worst = np.mean([np.mean(v) for v in found["mixture"]["joint"].values()])
        note = (
            f"Not shown: the BIC Gaussian mixture, {worst:.1f} nats per cell on whole "
            "rows (its components collapse onto context rows)."
        )
        fig.text(0.01, 0.01, note, fontsize=8.5, color="#5A6270")
    fig.suptitle("Real tables: mean lead over the Gaussian copula, over tables and "
                 "widths (bars: one standard error over cells)", fontsize=12, x=0.01,
                 ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=200)


def main() -> None:
    """Merge, compare, plot and write."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/real_baselines"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    merged = merge(args.runs)
    (args.out / "evaluation.json").write_text(json.dumps(merged))
    comparisons = {
        f"{a} - {b}": paired(merged, a, b)
        for a, b in PAIRS
        if any(a in v["tasks"] and b in v["tasks"] for v in merged.values())
    }
    (args.out / "paired.json").write_text(json.dumps(comparisons, indent=1))
    for name, result in comparisons.items():
        for q, verdicts in result.items():
            c, t = verdicts["cells"], verdicts["tables"]
            print(f"{name} [{q}]: mean {c['mean']:+.3f}; cells {c['a_ahead']}/"
                  f"{c['count']} vs {c['b_ahead']}; tables {t['a_ahead']}/{t['count']}"
                  f" vs {t['b_ahead']}")  # fmt: skip
    plot(leads(merged), args.out / "leads.png")


if __name__ == "__main__":
    main()
