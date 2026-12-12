"""Merge missing-pattern runs, pair their tasks, and plot accuracy against compute.

Every run of evaluate_missing.py with the same --tasks and --held-out scores the
same tasks and missing patterns, so shards and later models merge cell by cell;
the copula's per-task scores must agree, which checks the pairing. Writes the
merged evaluation, paired comparisons of chosen scorers (per cell and pooled
per table), and a plot: each scorer's mean lead over the copula per missing
cell against its seconds per task, by context size, beside the chained
scorers' order gaps.

Run: python summarise_missing.py shard0/evaluation.json ... --out results/missing
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLOURS = {
    "tabjoint_tuned": "#1B3F7A",
    "tabjoint_frozen": "#4F86D9",
    "anchored10h": "#2F6DB5",
    "tabpfn_copula": "#2E8B57",
    "tabpfn_kernel": "#7B4FA0",
    "tabpfn_nan": "#E3A35B",
    "tabpfn_nan_x2": "#C8691C",
    "tabpfn_refit": "#7A3B0E",
}
NAMES = {
    "tabjoint_tuned": "TabJoint, TabPFN fine-tuned",
    "tabjoint_frozen": "TabJoint, TabPFN frozen",
    "anchored10h": "our anchored head (own body, 10 h)",
    "tabpfn_copula": "TabPFN marginals + copula",
    "tabpfn_kernel": "TabPFN marginals + kernel",
    "tabpfn_nan": "chained TabPFN, unknowns as NaN",
    "tabpfn_nan_x2": "chained TabPFN, NaN, 2 orders averaged",
    "tabpfn_refit": "chained TabPFN, refit per cell",
}
CONSISTENT = (
    "tabjoint_tuned",
    "tabjoint_frozen",
    "anchored10h",
    "tabpfn_copula",
    "tabpfn_kernel",
)
PAIRS = (
    ("tabpfn_refit", "tabpfn_nan"),
    ("tabpfn_refit", "anchored10h"),
    ("tabpfn_nan", "anchored10h"),
    ("tabpfn_refit", "tabjoint_frozen"),
    ("tabpfn_nan_x2", "tabjoint_frozen"),
    ("tabpfn_refit", "tabjoint_tuned"),
    ("tabpfn_nan_x2", "tabjoint_tuned"),
    ("tabjoint_frozen", "tabjoint_tuned"),
)
PER_CELL = ("loglik", "se", "seconds", "fits", "gap", "tasks")


def merge(paths: list[Path]) -> dict:
    """Every run's cells, scorers merged; the shared copula scores must agree."""
    merged: dict = {}
    for path in paths:
        for cell, value in json.loads(path.read_text()).items():
            if cell not in merged:
                merged[cell] = value
                continue
            mine, theirs = merged[cell]["tasks"]["copula"], value["tasks"]["copula"]
            assert np.allclose(mine, theirs, atol=1e-4), cell
            for part in PER_CELL:
                merged[cell][part].update(
                    {k: v for k, v in value[part].items() if k != "copula"}
                )
    return dict(sorted(merged.items()))


def paired(merged: dict, a: str, b: str) -> dict:
    """``a`` minus ``b`` per task: cells and tables where either leads by > 2 se."""
    cells, tables = {}, {}
    for cell, value in merged.items():
        if a not in value["tasks"] or b not in value["tasks"]:
            continue
        diff = np.subtract(value["tasks"][a], value["tasks"][b])
        cells[cell] = diff
        tables.setdefault(cell.split("/")[0], []).append(diff)

    def verdict(groups: dict) -> dict:
        means = {k: float(np.mean(v)) for k, v in groups.items()}
        ses = {k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in groups.items()}
        return {
            "count": len(groups),
            "a_ahead": sum(means[k] > 2 * ses[k] for k in groups),
            "b_ahead": sum(means[k] < -2 * ses[k] for k in groups),
            "mean": float(np.mean(list(means.values()))) if groups else None,
            "by": {k: [round(means[k], 4), round(ses[k], 4)] for k in groups},
        }

    tables = {k: np.concatenate(v) for k, v in tables.items()}
    return {"cells": verdict(cells), "tables": verdict(tables)}


def summary(merged: dict) -> dict:
    """Per scorer and context size: mean lead, its se over cells, seconds, fits."""
    found: dict = {}
    for cell, value in merged.items():
        rows = int(cell.split("/")[2])
        copula = value["loglik"]["copula"]
        for scorer, loglik in value["loglik"].items():
            entry = found.setdefault(scorer, {}).setdefault(
                rows, {"lead": [], "seconds": [], "fits": [], "gap": []}
            )
            entry["lead"].append(loglik - copula)
            base = scorer.removesuffix("_x2")
            entry["seconds"].append(value["seconds"][base])
            entry["fits"].append(value["fits"][base])
            if scorer in value["gap"]:
                entry["gap"].append(value["gap"][scorer])
    return {
        scorer: {
            rows: {
                "lead": float(np.mean(e["lead"])),
                "se": float(np.std(e["lead"], ddof=1) / np.sqrt(len(e["lead"]))),
                "seconds": float(np.mean(e["seconds"])),
                "fits": float(np.mean(e["fits"])),
                "gap": float(np.mean(e["gap"])) if e["gap"] else None,
                "cells": len(e["lead"]),
            }
            for rows, e in sorted(by.items())
        }
        for scorer, by in found.items()
    }


def plot(found: dict, path: Path) -> None:
    """Lead over the copula against seconds per task, and the order gaps."""
    sizes = sorted({r for by in found.values() for r in by})
    fig, axes = plt.subplots(
        1, len(sizes) + 1, figsize=(13.33, 5.6),
        gridspec_kw={"width_ratios": [1] * len(sizes) + [0.55]},
    )  # fmt: skip
    for ax, rows in zip(axes, sizes, strict=False):
        for scorer, colour in COLOURS.items():
            if scorer not in found or rows not in found[scorer]:
                continue
            e = found[scorer][rows]
            ax.errorbar(
                e["seconds"], e["lead"], yerr=e["se"],
                fmt="o" if scorer in CONSISTENT else "s", color=colour, ms=8,
                capsize=3, lw=1.5, markeredgecolor="white", markeredgewidth=1.5,
                label=NAMES[scorer],
            )  # fmt: skip
        ax.axhline(0, color="#8A8F98", lw=1)
        ax.annotate(
            "copula", (0.01, 0), xycoords=("axes fraction", "data"),
            xytext=(0, 4), textcoords="offset points", color="#5B6068", fontsize=9,
        )  # fmt: skip
        ax.set_xscale("log")
        ax.set_title(f"{rows} context rows")
        ax.set_xlabel("seconds per task (log scale)")
        ax.grid(alpha=0.3, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    ends = [
        e["lead"] + sign * e["se"]
        for by in found.values()
        for e in by.values()
        for sign in (-1, 1)
    ]
    pad = 0.06 * (max(ends) - min(ends))
    for ax in axes[: len(sizes)]:
        ax.set_ylim(min(ends) - pad, max(ends) + pad)
    axes[0].set_ylabel("lead over the copula (nats per missing cell)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    gaps = axes[-1]
    measured = [
        (scorer, rows, found[scorer][rows]["gap"])
        for scorer in ("tabpfn_nan", "tabpfn_refit")
        for rows in sizes
        if scorer in found and found[scorer].get(rows, {}).get("gap") is not None
    ]
    for i, (scorer, rows, gap) in enumerate(measured):
        gaps.barh(i, gap, height=0.6, color=COLOURS[scorer])
    gaps.set_yticks(
        range(len(measured)),
        [
            f"{'NaN' if s == 'tabpfn_nan' else 'refit'}, {r} rows"
            for s, r, _ in measured
        ],
        fontsize=9,
    )
    gaps.invert_yaxis()
    gaps.set_xlabel("nats per missing cell\n(every consistent joint: 0)")
    gaps.set_title("chained TabPFN's order gap")
    gaps.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Each held-out row misses its own cells: imputation accuracy against compute",
        x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(path, dpi=200)


def main() -> None:
    """Merge, pair, summarise and plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/missing"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    merged = merge(args.runs)
    (args.out / "evaluation.json").write_text(json.dumps(merged, indent=1))
    found = summary(merged)
    pairs = {
        f"{a} - {b}": paired(merged, a, b)
        for a, b in PAIRS
        if any(a in v["tasks"] and b in v["tasks"] for v in merged.values())
    }
    (args.out / "summary.json").write_text(
        json.dumps({"by_rows": found, "paired": pairs}, indent=1)
    )
    for label, p in pairs.items():
        c, t = p["cells"], p["tables"]
        print(
            f"{label}: mean {c['mean']:+.3f}; cells {c['a_ahead']}/{c['count']} vs "
            f"{c['b_ahead']}; tables {t['a_ahead']}/{t['count']} vs {t['b_ahead']}"
        )
    for scorer, by in found.items():
        print(
            scorer,
            {r: f"{e['lead']:+.3f} ({e['seconds']:.1f}s, gap {e['gap']})"
             for r, e in by.items()},
        )  # fmt: skip
    plot(found, args.out / "accuracy_compute.png")


if __name__ == "__main__":
    main()
