"""Chained TabPFN against our causal-prior head with discrete columns kept.

Merges the four shards of evaluate_real --discrete (every numeric column with
at least 3 values; lattice columns scored as level probabilities) and pairs
each table with the continuous-only benchmark: chained TabPFN from
results/real_baselines and the same head from results/causal_cpu_10h. Leads
are chained TabPFN's log-likelihood minus ours in nats per cell, a table's
median over its widths and context sizes.

Run from research/ccapfn: python results/discrete/summarise.py <openml cache>
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from evaluate_real import continuous, fetch

HERE = Path(__file__).parent
RESULTS = HERE.parent
QUERIES = {
    "joint": "whole rows",
    "given": "view 2 given view 1",
    "single": "one column",
}
ROWS = (32, 64, 128, 256)
LABELLED = {
    "fps_benchmark", "video_transcoding", "naval_propulsion_plant",
    "airfoil_self_noise", "energy_efficiency", "diamonds", "brazilian_houses",
    "concrete_compressive_strength", "student_performance_por",
    "auction_verification", "geographical_origin_of_music",
}  # fmt: skip
INK, MUTED = "#1F2328", "#6E7781"
BLUE, BROWN, GREY = "#2F6DB5", "#B4541A", "#8C959F"


def lead(cell: dict, query: str, ours: str = "causal") -> float:
    """Chained TabPFN's lead over our head on one cell."""
    return cell["loglik"]["tabpfn"][query] - cell["loglik"][ours][query]


def by_table(cells: dict, query: str, ours: str = "causal") -> dict[str, float]:
    """Each table's median lead over its cells."""
    found: dict[str, list[float]] = {}
    for key, cell in cells.items():
        found.setdefault(key.split("/")[0], []).append(lead(cell, query, ours))
    return {t: statistics.median(v) for t, v in sorted(found.items())}


def by_rows(cells: dict, tables: set[str]) -> list[float]:
    """Median over ``tables`` of each table's mean whole-row lead, per context size."""
    medians = []
    for n in ROWS:
        found: dict[str, list[float]] = {}
        for key, cell in cells.items():
            table, _, rows = key.split("/")
            if table in tables and int(rows) == n:
                found.setdefault(table, []).append(lead(cell, "joint"))
        medians.append(statistics.median(statistics.mean(v) for v in found.values()))
    return medians


def main(cache: Path) -> None:
    """Merge the shards, pair them with the continuous benchmark, summarise, plot."""
    cells = {}
    for shard in sorted(HERE.glob("shard*.json")):
        cells |= json.loads(shard.read_text())
    tables = sorted({key.split("/")[0] for key in cells})
    found = fetch(cache)
    counts = {}
    for table in tables:
        path, ignored = found[table]
        frame = pd.read_parquet(path)
        counts[table] = (
            continuous(frame, ignored, discrete=True).shape[1],
            continuous(frame, ignored).shape[1],
        )
    share = {t: 1 - c / d for t, (d, c) in counts.items()}
    plain = {t for t, (d, c) in counts.items() if d == c}

    reference = json.loads((RESULTS / "real_baselines/evaluation.json").read_text())
    ours = json.loads((RESULTS / "causal_cpu_10h/real_evaluation.json").read_text())
    paired = {k: {"loglik": {"tabpfn": reference[k]["loglik"]["tabpfn"],
                             "causal": ours[k]["loglik"]["causal10h"]}}
              for k in ours if k in reference}  # fmt: skip
    both = sorted({k.split("/")[0] for k in paired})

    summary = {"tables": {}, "overall": {}}
    for q in QUERIES:
        kept, only = by_table(cells, q), by_table(paired, q)
        for t in tables:
            entry = summary["tables"].setdefault(
                t, {"columns": counts[t][0], "continuous_columns": counts[t][1]}
            )
            entry[q] = {"discrete_kept": round(kept[t], 4)}
            if t in only:
                entry[q]["continuous_only"] = round(only[t], 4)
        summary["overall"][q] = {
            "median_30": round(statistics.median(kept.values()), 4),
            "mean_30": round(statistics.mean(kept.values()), 4),
            "tabpfn_ahead": sum(v > 0 for v in kept.values()),
            "median_23_discrete_kept": round(
                statistics.median(kept[t] for t in both), 4
            ),
            "median_23_continuous_only": round(statistics.median(only.values()), 4),
        }
    summary["by_rows"] = {
        "rows": list(ROWS),
        "no_discrete_added": [round(x, 4) for x in by_rows(cells, plain)],
        "discrete_added": [round(x, 4) for x in by_rows(cells, set(tables) - plain)],
        "continuous_only": [round(x, 4) for x in by_rows(paired, set(both))],
        "tables": {"no_discrete_added": sorted(plain)},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["overall"], indent=1))
    plot(by_table(cells, "joint"), share, plain, summary["by_rows"])


def plot(kept: dict, share: dict, plain: set, rows: dict) -> None:
    """Lead against the share of discrete columns, and against context size."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.33, 5.6))
    for ax in (left, right):
        ax.axhline(0, color=GREY, lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="y", color="#EAEEF2", lw=0.8)
        ax.set_axisbelow(True)

    for t, y in kept.items():
        colour = GREY if t in plain else BROWN
        left.scatter(share[t], y, s=64, color=colour, edgecolor="white", lw=2, zorder=3)
        if t in LABELLED:
            name = t.replace("_", " ")
            left.annotate(
                name, (share[t], y), xytext=(7, -3), textcoords="offset points",
                fontsize=9, color=INK,
            )  # fmt: skip
    left.scatter([], [], s=64, color=GREY, label="no discrete columns added")
    left.scatter([], [], s=64, color=BROWN, label="discrete columns added")
    left.legend(frameon=False, loc="upper left", fontsize=10)
    left.set_xlim(-0.04, 1.38)
    left.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "all"])
    left.set_xlabel("share of the table's columns that are discrete", color=INK)
    left.set_ylabel("chained TabPFN's lead, nats per cell (whole rows)", color=INK)
    left.set_title("Per table: the largest gaps are on tables with discrete columns",
                   loc="left", color=INK, fontsize=12)  # fmt: skip

    series = (
        ("discrete_added", "discrete kept, tables that gained some", BROWN, "-"),
        ("no_discrete_added", "discrete kept, tables that gained none", GREY, "-"),
        ("continuous_only", "continuous columns only (23 tables)", BLUE, "--"),
    )
    nudge = {"discrete_added": 0, "no_discrete_added": -7, "continuous_only": 4}
    for key, label, colour, style in series:
        right.plot(rows["rows"], rows[key], style, color=colour, lw=2, marker="o",
                   ms=8, mec="white", mew=2, label=label)  # fmt: skip
        end = (rows["rows"][-1], rows[key][-1])
        right.annotate(f"{end[1]:.2f}", end, xytext=(8, nudge[key] - 3),
                       textcoords="offset points", fontsize=9, color=INK)  # fmt: skip
    right.set_xscale("log", base=2)
    right.set_xticks(rows["rows"], [str(n) for n in rows["rows"]])
    right.set_xlim(26, 330)
    right.set_ylim(0, 0.78)
    right.set_xlabel("context rows", color=INK)
    right.set_ylabel("median lead over tables, nats per cell", color=INK)
    right.set_title("By context size: discrete columns open a gap, widest past 64 rows",
                    loc="left", color=INK, fontsize=12)  # fmt: skip
    right.legend(frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "discrete.png", dpi=200)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
