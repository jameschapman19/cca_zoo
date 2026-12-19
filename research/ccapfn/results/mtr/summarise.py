"""Summarise the Mulan multi-target benchmark against a single sampled chain.

Each score is lower-is-better on standardised targets. For each table and split,
a method's score is compared with the mean of the four single fixed-order chains
on the same test rows: improvement = 1 - method / chain. Intervals are paired
bootstrap 95% intervals over test rows, pooled across splits. Order spread is the
range of the four chains' means relative to their average.

Usage: python summarise.py [shard.json ...]  (defaults to every *.json here)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
SCORES = ("diff", "sum", "variogram", "crps", "energy")
METHODS = ("independent", "copula", "mixture", "tabjoint")
CHAINS = tuple(f"chain_{k}" for k in range(4))
DRAWS = 2000


def load(paths: list[Path]) -> dict[str, list[dict]]:
    """Group the splits of every shard file by table."""
    runs = defaultdict(list)
    for path in paths:
        for key, run in json.loads(path.read_text()).items():
            runs[key.split("/")[0]].append(run)
    return runs


def improvement(
    runs: list[dict], method: str, score: str, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Pooled improvement over the chain mean, with a paired row bootstrap."""
    ours = np.concatenate([r["scores"][method][score] for r in runs])
    chain = np.concatenate(
        [np.mean([r["scores"][c][score] for c in CHAINS], 0) for r in runs]
    )
    pick = rng.integers(0, len(ours), (DRAWS, len(ours)))
    boot = 1 - ours[pick].mean(1) / chain[pick].mean(1)
    return 1 - ours.mean() / chain.mean(), *np.percentile(boot, [2.5, 97.5])


def spread(runs: list[dict], score: str) -> float:
    """Range of the four single chains' means, relative to their average."""
    means = np.array(
        [[np.mean(r["scores"][c][score]) for c in CHAINS] for r in runs]
    ).mean(0)
    return (means.max() - means.min()) / means.mean()


def main() -> None:
    """Write summary.json and improvement.png, and print the headline table."""
    paths = [Path(p) for p in sys.argv[1:]] or sorted(HERE.glob("*.json"))
    paths = [p for p in paths if p.name != "summary.json"]
    runs = load(paths)
    rng = np.random.default_rng(0)
    summary = {}
    for table, rs in sorted(
        runs.items(), key=lambda kv: np.mean([r["dependence"] for r in kv[1]])
    ):
        summary[table] = {
            "dependence": round(float(np.mean([r["dependence"] for r in rs])), 3),
            "targets": rs[0]["targets"],
            "test_rows": sum(r["test"] for r in rs),
            "order_spread": {s: round(float(spread(rs, s)), 4) for s in SCORES},
            "improvement": {
                m: {
                    s: [round(float(x), 4) for x in improvement(rs, m, s, rng)]
                    for s in SCORES
                }
                for m in METHODS
                if all(m in r["scores"] for r in rs)
            },
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6), sharey=True)
    colours = {
        "independent": "#8a8a8a",
        "copula": "#2a78b5",
        "mixture": "#d9822b",
        "tabjoint": "#3a9a5b",
    }
    tables = list(summary)
    for ax, score in zip(axes, ("diff", "sum", "variogram")):
        ax.axhline(0, color="#444", lw=1)
        for k, m in enumerate(METHODS):
            have = [t for t in tables if m in summary[t]["improvement"]]
            val = np.array([summary[t]["improvement"][m][score] for t in have])
            xs = np.array([summary[t]["dependence"] for t in have])
            jitter = (k - 1.5) * 0.004
            ax.errorbar(
                xs + jitter,
                100 * val[:, 0],
                yerr=100 * np.abs(val[:, 1:].T - val[:, 0]),
                fmt="o",
                ms=6,
                lw=1.2,
                capsize=0,
                color=colours[m],
                label=m if score == "diff" else None,
            )
        ax.set_title(
            {
                "diff": "CRPS of pairwise differences",
                "sum": "CRPS of the sum",
                "variogram": "Variogram score",
            }[score],
            fontsize=11,
        )
        ax.set_xlabel("residual dependence (mean |corr| of out-of-fold PITs)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("improvement over one sampled chain (%)\nhigher is better")
    for ax in axes:
        ax.set_ylim(-60, 40)
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "improvement.png", dpi=200)

    for t, v in summary.items():
        imp = v["improvement"]
        diff = {m: 100 * imp[m]["diff"][0] for m in imp}
        var = {m: 100 * imp[m]["variogram"][0] for m in imp}
        cells = "  ".join(f"{m[:4]} {diff[m]:+6.1f} var {var[m]:+6.1f}" for m in imp)
        head = (
            f"{t:6s} dep {v['dependence']:.2f} spread {v['order_spread']['diff']:.3f}"
        )
        print(f"{head} | {cells}")


if __name__ == "__main__":
    main()
