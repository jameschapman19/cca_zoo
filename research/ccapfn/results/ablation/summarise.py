"""What each knockout of the kernel head costs, per table and on the median.

Reads real.json and discrete.json from ablate.py, pairs every task with the
same task in results/real_baselines or results/discrete, and writes
summary.json and ablation.png here. A knockout's cost on a table is how much
chained TabPFN's lead on whole rows grows, averaged over the table's settings.

Run from research/ccapfn: python results/ablation/summarise.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent

KEEP = 0.01  # median cost above which a component stays
INK, MUTED, GRID, BLUE, ORANGE = "#1F2328", "#6E7781", "#EAEEF2", "#2F6DB5", "#C4661F"


def baselines(name: str) -> dict:
    """Chained TabPFN's scores for one benchmark, by setting."""
    if name == "real":
        return json.loads((RESULTS / "real_baselines" / "evaluation.json").read_text())
    out: dict = {}
    for path in sorted((RESULTS / "discrete").glob("shard*.json")):
        out.update(json.loads(path.read_text()))
    return out


def costs(found: dict, base: dict) -> dict:
    """Each knockout's cost per table (knockout -> table -> nats per cell)."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for key, cell in found.items():
        rival = np.array(
            base[key]["tasks"]["tabpfn"]["joint"][: len(cell["full"]["joint"])]
        )
        full = (rival - np.array(cell["full"]["joint"])).mean()
        for knockout, values in cell.items():
            lead = (rival - np.array(values["joint"])).mean()
            groups[knockout][key.split("/")[0]].append(float(lead - full))
    return {
        k: {t: round(st.mean(v), 4) for t, v in sorted(ts.items())}
        for k, ts in groups.items()
    }


def main() -> None:
    """Both benchmarks, a verdict per component and the figure."""
    result = {}
    for name in ("real", "discrete"):
        path = HERE / f"{name}.json"
        if not path.exists():
            continue
        found = costs(json.loads(path.read_text()), baselines(name))
        median = {
            k: round(st.median(v.values()), 4) for k, v in found.items() if k != "full"
        }
        result[name] = {
            "median cost": median,
            "mean cost": {
                k: round(st.mean(v.values()), 4)
                for k, v in found.items()
                if k != "full"
            },
            "tables": found,
            "keep": {k: v > KEEP for k, v in median.items()},
        }
        print(name, len(found["full"]), "tables", median)
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    short = {
        "attention": "no learned attention in neighbourhoods",
        "distance": "no distance in neighbourhoods",
        "local": "no neighbourhood shape (table's covariance)",
        "pooling": "no shrinkage of the neighbourhood shape",
        "centre": "no pull towards the table's centre",
        "weights": "equal row weights",
        "spread": "one bandwidth per table",
        "rate": "no row-count slopes",
    }
    styles = {
        "real": ("Continuous columns", BLUE, 0.17),
        "discrete": ("Discrete columns kept", ORANGE, -0.17),
    }
    order = sorted(
        short, key=lambda k: -max(f["median cost"][k] for f in result.values())
    )
    fig, ax = plt.subplots(figsize=(13.33, 5.6))
    for name, found in result.items():
        title, colour, shift = styles[name]
        for i, k in enumerate(order):
            values = np.clip(list(found["tables"][k].values()), -0.2, 1.0)
            ax.scatter(values, np.full(len(values), i + shift), s=16, color=colour,
                       alpha=0.4, lw=0)  # fmt: skip
            label = f"{title}: tables, median" if i == 0 else None
            middle = found["median cost"][k]
            ys = [i + shift - 0.13, i + shift + 0.13]
            ax.plot([middle, middle], ys, color=colour, lw=3, label=label)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(KEEP, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(
        KEEP + 0.01,
        len(order) - 0.45,
        "keep line: 0.01 on the median",
        color=MUTED,
        fontsize=8.5,
    )
    ax.set_yticks(range(len(order)), [short[k] for k in order], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel(
        "nats per cell lost with the component switched off, per table (clipped at 1)",
        color=INK,
    )
    ax.set_title(
        "What each part of the kernel head is worth, nothing retrained",
        loc="left",
        color=INK,
        fontsize=12,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "ablation.png", dpi=200)


if __name__ == "__main__":
    main()
