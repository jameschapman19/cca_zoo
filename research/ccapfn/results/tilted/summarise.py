"""Score TabCensus test 5 (tilted clusters) and draw one figure.

Reads the GPU session's synthetic evaluation, drift and real-table files from
this folder and test 4's real-table shards from ../census; writes
``summary.json`` and ``tilted.png``.
"""

import collections
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
COLOURS = {
    "copula": "#8C959F",
    "census64": "#6CA0DC",
    "tilted16": "#8250DF",
    "tilted64": "#2F6DB5",
    "anchored": "#C4661F",
}
LABELS = {
    "copula": "Gaussian copula",
    "census64": "64 independent-column clusters",
    "tilted16": "16 tilted clusters",
    "tilted64": "64 tilted clusters",
    "anchored": "anchored head (one bump per row)",
}
ROWS = ("32", "64", "128", "256")


def synthetic() -> dict:
    cells = json.loads((HERE / "eval/evaluation.json").read_text())["cells"]
    models = ("copula", "anchored", "census64", "rounds5", "tilted16", "tilted64")
    excess = {m: {n: c[m]["joint_excess"] for n, c in cells.items()} for m in models}
    mean = {m: st.mean(v.values()) for m, v in excess.items()}
    by_rows = {
        m: [st.mean(x for n, x in v.items() if n.endswith("/" + r)) for r in ROWS]
        for m, v in excess.items()
    }
    by_kind = {
        m: {
            k: st.mean(x for n, x in v.items() if n.startswith(k))
            for k in ("linear", "monotone", "flow")
        }
        for m, v in excess.items()
    }
    d = json.loads((HERE / "drift.json").read_text())
    drift = {m: st.mean(abs(c[m]["drift"]) for c in d.values()) for m in next(iter(d.values()))}
    best = min(("tilted16", "tilted64"), key=mean.get)
    criteria = {
        "A within 0.01 of anchored": mean[best] - mean["anchored"] <= 0.01,
        "B beats census64 by 0.01": mean["census64"] - mean[best] >= 0.01,
        "C five rounds beat three by 0.005": mean["census64"] - mean["rounds5"] >= 0.005,
        "D drift no larger than anchored": drift[best] <= drift["anchored"],
        "E tilted16 within 0.005 of tilted64": mean["tilted16"] - mean["tilted64"] <= 0.005,
    }
    return {"mean": mean, "by_rows": by_rows, "by_kind": by_kind, "drift": drift,
            "best": best, "criteria": criteria}  # fmt: skip


def real() -> dict:
    cells = {}
    for path in [*sorted((HERE.parent / "census").glob("evalreal_*.json")), HERE / "real/evaluation.json"]:
        for key, v in json.loads(path.read_text()).items():
            cells.setdefault(key, {}).update(v["loglik"])
    leads = {}
    for m in ("anchored", "census64", "census256", "em64", "rounds5", "tilted16", "tilted64"):
        per_table = collections.defaultdict(list)
        for key, v in cells.items():
            per_table[key.rsplit("/", 2)[0]].append(v[m]["joint"] - v["copula"]["joint"])
        leads[m] = {t: st.mean(x) for t, x in per_table.items()}
    return {
        "leads": leads,
        "median": {m: st.median(v.values()) for m, v in leads.items()},
        "ahead": {m: sum(x > 0 for x in v.values()) for m, v in leads.items()},
        "tables": len(leads["anchored"]),
    }


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def draw(syn: dict, rea: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    ax = axes[0]
    x = [int(r) for r in ROWS]
    for m, colour in COLOURS.items():
        ax.plot(x, syn["by_rows"][m], color=colour, lw=2, marker="o", ms=5,
                label=LABELS[m])  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, ROWS)
    ax.grid(color=GRID, lw=0.8)
    style(ax, "Synthetic tables: gap to the true density", "rows in the table",
          "nats per cell (lower is better)")  # fmt: skip
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)

    ax = axes[1]
    order = ("tilted64", "tilted16", "census64", "anchored")
    tables = sorted(rea["leads"]["anchored"], key=rea["leads"]["anchored"].get)
    for i, m in enumerate(order):
        vals = [rea["leads"][m][t] for t in tables]
        ax.scatter(vals, range(len(tables)), color=COLOURS[m], s=26,
                   edgecolor="white", linewidth=0.6, zorder=3 + i,
                   label=f"{LABELS[m]}: ahead on {rea['ahead'][m]}/{rea['tables']}")  # fmt: skip
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(tables)), [t.replace("_", " ") for t in tables], fontsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xscale("symlog", linthresh=0.2)
    ax.set_xticks([-0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5, 1], ["-0.5", "-0.2", "-0.1", "0", "0.1", "0.2", "0.5", "1"])
    style(ax, "Real tables: gain over the Gaussian copula", "nats per cell (right is better; scale stretched near zero)", "")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper center",
              bbox_to_anchor=(0.4, -0.13), ncol=2)  # fmt: skip
    fig.tight_layout()
    fig.savefig(HERE / "tilted.png", dpi=200)


def main() -> None:
    syn, rea = synthetic(), real()
    (HERE / "summary.json").write_text(json.dumps({"synthetic": syn, "real": rea}, indent=1))
    draw(syn, rea)
    print(json.dumps({"criteria": syn["criteria"], "mean": syn["mean"], "drift": syn["drift"],
                      "real median": rea["median"], "ahead": rea["ahead"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
