"""Score TabCensus tests 1-3 against TABCENSUS.md's criteria and draw one figure.

Reads the GPU session's synthetic evaluation, drift and capacity files and the
three CPU shards of the real-table sweep from this folder; writes
``summary.json`` and ``census.png``.
"""

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
COLOURS = {
    "copula": "#8C959F",
    "em64": "#8250DF",
    "census64": "#6CA0DC",
    "census256": "#2F6DB5",
    "anchored": "#C4661F",
}
LABELS = {
    "copula": "Gaussian copula",
    "em64": "plain EM, 64 clusters",
    "census64": "learned EM, 64 clusters",
    "census256": "learned EM, 256 clusters",
    "anchored": "anchored head (previous best)",
}
ROWS = ("32", "64", "128", "256")


def test1() -> dict:
    cells = json.loads((HERE / "eval/evaluation.json").read_text())["cells"]
    excess = {
        m: {n: c[m]["joint_excess"] for n, c in cells.items()} for m in COLOURS
    }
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
    collapse = json.loads((HERE / "collapse.json").read_text())
    drift_file = HERE / "drift.json"
    drift = None
    if drift_file.exists():
        d = json.loads(drift_file.read_text())
        drift = {
            m: st.mean(abs(c[m]["drift"]) for c in d.values())
            for m in ("census64", "census256", "anchored")
        }
    criteria = {
        "1 within 0.01 of anchored": mean["census64"] - mean["anchored"] <= 0.01,
        "2 beats plain EM by 0.005": mean["em64"] - mean["census64"] >= 0.005,
        "3 256 beats 64 by 0.005": mean["census64"] - mean["census256"] >= 0.005,
        "4 drift no larger than anchored": None
        if drift is None
        else drift["census64"] <= drift["anchored"],
        "5 no collapse": collapse["census64"]["effective_median"] > 8,
    }
    return {
        "mean": mean,
        "by_rows": by_rows,
        "by_kind": by_kind,
        "drift": drift,
        "collapse": collapse,
        "criteria": criteria,
    }


def test2() -> dict:
    real = {}
    for i in range(3):
        real.update(json.loads((HERE / f"real_{i}.json").read_text()))
    narrow, wide = {}, {}
    for table, v in real.items():
        widths = sorted({int(k.split("/")[0]) for k in v})
        for k, x in v.items():
            c, shape, m = k.split("/")
            target = narrow if int(c) == widths[0] else wide
            target.setdefault(f"{shape}/{m}", {})[table] = x
    medians = {
        name: {s: st.median(d.values()) for s, d in group.items()}
        for name, group in (("narrow", narrow), ("wide", wide))
    }
    best = {}
    for name, group in (("narrow", narrow), ("wide", wide)):
        tables = group["diag/1"]
        best[name] = {
            t: max(group[f"diag/{m}"][t] for m in (1, 16, 64, 256) if t in group[f"diag/{m}"])
            for t in tables
        }
    passed = all(st.median(b.values()) > 0 for b in best.values())
    failing = {
        name: sorted(t for t, x in b.items() if x < 0) for name, b in best.items()
    }
    full_wins = {
        name: sum(
            max(group["full/4"][t], group["full/16"][t]) > best[name][t]
            for t in best[name]
        )
        for name, group in (("narrow", narrow), ("wide", wide))
    }
    return {
        "medians": medians,
        "median_best_diag": {k: st.median(v.values()) for k, v in best.items()},
        "tables": {k: len(v) for k, v in best.items()},
        "failing": failing,
        "full_beats_best_diag": full_wins,
        "passed": passed,
    }


def test3() -> dict:
    cap = json.loads((HERE / "capacity.json").read_text())
    out = {}
    for k, v in cap.items():
        kind, width, shape, m = k.split("/")
        out.setdefault(width, {}).setdefault(shape, {}).setdefault(int(m), []).append(v)
    return {
        w: {s: {m: st.mean(x) for m, x in sorted(d.items())} for s, d in shapes.items()}
        for w, shapes in out.items()
    }


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def draw(one: dict, two: dict, three: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    ax = axes[0]
    x = [int(r) for r in ROWS]
    for m, colour in COLOURS.items():
        ax.plot(x, one["by_rows"][m], color=colour, lw=2, marker="o", ms=5,
                label=LABELS[m])  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, ROWS)
    style(ax, "1. Trained models, synthetic tables", "rows in the table",
          "gap to the true density (nats per cell, lower is better)")  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)

    ax = axes[1]
    ms = (1, 16, 64, 256, 1024)
    for name, label, colour in (
        ("narrow", "independent-column clusters, up to 8 columns", "#6CA0DC"),
        ("wide", "same, tables cut at 16 columns", "#2F6DB5"),
    ):
        med = two["medians"][name]
        ax.plot(ms, [med[f"diag/{m}"] for m in ms], color=colour, lw=2,
                marker="o", ms=5, label=label)  # fmt: skip
        ax.scatter([4, 16], [med["full/4"], med["full/16"]], color=colour,
                   marker="D", s=46, edgecolor="white", zorder=3)  # fmt: skip
    ax.scatter([], [], color=MUTED, marker="D", s=46, label="clusters with tilted shapes")
    ax.axhline(0, color=INK, lw=1)
    ax.text(1.1, 0.01, "Gaussian copula", color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
    style(ax, "2. Fit by EM to 16,000 real rows (23 tables)", "number of clusters",
          "median gain over the copula (nats per cell)")  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")

    ax = axes[2]
    for width, colour in (("4", "#6CA0DC"), ("8", "#2F6DB5")):
        for shape, marker, ls in (("diag", "o", "-"), ("full", "D", "--")):
            d = three[width][shape]
            ax.plot(list(d), list(d.values()), color=colour, lw=2, ls=ls,
                    marker=marker, ms=5,
                    label=f"{'independent' if shape == 'diag' else 'tilted'}, {width} columns")  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
    style(ax, "3. Fit by EM to 16,000 synthetic rows", "number of clusters",
          "gap to the true density (nats per cell)")  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(HERE / "census.png", dpi=200)


def main() -> None:
    one, two, three = test1(), test2(), test3()
    (HERE / "summary.json").write_text(
        json.dumps({"test1": one, "test2": two, "test3": three}, indent=1)
    )
    draw(one, two, three)
    print(json.dumps({"criteria": one["criteria"], "mean": one["mean"],
                      "drift": one["drift"], "test2": two["passed"],
                      "median_best_diag": two["median_best_diag"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
