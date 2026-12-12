"""TabJoint's GPU run against the endpoints fixed in DESIGN.md.

Reads the fine-tuned arm's evaluations in tuned/, both arms' training logs,
and the baselines they pair with task by task (real_baselines, decomposition,
causal_cpu_10h, missing, discrete). Writes summary.json, headline.png and
missing.png here.

Run from research/ccapfn: python results/tabjoint_gpu/summarise.py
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
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE, GREY = "#2F6DB5", "#C4661F", "#8C959F"


def read(path: Path) -> dict:
    """One JSON file."""
    return json.loads(path.read_text())


def shards(folder: Path) -> dict:
    """The cells of every shard*.json in a folder, merged."""
    out: dict = {}
    for path in sorted(folder.glob("shard*.json")):
        out.update(read(path))
    return out


def per_table(values: dict[str, float]) -> dict[str, float]:
    """Each table's mean over its settings, from values keyed table/width/rows."""
    groups = defaultdict(list)
    for key, value in values.items():
        groups[key.split("/")[0]].append(value)
    return {t: st.mean(v) for t, v in sorted(groups.items())}


def leads(
    ours: dict, model: str, base: dict, query: str, rival: str = "tabpfn"
) -> dict:
    """The rival's lead over a model, nats per cell, per table."""
    paired = [k for k in ours if k in base and model in ours[k]["loglik"]]
    for k in paired:
        mine, theirs = ours[k]["tasks"]["copula"], base[k]["tasks"]["copula"]
        assert np.allclose(mine[query], theirs[query], atol=1e-4), k
    return per_table(
        {
            k: base[k]["loglik"][rival][query] - ours[k]["loglik"][model][query]
            for k in paired
        }
    )


def real() -> dict:
    """Primary and real-table secondary endpoints."""
    base = read(RESULTS / "real_baselines" / "evaluation.json")
    tuned = read(HERE / "tuned" / "real.json")
    snaps = read(HERE / "tuned" / "snapshots.json")
    causal = read(RESULTS / "causal_cpu_10h" / "real_evaluation.json")
    decomposition = shards(RESULTS / "decomposition")
    models = {
        "TabJoint, 4-member ensemble": (tuned, "tabjoint_tuned"),
        "TabJoint, one pass": (tuned, "tabjoint_tuned_single"),
        "TabJoint at 60 min": (snaps, "tabjoint_tuned_60min"),
        "TabJoint at 180 min": (snaps, "tabjoint_tuned_180min"),
        "causal-prior head, 20 h CPU": (causal, "causal10h"),
        "anchored head, 10 h CPU": (base, "anchored10h"),
        "TabPFN marginals + copula": (decomposition, "tabpfn_copula"),
        "TabPFN marginals + kernel": (decomposition, "tabpfn_kernel"),
        "Gaussian copula": (base, "copula"),
    }
    out: dict = {"median": {}, "tables": {}}
    for name, (source, model) in models.items():
        found = {q: leads(source, model, base, q) for q in QUERIES}
        out["median"][name] = {
            q: round(st.median(v.values()), 4) for q, v in found.items()
        }
        out["tables"][name] = {t: round(v, 4) for t, v in found["joint"].items()}
    headline = out["tables"]["TabJoint, 4-member ensemble"]
    out["within 0.05"] = sum(v <= 0.05 for v in headline.values())
    out["ahead of chained TabPFN"] = sum(v < 0 for v in headline.values())
    by_rows = {}
    for rows in (32, 64, 128, 256):
        cells = {k: v for k, v in tuned.items() if k.endswith(f"/{rows}")}
        found = leads(cells, "tabjoint_tuned", base, "joint")
        by_rows[rows] = round(st.median(found.values()), 4)
    out["by context rows"] = by_rows
    copula = out["tables"]["TabPFN marginals + copula"]
    closed = {
        t: round((copula[t] - headline[t]) / copula[t], 3)
        for t in copula
        if copula[t] > 0.05
    }
    out["share of the dependence gap closed"] = {
        "tables": closed,
        "median": round(st.median(closed.values()), 3),
    }
    return out


def missing() -> dict:
    """Each scorer's lead over TabJoint per missing cell, TabPFN's modes included."""
    base = read(RESULTS / "missing" / "evaluation.json")
    ours = read(HERE / "tuned" / "missing.json")
    rivals = {
        "TabPFN, unknowns as NaN": "tabpfn_nan",
        "TabPFN, NaN, 2 orders": "tabpfn_nan_x2",
        "TabPFN refitted per cell": "tabpfn_refit",
        "TabPFN marginals + copula": "tabpfn_copula",
        "TabPFN marginals + kernel": "tabpfn_kernel",
        "anchored head, 10 h CPU": "anchored10h",
    }
    out: dict = {}
    for rows in (64, 256):
        keys = [k for k in ours if k.endswith(f"/{rows}") and k in base]
        for k in keys:
            assert np.allclose(
                ours[k]["tasks"]["copula"], base[k]["tasks"]["copula"], atol=1e-4
            )
        entry = {}
        for name, rival in rivals.items():
            found = per_table(
                {
                    k: base[k]["loglik"][rival] - ours[k]["loglik"]["tabjoint_tuned"]
                    for k in keys
                }
            )
            fits = st.median(
                base[k]["fits"].get(rival.removesuffix("_x2"), 0) for k in keys
            )
            entry[name] = {
                "median lead": round(st.median(found.values()), 4),
                "tables TabJoint wins": sum(v < 0 for v in found.values()),
                "tables": len(found),
                "TabPFN fits per task": fits,
            }
        out[rows] = entry
    return out


def discrete() -> dict:
    """Chained TabPFN's lead with discrete columns kept, over two consistent heads."""
    base = shards(RESULTS / "discrete")
    ours = read(HERE / "tuned" / "discrete.json")
    keys = [k for k in ours if k in base]
    out = {}
    for name, (source, model) in {
        "TabJoint": (ours, "tabjoint_tuned"),
        "causal-prior head, 20 h CPU": (base, "causal"),
    }.items():
        found = {
            q: per_table(
                {
                    k: base[k]["loglik"]["tabpfn"][q] - source[k]["loglik"][model][q]
                    for k in keys
                }
            )
            for q in QUERIES
        }
        out[name] = {q: round(st.median(v.values()), 4) for q, v in found.items()}
        out[name]["tables"] = len(found["joint"])
    return out


def synthetic() -> dict:
    """Excess over the true density by kind, and the consistency check."""
    found = read(HERE / "tuned" / "synthetic.json")
    kinds = defaultdict(list)
    for key, cell in found["cells"].items():
        kinds[key.split("/")[0]].append(cell["tabjoint_tuned_single"]["joint_excess"])
    out = {k: round(float(np.mean(v)), 4) for k, v in kinds.items()}
    out["grid mean"] = round(float(np.mean([x for v in kinds.values() for x in v])), 4)
    out["consistency gap"] = found["consistency_gap"]["tabjoint_tuned_single"]
    return out


def copying() -> dict:
    """The share of draws nearer the context than a holdout, and near-exact copies."""
    found = read(HERE / "tuned" / "privacy.json")
    out = {}
    for rows in ("64", "256"):
        cells = {k: v for k, v in found.items() if k.endswith("/" + rows)}
        names = next(iter(cells.values()))
        out[rows] = {
            n: {
                "closer": round(st.mean(c[n]["closer"] for c in cells.values()), 3),
                "copies": round(max(c[n]["copies"] for c in cells.values()), 3),
            }
            for n in names
        }
    return out


def training() -> dict:
    """Both arms' validation curves: minutes and excess nats per cell."""
    out = {}
    for arm in ("tuned", "frozen"):
        log = [x for x in read(HERE / arm / "train_log.json") if "validation" in x]
        out[arm] = {
            "step": [x["step"] for x in log],
            "minutes": [round(x["minutes"], 1) for x in log],
            "excess": [x["validation"]["excess"]["joint"]["all"] for x in log],
        }
    return out


def plot_headline(result: dict) -> None:
    """Per-table lead before and after, and the two arms' training curves."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    now = result["real"]["tables"]["TabJoint, 4-member ensemble"]
    before = result["real"]["tables"]["causal-prior head, 20 h CPU"]
    order = sorted(now, key=now.get)
    for i, table in enumerate(order):
        left.plot([before[table], now[table]], [i, i], color=GRID, lw=3, zorder=1)
        left.scatter(before[table], i, s=40, color=GREY, zorder=2, lw=0)
        left.scatter(now[table], i, s=64, color=BLUE, edgecolor="white", lw=2, zorder=3)
    left.set_yticks(
        range(len(order)), [t.replace("_", " ") for t in order], fontsize=8.5
    )
    left.axvline(0, color=INK, lw=1)
    median = result["real"]["median"]["TabJoint, 4-member ensemble"]["joint"]
    old = result["real"]["median"]["causal-prior head, 20 h CPU"]["joint"]
    left.axvline(median, color=BLUE, lw=1.2, ls="--")
    left.axvline(old, color=GREY, lw=1.2, ls="--")
    top = len(order) - 0.5
    note = {"xytext": (4, 0), "textcoords": "offset points", "fontsize": 9, "va": "top"}
    left.annotate(f"median {median:.3f}", (median, top), color=BLUE, **note)
    left.annotate(f"was {old:.3f}", (old, top - 1.5), color=MUTED, **note)
    left.scatter(
        [], [], s=40, color=GREY, label="causal-prior head (own body, 20 h CPU)"
    )
    left.scatter([], [], s=64, color=BLUE, label="TabJoint (TabPFN body, 7 h T4)")
    left.legend(frameon=False, loc="lower right", fontsize=9.5)
    left.set_xlabel("chained TabPFN's lead on whole rows, nats per cell", color=INK)
    left.set_title("Per table: the gap to chained TabPFN roughly halves", loc="left",
                   color=INK, fontsize=12)  # fmt: skip

    curves = result["training"]
    for arm, colour in (("tuned", BLUE), ("frozen", ORANGE)):
        c = curves[arm]
        right.plot(c["minutes"], c["excess"], color=colour, lw=2, marker="o", ms=4)
    tuned = curves["tuned"]
    right.annotate("fine-tuned cards", (tuned["minutes"][-1], tuned["excess"][-1]),
                   xytext=(0, 10), textcoords="offset points", color=INK, fontsize=10,
                   ha="right")  # fmt: skip
    stop = (146.1, curves["frozen"]["excess"][-1])
    right.plot([curves["frozen"]["minutes"][-1], stop[0]], [stop[1], stop[1]],
               color=ORANGE, lw=1, ls=":")  # fmt: skip
    right.scatter(*stop, marker="x", s=60, color=ORANGE, zorder=4)
    right.annotate("frozen cards: crashed at 146 min", stop, xytext=(8, 0),
                   textcoords="offset points", color=INK, fontsize=10,
                   va="center")  # fmt: skip
    right.set_xlim(0, 480)
    right.set_xlabel("training minutes on one T4", color=INK)
    right.set_ylabel("validation excess over the truth, nats per cell", color=INK)
    right.set_title("Synthetic validation: fine-tuning wins, then plateaus", loc="left",
                    color=INK, fontsize=12)  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "headline.png", dpi=200)


def plot_missing(result: dict) -> None:
    """Each scorer's lead over TabJoint per missing cell, at 64 and 256 context rows."""
    fig, ax = plt.subplots(figsize=(13.33, 5.6))
    names = list(result["missing"][64])[::-1]
    for rows, colour, shift in ((64, GREY, -0.12), (256, BLUE, 0.12)):
        for i, name in enumerate(names):
            entry = result["missing"][rows][name]
            ax.scatter(entry["median lead"], i + shift, s=64, color=colour,
                       edgecolor="white", lw=2, zorder=3,
                       label=f"{rows} context rows" if i == 0 else None)  # fmt: skip
    for i, name in enumerate(names):
        entry = result["missing"][256][name]
        note = (
            f"TabJoint wins {entry['tables TabJoint wins']} of {entry['tables']} tables"
        )
        ax.annotate(note, (0.21, i), color=MUTED, fontsize=9, va="center")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-0.33, 0.36)
    ax.set_yticks(range(len(names)), names, fontsize=10)
    ax.set_xlabel("lead over TabJoint, nats per missing cell (median over 23 tables; "
                  "negative: TabJoint better)", color=INK)  # fmt: skip
    ax.set_title("Rows with different cells missing: TabJoint beats every scorer "
                 "except refitting TabPFN per cell", loc="left", color=INK,
                 fontsize=12)  # fmt: skip
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "missing.png", dpi=200)


def main() -> None:
    """Every endpoint, then the two figures."""
    result = {
        "real": real(),
        "missing": missing(),
        "discrete": discrete(),
        "synthetic": synthetic(),
        "copying": copying(),
        "training": training(),
    }
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    print(
        json.dumps({k: v for k, v in result.items() if k != "training"}, indent=1)[
            :6000
        ]
    )
    plot_headline(result)
    plot_missing(result)


if __name__ == "__main__":
    main()
