"""The realistic-tables run against the endpoints fixed in DESIGN.md.

Reads both arms' evaluations in control/ and realistic/, and the baselines they
pair with task by task (real_baselines, discrete, tabjoint_gpu). Writes
summary.json and headline.png here.

Run from research/ccapfn: python results/tabjoint_realistic/summarise.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent
ARMS = ("control", "realistic")
QUERIES = ("joint", "given", "single")
HARD = (
    "video_transcoding",
    "miami_housing",
    "naval_propulsion_plant",
    "forest_fires",
    "diamonds",
    "superconductivity",
)
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE, GREY = "#2F6DB5", "#C4661F", "#8C959F"


def read(path: Path) -> dict:
    """One JSON file."""
    return json.loads(path.read_text())


def per_table(values: dict[str, float]) -> dict[str, float]:
    """Each table's mean over its settings, from values keyed table/width/rows."""
    groups = defaultdict(list)
    for key, value in values.items():
        groups[key.split("/")[0]].append(value)
    return {t: st.mean(v) for t, v in sorted(groups.items())}


def leads(ours: dict, model: str, base: dict, query: str, check: bool = True) -> dict:
    """Chained TabPFN's lead over a model, nats per cell, per table."""
    paired = [k for k in ours if k in base and model in ours[k]["loglik"]]
    if check:
        for k in paired:
            mine, theirs = ours[k]["tasks"]["copula"], base[k]["tasks"]["copula"]
            assert np.allclose(mine[query], theirs[query], atol=1e-4), k
    return per_table(
        {
            k: base[k]["loglik"]["tabpfn"][query] - ours[k]["loglik"][model][query]
            for k in paired
        }
    )


def summary(tables: dict[str, float]) -> dict:
    """Median and quartiles of per-table leads."""
    q1, q2, q3 = np.percentile(list(tables.values()), [25, 50, 75])
    return {"median": round(q2, 4), "iqr": [round(q1, 4), round(q3, 4)]}


def real() -> dict:
    """Primary endpoint, the hard tables and the snapshots."""
    base = read(RESULTS / "real_baselines" / "evaluation.json")
    before = read(RESULTS / "tabjoint_gpu" / "tuned" / "real.json")
    models = {
        "before (first GPU run)": (before, "tabjoint_tuned"),
        "before, one pass": (before, "tabjoint_tuned_single"),
    }
    for arm in ARMS:
        found = read(HERE / arm / "real.json")
        snaps = read(HERE / arm / "snapshots.json")
        models[f"{arm}, 4-member ensemble"] = (found, f"tabjoint_{arm}")
        models[f"{arm}, one pass"] = (found, f"tabjoint_{arm}_single")
        models[f"{arm} at 60 min"] = (snaps, f"tabjoint_{arm}_60min")
        models[f"{arm} at 180 min"] = (snaps, f"tabjoint_{arm}_180min")
    out: dict = {"median": {}, "tables": {}}
    for name, (source, model) in models.items():
        found = {q: leads(source, model, base, q) for q in QUERIES}
        out["median"][name] = {q: summary(v) for q, v in found.items()}
        out["tables"][name] = {t: round(v, 4) for t, v in found["joint"].items()}
    control = out["tables"]["control, 4-member ensemble"]
    realistic = out["tables"]["realistic, 4-member ensemble"]
    gain = {t: control[t] - realistic[t] for t in control}
    out["primary"] = {
        "control": out["median"]["control, 4-member ensemble"]["joint"]["median"],
        "realistic": out["median"]["realistic, 4-member ensemble"]["joint"]["median"],
        "realistic wins tables": sum(v > 0 for v in gain.values()),
        "tables": len(gain),
        "median per-table gain": round(st.median(gain.values()), 4),
    }
    p = out["primary"]
    p["verdict"] = (
        "realistic wins"
        if p["control"] - p["realistic"] >= 0.01 and p["realistic wins tables"] >= 14
        else "no win"
    )
    out["hard tables"] = {
        t: {name: out["tables"][name][t] for name in
            ("before (first GPU run)", "control, 4-member ensemble",
             "realistic, 4-member ensemble")}
        for t in HARD
    }  # fmt: skip
    out["within 0.05"] = {
        arm: sum(v <= 0.05 for v in out["tables"][f"{arm}, 4-member ensemble"].values())
        for arm in ARMS
    }
    return out


def discrete() -> dict:
    """The benchmark with discrete columns kept: 30 tables."""
    base: dict = {}
    for path in sorted((RESULTS / "discrete").glob("shard*.json")):
        base.update(read(path))
    before = read(RESULTS / "tabjoint_gpu" / "tuned" / "discrete.json")
    models = {"before (first GPU run)": (before, "tabjoint_tuned")}
    for arm in ARMS:
        models[arm] = (read(HERE / arm / "discrete.json"), f"tabjoint_{arm}")
    out: dict = {"median": {}, "tables": {}}
    for name, (source, model) in models.items():
        found = {q: leads(source, model, base, q, check=False) for q in QUERIES}
        out["median"][name] = {q: summary(v) for q, v in found.items()}
        out["tables"][name] = {t: round(v, 4) for t, v in found["joint"].items()}
    gain = {
        t: out["tables"]["control"][t] - out["tables"]["realistic"][t]
        for t in out["tables"]["control"]
    }
    out["realistic wins tables"] = sum(v > 0 for v in gain.values())
    out["tables count"] = len(gain)
    return out


def synthetic() -> dict:
    """Excess over the true density by kind for each arm, and consistency."""
    first = RESULTS / "tabjoint_gpu" / "tuned" / "synthetic.json"
    sources = {"before (first GPU run)": (first, "tabjoint_tuned_single")}
    for arm in ARMS:
        sources[arm] = (HERE / arm / "joint.json", f"tabjoint_{arm}_single")
    out = {}
    for name, (path, model) in sources.items():
        found = read(path)
        kinds = defaultdict(list)
        for key, cell in found["cells"].items():
            kinds[key.split("/")[0]].append(cell[model]["joint_excess"])
        entry = {k: round(float(np.mean(v)), 4) for k, v in kinds.items()}
        entry["grid mean"] = round(
            float(np.mean([x for v in kinds.values() for x in v])), 4
        )
        entry["consistency gap"] = found["consistency_gap"][model]
        out[name] = entry
    return out


def training() -> dict:
    """Both arms' validation curves: minutes and excess nats per cell."""
    out = {}
    for arm in ARMS:
        log = [x for x in read(HERE / arm / "train_log.json") if "validation" in x]
        out[arm] = {
            "minutes": [round(x["minutes"], 1) for x in log],
            "excess": [x["validation"]["excess"]["joint"]["all"] for x in log],
        }
    return out


def plot(result: dict) -> None:
    """Per-table lead for both arms, and the real-table median over training."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    tables = result["real"]["tables"]
    control = tables["control, 4-member ensemble"]
    realistic = tables["realistic, 4-member ensemble"]
    order = sorted(control, key=control.get)
    for i, t in enumerate(order):
        left.plot([control[t], realistic[t]], [i, i], color=GRID, lw=3, zorder=1)
        left.scatter(control[t], i, s=48, color=GREY, zorder=2, lw=0)
        left.scatter(realistic[t], i, s=64, color=BLUE, edgecolor="white", lw=2,
                     zorder=3)  # fmt: skip
    left.set_yticks(range(len(order)), [t.replace("_", " ") for t in order],
                    fontsize=8.5)  # fmt: skip
    left.axvline(0, color=INK, lw=1)
    left.scatter([], [], s=48, color=GREY, label="control: our synthetic tables")
    left.scatter([], [], s=64, color=BLUE, label="realistic: half TabICL tables")
    left.legend(frameon=False, loc="lower right", fontsize=9.5)
    left.set_xlabel("chained TabPFN's lead on whole rows, nats per cell", color=INK)
    p = result["real"]["primary"]
    left.set_title(f"Per table: realistic wins {p['realistic wins tables']} of "
                   f"{p['tables']}", loc="left", color=INK, fontsize=12)  # fmt: skip

    median = result["real"]["median"]
    start = median["before, one pass"]["joint"]["median"]
    for arm, colour in (("control", GREY), ("realistic", BLUE)):
        ys = [start] + [median[f"{arm} at {m} min"]["joint"]["median"]
                        for m in (60, 180)]  # fmt: skip
        ys.append(median[f"{arm}, one pass"]["joint"]["median"])
        right.plot([0, 60, 180, 420], ys, color=colour, lw=2, marker="o", ms=5)
        right.annotate(arm, (420, ys[-1]), xytext=(6, 0), textcoords="offset points",
                       color=INK, fontsize=10, va="center")  # fmt: skip
    right.set_xlim(-10, 480)
    right.set_xlabel("minutes of further training on one T4", color=INK)
    right.set_ylabel("median lead of chained TabPFN, one pass", color=INK)
    right.set_title("Real tables over training (0 = first run's end)", loc="left",
                    color=INK, fontsize=12)  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "headline.png", dpi=200)


def main() -> None:
    """Every endpoint, then the figure."""
    result = {
        "real": real(),
        "discrete": discrete(),
        "synthetic": synthetic(),
        "training": training(),
    }
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    plot(result)


if __name__ == "__main__":
    main()
