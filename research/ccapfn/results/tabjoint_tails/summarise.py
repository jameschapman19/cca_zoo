"""The t head with the centre pull restored, against the endpoints in DESIGN.md.

Pairs both seeds' evaluations here with the control in
results/tabjoint_realistic, the simplified run in results/tabjoint_simple and
the baselines in real_baselines and discrete, task by task. Writes
summary.json and change.png.

Run from research/ccapfn: python results/tabjoint_tails/summarise.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent
SEEDS = ("seed0", "seed1")
HARD = ("video_transcoding", "fps_benchmark", "airfoil_self_noise",
        "naval_propulsion_plant", "energy_efficiency")  # fmt: skip
GAUSSIAN = ("pumadyn32nh", "grid_stability", "kin8nm")
SIMPLE_HARD_GAIN = 0.117  # the simplified run's hard-table gain, discrete benchmark
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE = "#2F6DB5", "#C4661F"


def read(path: Path) -> dict:
    """One JSON file, or every shard*.json in a folder merged."""
    if path.is_file():
        return json.loads(path.read_text())
    out: dict = {}
    for part in sorted(path.glob("shard*.json")):
        out.update(json.loads(part.read_text()))
    return out


def leads(found: dict, model: str, base: dict) -> dict[str, float]:
    """Chained TabPFN's whole-row lead over a model per table, nats per cell."""
    groups = defaultdict(list)
    for key, cell in found.items():
        if key in base and model in cell["loglik"]:
            lead = (
                base[key]["loglik"]["tabpfn"]["joint"] - cell["loglik"][model]["joint"]
            )
            groups[key.split("/")[0]].append(lead)
    return {t: st.mean(v) for t, v in sorted(groups.items())}


def synthetic(path: Path, model: str) -> dict:
    """Excess over the exact density by task kind, and the consistency gap."""
    found = read(path)
    kinds = defaultdict(list)
    for key, cell in found["cells"].items():
        kinds[key.split("/")[0]].append(cell[model]["joint_excess"])
    out = {k: round(float(np.mean(v)), 4) for k, v in kinds.items()}
    out["grid"] = round(float(np.mean([x for v in kinds.values() for x in v])), 4)
    out["consistency gap"] = found["consistency_gap"][model]
    return out


def main() -> None:
    """Every endpoint for both seeds, then the figure."""
    base = {"real": read(RESULTS / "real_baselines" / "evaluation.json"),
            "discrete": read(RESULTS / "discrete")}  # fmt: skip
    control = RESULTS / "tabjoint_realistic" / "control"
    ref = {
        "real": leads(read(control / "real.json"), "tabjoint_control", base["real"]),
        "discrete": leads(
            read(control / "discrete.json"), "tabjoint_control", base["discrete"]
        ),
    }
    simple = json.loads((RESULTS / "tabjoint_simple" / "summary.json").read_text())
    out = {"control": {b: {"median": round(st.median(v.values()), 4),
                           "mean": round(st.mean(v.values()), 4)}
                       for b, v in ref.items()},
           "control synthetic": synthetic(
               control / "joint.json", "tabjoint_control_single")}  # fmt: skip
    for s in SEEDS:
        entry = {}
        for bench in ("real", "discrete"):
            found = leads(
                read(HERE / s / f"{bench}.json"), f"tabjoint_{s}", base[bench]
            )
            change = {t: round(ref[bench][t] - found[t], 4) for t in found}
            against = simple[s][bench]["change"]
            entry[bench] = {
                "median": round(st.median(found.values()), 4),
                "mean": round(st.mean(found.values()), 4),
                "median change": round(
                    st.median(ref[bench].values()) - st.median(found.values()), 4),
                "tables improved": sum(v > 0 for v in change.values()),
                "tables": len(change),
                "change": change,
                "change against simplified": {
                    t: round(change[t] - against[t], 4) for t in change if t in against
                },
            }  # fmt: skip
        snaps = read(HERE / s / "snapshots.json")
        entry["snapshots"] = {
            m: round(st.median(
                leads(snaps, f"tabjoint_{s}_{m}", base["real"]).values()), 4)
            for m in ("60min", "180min")
        }  # fmt: skip
        hard = entry["discrete"]["change"]
        entry["hard tables mean change"] = round(st.mean(hard[t] for t in HARD), 4)
        near = entry["real"]["change"]
        entry["near-Gaussian mean change"] = round(
            st.mean(near[t] for t in GAUSSIAN), 4
        )
        entry["synthetic"] = synthetic(HERE / s / "joint.json", f"tabjoint_{s}_single")
        out[s] = entry
    for s in SEEDS:
        e = out[s]
        changes = (e["real"]["median change"], e["discrete"]["median change"])
        grid = e["synthetic"]["grid"] - out["control synthetic"]["grid"]
        e["verdict"] = {
            "median falls on both benchmarks": min(changes) > 0,
            "by at least 0.01 on one": max(changes) >= 0.01,
            "hard tables keep half the simplified gain": (
                e["hard tables mean change"] >= SIMPLE_HARD_GAIN / 2
            ),
            "near-Gaussian tables within 0.01 of the control": (
                e["near-Gaussian mean change"] >= -0.01
            ),
            "synthetic grid no more than 0.01 worse": grid <= 0.01,
        }
        e["verdict"]["pass"] = all(e["verdict"].values())
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    brief = {k: v for k, v in out.items() if k not in SEEDS}
    for s in SEEDS:
        e = out[s]
        brief[s] = {
            "real": {k: e["real"][k] for k in ("median", "mean", "median change",
                                                "tables improved")},
            "discrete": {k: e["discrete"][k] for k in ("median", "mean",
                                                        "median change",
                                                        "tables improved")},
            "hard": e["hard tables mean change"],
            "near-Gaussian": e["near-Gaussian mean change"],
            "synthetic": e["synthetic"], "snapshots": e["snapshots"],
            "verdict": e["verdict"],
        }  # fmt: skip
    print(json.dumps(brief, indent=1))
    plot(out)


def plot(out: dict) -> None:
    """Change against the control per table, both seeds, on both benchmarks."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    for ax, bench, title in zip(
        axes,
        ("real", "discrete"),
        ("23 continuous tables", "30 tables, discrete kept"),
        strict=True,
    ):
        change = {t: st.mean(out[s][bench]["change"][t] for s in SEEDS)
                  for t in out["seed0"][bench]["change"]}  # fmt: skip
        order = sorted(change, key=change.get)
        for i, t in enumerate(order):
            a, b = (out[s][bench]["change"][t] for s in SEEDS)
            colour = BLUE if change[t] > 0 else ORANGE
            ax.plot([0, change[t]], [i, i], color=colour, lw=3, alpha=0.35)
            ax.scatter([a, b], [i, i], s=30, color=colour, edgecolor="white",
                       lw=1.2, zorder=3)  # fmt: skip
        ax.set_yticks(range(len(order)), [t.replace("_", " ") for t in order],
                      fontsize=7.5)  # fmt: skip
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("gain over the control head, nats per cell (both seeds)",
                      color=INK)  # fmt: skip
        m = [out[s][bench]["median change"] for s in SEEDS]
        ax.set_title(f"{title}: median change {m[0]:+.3f} / {m[1]:+.3f}",
                     loc="left", color=INK, fontsize=11)  # fmt: skip
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "change.png", dpi=200)


if __name__ == "__main__":
    main()
