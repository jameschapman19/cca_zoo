"""The simplified head's run against the endpoints fixed in DESIGN.md.

Pairs both seeds' evaluations here with the control in
results/tabjoint_realistic and the baselines in real_baselines and discrete,
task by task. dof.json holds seed 0's learned degrees of freedom per table, read
from one 256-row, 16-column fit of each. Writes summary.json and change.png.

Run from research/ccapfn: python results/tabjoint_simple/summarise.py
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
            entry[bench] = {
                "median": round(st.median(found.values()), 4),
                "mean": round(st.mean(found.values()), 4),
                "median change": round(
                    st.median(ref[bench].values()) - st.median(found.values()), 4),
                "tables improved": sum(v > 0 for v in change.values()),
                "tables": len(change),
                "change": change,
            }  # fmt: skip
        snaps = read(HERE / s / "snapshots.json")
        entry["snapshots"] = {
            m: round(st.median(
                leads(snaps, f"tabjoint_{s}_{m}", base["real"]).values()), 4)
            for m in ("60min", "180min")
        }  # fmt: skip
        hard = entry["discrete"]["change"]
        entry["hard tables mean change"] = round(st.mean(hard[t] for t in HARD), 4)
        entry["synthetic"] = synthetic(HERE / s / "joint.json", f"tabjoint_{s}_single")
        out[s] = entry
    s0 = out["seed0"]
    worse = max(-s0["real"]["median change"], -s0["discrete"]["median change"])
    better = max(s0["real"]["median change"], s0["discrete"]["median change"])
    grid = s0["synthetic"]["grid"] - out["control synthetic"]["grid"]
    out["verdict"] = {
        "median falls by 0.02 on one benchmark": better >= 0.02,
        "median rises by no more than 0.01 on the other": worse <= 0.01,
        "hard tables improve on average": s0["hard tables mean change"] > 0,
        "synthetic grid worse by no more than 0.02": grid <= 0.02,
    }
    out["verdict"]["pass"] = all(out["verdict"].values())
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in SEEDS}, indent=1))
    plot(out)


def plot(out: dict) -> None:
    """Change against the control per table, and that change against learned tails."""
    dof = read(HERE / "dof.json")
    change = {t: st.mean(out[s]["real"]["change"][t] for s in SEEDS) for t in dof}
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    order = sorted(change, key=change.get)
    for i, t in enumerate(order):
        a, b = (out[s]["real"]["change"][t] for s in SEEDS)
        colour = BLUE if change[t] > 0 else ORANGE
        left.plot([0, change[t]], [i, i], color=colour, lw=3, alpha=0.35)
        left.scatter(
            [a, b], [i, i], s=34, color=colour, edgecolor="white", lw=1.2, zorder=3
        )
    left.set_yticks(
        range(len(order)), [t.replace("_", " ") for t in order], fontsize=8.5
    )
    left.axvline(0, color=INK, lw=1)
    left.set_xlabel("gain over the control head, nats per cell (both seeds)", color=INK)
    left.set_title("Simplified t head against the control, 23 continuous tables",
                   loc="left", color=INK, fontsize=12)  # fmt: skip
    for t in dof:
        colour = BLUE if change[t] > 0 else ORANGE
        right.scatter(dof[t], change[t], s=46, color=colour, edgecolor="white", lw=1.2)
        if abs(change[t]) > 0.035:
            right.annotate(t.replace("_", " "), (dof[t], change[t]), fontsize=8,
                           color=MUTED, xytext=(5, 3),
                           textcoords="offset points")  # fmt: skip
    right.set_xscale("log")
    right.axhline(0, color=INK, lw=1)
    right.set_xlabel(
        "learned degrees of freedom (log scale; small = heavy tails)", color=INK
    )
    right.set_ylabel("gain over the control, nats per cell", color=INK)
    right.set_title(
        "Gains where it chose heavy tails", loc="left", color=INK, fontsize=12
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "change.png", dpi=200)


if __name__ == "__main__":
    main()
