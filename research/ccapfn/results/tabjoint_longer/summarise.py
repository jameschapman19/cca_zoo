"""Longer training and a lower variance floor, by the criteria in DESIGN.md.

Pairs both arms' evaluations with the heavy-tailed cluster head they were
continued from (results/tabjoint_tilted/tilted_t, 420 minutes) and the
baselines in real_baselines and discrete, task by task. Writes summary.json
and change.png.

Run from research/ccapfn: python results/tabjoint_longer/summarise.py
"""

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "tabjoint_tails"))
from summarise import leads, read, synthetic  # noqa: E402

ARMS = ("long64", "low64")
BENCHES = ("real", "discrete")
NEAR_EXACT = ("video_transcoding", "naval_propulsion_plant", "miami_housing")
START = 420  # minutes the reference had trained
SNAPSHOTS = (60, 240)  # minutes into the continuation
FINAL = 510
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, GREY = "#2F6DB5", "#8C959F"


def endpoints(folder: Path, model: str, base: dict) -> dict:
    """Leads on both benchmarks, the single-pass median and the synthetic grid."""
    entry: dict = {}
    for b in BENCHES:
        found = leads(read(folder / f"{b}.json"), model, base[b])
        entry[b] = {
            "median": round(st.median(found.values()), 4),
            "mean": round(st.mean(found.values()), 4),
            "tables ahead of the chain": sum(v < 0 for v in found.values()),
            "tables": len(found),
            "leads": {t: round(v, 4) for t, v in found.items()},
        }
    real = entry["real"]["leads"]
    entry["real"]["near-exact mean"] = round(st.mean(real[t] for t in NEAR_EXACT), 4)
    single = leads(read(folder / "real.json"), f"{model}_single", base["real"])
    entry["real"]["single-pass median"] = round(st.median(single.values()), 4)
    entry["synthetic"] = synthetic(folder / "joint.json", f"{model}_single")
    return entry


def summary() -> dict:
    """Every endpoint for both arms and the reference, and the verdict."""
    base = {"real": read(RESULTS / "real_baselines" / "evaluation.json"),
            "discrete": read(RESULTS / "discrete")}  # fmt: skip
    tilted = RESULTS / "tabjoint_tilted"
    out: dict = {"reference": endpoints(tilted / "tilted_t", "tabjoint_tilted_t", base)}
    earlier = json.loads((tilted / "summary.json").read_text())["tilted_t"]
    out["reference"]["single-pass curve"] = {
        **{int(m): v for m, v in earlier["snapshots"].items()},
        START: out["reference"]["real"]["single-pass median"],
    }
    for arm in ARMS:
        entry = endpoints(HERE / arm, f"tabjoint_{arm}", base)
        snaps = read(HERE / arm / "snapshots.json")
        entry["single-pass curve"] = {
            **{START + m: round(st.median(leads(
                snaps, f"tabjoint_{arm}_{m}min", base["real"]).values()), 4)
               for m in SNAPSHOTS},
            START + FINAL: entry["real"]["single-pass median"],
        }  # fmt: skip
        ref = out["reference"]["real"]["leads"]
        entry["real"]["change"] = {
            t: round(ref[t] - v, 4) for t, v in entry["real"]["leads"].items()
        }
        out[arm] = entry
    ref, long, low = out["reference"], out["long64"], out["low64"]
    one = ref["real"]["median"] - long["real"]["median"] >= 0.005
    two = (
        long["real"]["near-exact mean"] - low["real"]["near-exact mean"] >= 0.02
        and low["real"]["median"] - long["real"]["median"] <= 0.005
    )
    adopted = out["low64" if two else "long64"]
    three = (
        adopted["discrete"]["median"] - ref["discrete"]["median"] <= 0.01
        and adopted["synthetic"]["grid"] - ref["synthetic"]["grid"] <= 0.01
    )
    out["verdict"] = {
        "1 long64's continuous median falls at least 0.005": one,
        "2 low64 gains at least 0.02 on the near-exact tables at no median cost": two,
        "3 adopted arm loses no more than 0.01 on discrete and synthetic": three,
        "adopted": ("low64" if two else "long64") if one and three else "none",
    }
    return out


def plot(out: dict) -> None:
    """Per-table change against the reference, and the single-pass median."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    low = out["low64"]["real"]["change"]
    long = out["long64"]["real"]["change"]
    order = sorted(low, key=low.get)
    for i, table in enumerate(order):
        left.plot([long[table], low[table]], [i, i], color=GRID, lw=2, zorder=1)
    left.scatter([long[t] for t in order], range(len(order)), s=40, color=GREY,
                 label="longer training", zorder=2)  # fmt: skip
    left.scatter([low[t] for t in order], range(len(order)), s=40, color=BLUE,
                 label="longer training and low floor", zorder=3)  # fmt: skip
    left.set_yticks(range(len(order)), [t.replace("_", " ") for t in order],
                    fontsize=8)  # fmt: skip
    left.axvline(0, color=INK, lw=1)
    left.set_xlabel("gain over the 420-minute clusters, nats per cell", color=INK)
    left.legend(loc="lower right", frameon=False, fontsize=9)
    left.set_title(
        "Longer training helps almost every table; the low floor adds\n"
        "most on naval propulsion, where longer training alone hurts",
        loc="left", color=INK, fontsize=11,
    )  # fmt: skip

    ref = out["reference"]["single-pass curve"]
    x = sorted(ref)
    right.plot(x, [ref[m] for m in x], color=INK, lw=2, marker="o", ms=7,
               label="first 420 minutes (shared)")  # fmt: skip
    for name, label, colour in (
        ("long64", "longer training", GREY),
        ("low64", "longer training and low floor", BLUE),
    ):
        curve = {START: ref[START], **out[name]["single-pass curve"]}
        x = sorted(curve)
        right.plot(x, [curve[m] for m in x], color=colour, lw=2, marker="o", ms=7,
                   label=label)  # fmt: skip
    right.legend(loc="lower left", frameon=False, fontsize=9)
    right.axvline(START, color=MUTED, lw=1, ls=":")
    right.text(START + 8, 0.054, "continued here;\nlearning rate restarts",
               color=MUTED, fontsize=8.5)  # fmt: skip
    right.set_ylim(0, 0.062)
    right.set_xlim(0, START + FINAL + 40)
    right.set_xlabel("minutes of training on two T4s", color=INK)
    right.set_ylabel("chained TabPFN's median lead (single pass), nats per cell",
                     color=INK)  # fmt: skip
    first = out["reference"]["real"]["single-pass median"]
    last = out["low64"]["real"]["single-pass median"]
    right.set_title(
        f"Single-pass median gap falls from {first:.3f} to {last:.3f}\n"
        "after a bump when the learning rate restarts",
        loc="left", color=INK, fontsize=11,
    )  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x" if ax is left else "y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "change.png", dpi=200)


def main() -> None:
    """Write summary.json and change.png, and print the headline numbers."""
    out = summary()
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    brief = {
        name: {
            **{b: {k: v for k, v in out[name][b].items()
                   if k not in ("leads", "change")} for b in BENCHES},
            "grid": out[name]["synthetic"]["grid"],
            "single-pass curve": out[name]["single-pass curve"],
        }
        for name in ("reference", *ARMS)
    }  # fmt: skip
    print(json.dumps({**brief, "verdict": out["verdict"]}, indent=1))
    plot(out)


if __name__ == "__main__":
    main()
