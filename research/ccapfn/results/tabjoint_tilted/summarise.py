"""Tilted clusters against the t-kernel head, by the criteria in DESIGN.md.

Pairs both arms' evaluations with the t-kernel head's seed 0 in
results/tabjoint_tails and the baselines in real_baselines and discrete, task
by task. Writes summary.json and change.png.

Run from research/ccapfn: python results/tabjoint_tilted/summarise.py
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

ARMS = ("tilted", "tilted_t")
BENCHES = ("real", "discrete")
SNAPSHOTS = (60, 180)
MINUTES = 420
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, ORANGE = "#2F6DB5", "#C4661F"


def summary() -> dict:
    """Every endpoint for both arms and the t-kernel reference."""
    base = {"real": read(RESULTS / "real_baselines" / "evaluation.json"),
            "discrete": read(RESULTS / "discrete")}  # fmt: skip
    tails = RESULTS / "tabjoint_tails" / "seed0"
    ref = {b: leads(read(tails / f"{b}.json"), "tabjoint_seed0", base[b])
           for b in BENCHES}  # fmt: skip
    ref_snaps = read(tails / "snapshots.json")
    out: dict = {
        "t-kernel": {
            **{b: {"median": round(st.median(ref[b].values()), 4),
                   "mean": round(st.mean(ref[b].values()), 4),
                   "leads": {t: round(v, 4) for t, v in ref[b].items()}}
               for b in BENCHES},
            "synthetic": synthetic(tails / "joint.json", "tabjoint_seed0_single"),
            "snapshots": {
                m: round(st.median(leads(
                    ref_snaps, f"tabjoint_seed0_{m}min", base["real"]).values()), 4)
                for m in SNAPSHOTS
            },
        },
    }  # fmt: skip
    for arm in ARMS:
        entry: dict = {}
        for b in BENCHES:
            found = leads(read(HERE / arm / f"{b}.json"), f"tabjoint_{arm}", base[b])
            change = {t: round(ref[b][t] - found[t], 4) for t in found}
            entry[b] = {
                "median": round(st.median(found.values()), 4),
                "mean": round(st.mean(found.values()), 4),
                "tables improved": sum(v > 0 for v in change.values()),
                "tables ahead of the chain": sum(v < 0 for v in found.values()),
                "tables": len(found),
                "leads": {t: round(v, 4) for t, v in found.items()},
                "change": change,
            }
        single = leads(read(HERE / arm / "real.json"), f"tabjoint_{arm}_single",
                       base["real"])  # fmt: skip
        entry["real"]["single-model median"] = round(st.median(single.values()), 4)
        snaps = read(HERE / arm / "snapshots.json")
        entry["snapshots"] = {
            m: round(st.median(
                leads(snaps, f"tabjoint_{arm}_{m}min", base["real"]).values()), 4)
            for m in SNAPSHOTS
        }  # fmt: skip
        entry["synthetic"] = synthetic(
            HERE / arm / "joint.json", f"tabjoint_{arm}_single"
        )
        out[arm] = entry
    best = min(ARMS, key=lambda a: out[a]["real"]["median"])
    t, b = out["t-kernel"], out[best]
    out["verdict"] = {
        "better arm": best,
        "1 continuous median falls by at least 0.01": (
            t["real"]["median"] - b["real"]["median"] >= 0.01
        ),
        "2 discrete median rises by no more than 0.01": (
            b["discrete"]["median"] - t["discrete"]["median"] <= 0.01
        ),
        "3 tilted_t's continuous mean at least 0.005 below tilted's": (
            out["tilted"]["real"]["mean"] - out["tilted_t"]["real"]["mean"] >= 0.005
        ),
        "4 synthetic grid rises by no more than 0.01": (
            b["synthetic"]["grid"] - t["synthetic"]["grid"] <= 0.01
        ),
    }
    return out


def plot(out: dict) -> None:
    """Per-table change on continuous tables, and the median over training."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    change = out["tilted_t"]["real"]["change"]
    order = sorted(change, key=change.get)
    for i, table in enumerate(order):
        colour = BLUE if change[table] > 0 else ORANGE
        left.barh(i, change[table], color=colour, height=0.7)
    left.set_yticks(range(len(order)), [t.replace("_", " ") for t in order],
                    fontsize=8)  # fmt: skip
    left.axvline(0, color=INK, lw=1)
    left.set_xlabel("gain over the t-kernel head, nats per cell", color=INK)
    improved = out["tilted_t"]["real"]["tables improved"]
    left.set_title(
        f"Heavy-tailed clusters beat the t-kernel head on {improved} of 23 "
        "continuous tables,\nbut lose on the near-deterministic ones",
        loc="left", color=INK, fontsize=11,
    )  # fmt: skip

    x = [*SNAPSHOTS, MINUTES]
    for name, label, colour, style in (
        ("t-kernel", "t-kernel head (one bump per row)", MUTED, "--"),
        ("tilted_t", "heavy-tailed clusters", BLUE, "-"),
    ):
        y = [out[name]["snapshots"][m] for m in SNAPSHOTS] + [
            out[name]["real"]["median"]
        ]
        right.plot(x, y, style, color=colour, lw=2, marker="o", ms=8)
        right.annotate(label, (x[-1], y[-1]), xytext=(8, 0),
                       textcoords="offset points", color=INK, fontsize=9,
                       va="center")  # fmt: skip
    right.set_xlim(0, MINUTES + 190)
    right.set_ylim(0, None)
    right.set_xticks(x, [f"{m} min" for m in x])
    right.set_ylabel("chained TabPFN's median lead, nats per cell", color=INK)
    right.set_title(
        "The median gap to the chain falls from 0.065 to 0.037,\n"
        "and was still falling when training stopped",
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
            "snapshots": out[name]["snapshots"],
        }
        for name in ("t-kernel", *ARMS)
    }  # fmt: skip
    print(json.dumps({**brief, "verdict": out["verdict"]}, indent=1))
    plot(out)


if __name__ == "__main__":
    main()
