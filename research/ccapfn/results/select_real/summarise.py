"""Summarise the bandwidth selector built into the head against its control.

Pairs both models task by task with chained TabPFN (the first eight tasks of
results/real_baselines and results/discrete, which use the same task seeds) and
writes summary.json and select_real.png. Inputs are the four Kaggle shards'
shard*/eval_real/evaluation.json and shard*/eval_discrete/evaluation.json.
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
HARD = (
    "video_transcoding", "fps_benchmark", "airfoil_self_noise",
    "naval_propulsion_plant", "energy_efficiency",
)  # fmt: skip
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"
BLUE, GREY = "#2F6DB5", "#8C959F"


def read(path: Path) -> dict:
    """One JSON file."""
    return json.loads(path.read_text())


def merged(stage: str) -> dict:
    """Every shard's cells for one stage."""
    out: dict = {}
    for path in sorted(HERE.glob(f"shard*/{stage}/evaluation.json")):
        out.update(read(path))
    return out


def leads(ours: dict, base: dict, model: str, query: str) -> dict[str, float]:
    """Chained TabPFN's lead over ``model`` per table, paired task by task."""
    groups = defaultdict(list)
    for key, cell in ours.items():
        mine = np.array(cell["tasks"][model][query])
        theirs = np.array(base[key]["tasks"]["tabpfn"][query][: len(mine)])
        if "copula" in cell["tasks"]:
            assert np.allclose(
                cell["tasks"]["copula"][query],
                base[key]["tasks"]["copula"][query][: len(mine)],
                atol=1e-4,
            ), key
        groups[key.split("/")[0]].append(float((theirs - mine).mean()))
    return {t: st.mean(v) for t, v in sorted(groups.items())}


def benchmark(ours: dict, base: dict) -> dict:
    """Medians for both models and each table's change in the whole-row lead."""
    found = {
        m: {q: leads(ours, base, m, q) for q in QUERIES} for m in ("control", "select")
    }
    median = {
        m: {q: round(st.median(v.values()), 4) for q, v in f.items()}
        for m, f in found.items()
    }
    gain = {
        t: round(found["control"]["joint"][t] - found["select"]["joint"][t], 4)
        for t in found["control"]["joint"]
    }
    return {
        "median lead": median,
        "control lead": {t: round(v, 4) for t, v in found["control"]["joint"].items()},
        "gain": gain,
        "median gain": round(st.median(gain.values()), 4),
        "tables improved": sum(v > 0 for v in gain.values()),
        "tables": len(gain),
    }


def plot(result: dict) -> None:
    """Each table's whole-row lead, control against learned bandwidths."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    for ax, (name, title) in zip(
        axes,
        (("real", "Continuous columns"), ("discrete", "Discrete columns kept")),
        strict=True,
    ):
        found = result[name]
        tables = sorted(found["control lead"], key=found["control lead"].get)
        for i, t in enumerate(tables):
            before = found["control lead"][t]
            after = before - found["gain"][t]
            ax.plot([before, after], [i, i], color=GRID, lw=3, zorder=1)
            ax.scatter(before, i, s=36, color=GREY, zorder=2, ec="white", lw=0.8)
            ax.scatter(after, i, s=36, color=BLUE, zorder=3, ec="white", lw=0.8)
        ax.set_yticks(
            range(len(tables)),
            [t.replace("_", " ") for t in tables],
            fontsize=8,
            color=MUTED,
        )
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("chained TabPFN's lead on whole rows, nats per cell", color=INK)
        ax.grid(axis="x", color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[1].scatter([], [], color=GREY, label="control head")
    axes[1].scatter(
        [], [], color=BLUE, label="+ bandwidth per column chosen from the context"
    )
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "select_real.png", dpi=200)


def main() -> None:
    """Pair, summarise, plot."""
    discrete: dict = {}
    for path in sorted((RESULTS / "discrete").glob("shard*.json")):
        discrete.update(read(path))
    result = {
        "real": benchmark(
            merged("eval_real"), read(RESULTS / "real_baselines" / "evaluation.json")
        ),
        "discrete": benchmark(merged("eval_discrete"), discrete),
    }
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    plot(result)
    for name, found in result.items():
        print(
            name,
            found["median lead"],
            "median gain",
            found["median gain"],
            f"{found['tables improved']}/{found['tables']} improved",
        )
        print(
            "  hard:",
            {
                t: (found["control lead"][t], found["gain"][t])
                for t in HARD
                if t in found["gain"]
            },
        )
        print("  biggest:", sorted(found["gain"].items(), key=lambda x: -abs(x[1]))[:6])


if __name__ == "__main__":
    main()
