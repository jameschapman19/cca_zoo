"""Mutual information against its exact value, and the chain's asymmetry.

Reads results/frontier/mi/*.json (evaluate_mi outputs: the first pass and any
later pass with more models, paired task by task through the copula's
estimates) and writes summary.json and mi.png there.

Run from research/ccapfn: python results/frontier/summarise_mi.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent / "mi"
KINDS = {"linear": "#2F6DB5", "monotone": "#2E8B57", "flow": "#B4541A"}
LABELS = {  # estimator: label, in plot order
    "clusters_x4": "cluster head, 4 passes",
    "clusters": "cluster head",
    "tabjoint_x4": "first TabJoint, 4 passes",
    "kernel": "our kernel head (own body)",
    "causal": "our anchored head (own body)",
    "tabpfn_kernel": "TabPFN marginals + kernel",
    "tabpfn_copula": "TabPFN marginals + copula",
    "chain": "chained TabPFN (mean of directions)",
    "copula": "Gaussian copula",
    "nonparanormal": "nonparanormal CCA",
    "linear_cca": "linear CCA",
    "ksg": "KSG (k = 3)",
}
INK, MUTED, GRID = "#1F2328", "#6E7781", "#EAEEF2"


def merged() -> dict:
    """Every cell's per-task truth and estimates, all passes paired."""
    cells: dict = {}
    for path in sorted(HERE.glob("*.json")):
        if path.name == "summary.json":
            continue
        for key, cell in json.loads(path.read_text()).items():
            tasks = cell["tasks"]
            if key in cells:
                mine, theirs = cells[key]["copula"], tasks["copula"]
                assert np.allclose(mine, theirs, atol=1e-4), (path, key)
                tasks = {k: v for k, v in tasks.items() if k not in cells[key]}
            cells.setdefault(key, {}).update(tasks)
    for tasks in cells.values():
        if "tabpfn_chain_12" in tasks:
            pair = np.array([tasks["tabpfn_chain_12"], tasks["tabpfn_chain_21"]])
            tasks["chain"] = list(pair.mean(0))
    return cells


def summary(cells: dict) -> dict:
    """Mean absolute error and bias per estimator, by kind and pooled."""
    out: dict = {"by_cell": {}, "pooled": {}, "asymmetry": {}}
    errors: dict = {}
    for key, tasks in cells.items():
        truth = np.array(tasks["truth"])
        entry = {}
        for name in LABELS:
            if name in tasks:
                diff = np.array(tasks[name]) - truth
                entry[name] = {
                    "error": float(np.abs(diff).mean()),
                    "bias": float(diff.mean()),
                }
                errors.setdefault(name, []).append(np.abs(diff))
        out["by_cell"][key] = {"truth": float(truth.mean()), **entry}
        if "tabpfn_chain_12" in tasks:
            gap = np.abs(
                np.subtract(tasks["tabpfn_chain_12"], tasks["tabpfn_chain_21"])
            )
            out["asymmetry"][key] = {
                "mean": float(gap.mean()),
                "relative": float(gap.sum() / max(truth.sum(), 1e-9)),
            }
    out["pooled"] = {k: float(np.concatenate(v).mean()) for k, v in errors.items()}
    return out


def plot(cells: dict, result: dict) -> None:
    """Error against the truth per estimator and kind; the chain's two directions."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    names = [n for n in LABELS if n in result["pooled"]][::-1]
    for i, name in enumerate(names):
        for k, (kind, colour) in enumerate(KINDS.items()):
            found = [
                v[name]["error"]
                for key, v in result["by_cell"].items()
                if key.startswith(kind + "/") and name in v
            ]
            if found:
                left.scatter(np.mean(found), i + (k - 1) * 0.22, s=64, color=colour,
                             edgecolor="white", lw=2, zorder=3,
                             label=kind if i == 0 else None)  # fmt: skip
    left.set_yticks(range(len(names)), [LABELS[n] for n in names], fontsize=10)
    left.set_xlabel("mean absolute error against the exact MI, nats", color=INK)
    left.set_xlim(0, None)
    left.set_title("Error against the truth, all context sizes", loc="left",
                   color=INK, fontsize=12)  # fmt: skip

    top = 0.0
    for kind, colour in KINDS.items():
        for key, tasks in cells.items():
            if key.startswith(kind + "/") and "tabpfn_chain_12" in tasks:
                a, b = tasks["tabpfn_chain_12"], tasks["tabpfn_chain_21"]
                right.scatter(
                    a,
                    b,
                    s=24,
                    color=colour,
                    alpha=0.7,
                    lw=0,
                    label=kind if key.endswith("/32") else None,
                )
                top = max(top, *a, *b)
    right.plot([0, top], [0, top], color=INK, lw=1.5)
    right.legend(frameon=False, loc="upper left", fontsize=10)
    right.annotate("every joint lies on this line", (top * 0.55, top * 0.55),
                   xytext=(-6, 10), textcoords="offset points", rotation=38,
                   fontsize=10, color=INK, ha="center")  # fmt: skip
    right.set_xlabel("chained TabPFN, view 2 given view 1: I(X1; X2)", color=INK)
    right.set_ylabel("view 1 given view 2: I(X2; X1)", color=INK)
    right.set_title("The chain's two directions differ by 0.02 to 0.08", loc="left",
                    color=INK, fontsize=12)  # fmt: skip
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "mi.png", dpi=200)


def main() -> None:
    """Merge the passes, summarise and plot."""
    cells = merged()
    result = summary(cells)
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"pooled": result["pooled"]}, indent=1))
    plot(cells, result)


if __name__ == "__main__":
    main()
