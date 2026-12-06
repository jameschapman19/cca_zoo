"""Compare CCAPFN checkpoints with CCA by view width, and how linear the scores are.

For p = q in (2, 4, 8) and context sizes 32 to 256: the held-out correlation of
component 1 for each checkpoint, as a fraction of plain CCA's on the same rows,
and the R^2 of a least-squares fit of each score component on the query rows'
X. A linear head scores exactly 1 there; a free head below 1 is using
nonlinear features of the row.

Run: python dimension_check.py results/dimension_check run3=a/ccapfn.pt run4=b/ccapfn.pt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from ccapfn_toy import CCAPFN, K_MAX, column_correlations, linear_cca, sample_tasks
from fair_eval import pfn_outputs
from torch import Tensor

WIDTHS = (2, 4, 8)
SIZES = (32, 64, 128, 256)
TASKS, TEST = 128, 128


def load(path: str) -> CCAPFN:
    """A checkpoint in eval mode; runs before the head option had the free head."""
    state = torch.load(path, map_location="cpu")
    trained = state["args"]
    model = CCAPFN(
        trained["d"],
        trained["layers"],
        trained["heads"],
        head=trained.get("head", "free"),
    )
    model.load_state_dict(state["model"])
    return model.eval()


def linear_r2(x: Tensor, u: Tensor) -> Tensor:
    """R^2 of each score column regressed on X with an intercept, per task."""
    design = torch.cat([x, torch.ones_like(x[..., :1])], 2)
    fit = design @ torch.linalg.lstsq(design, u).solution
    resid = ((u - fit) ** 2).sum(1)
    total = ((u - u.mean(1, keepdim=True)) ** 2).sum(1)
    return 1 - resid / total


def evaluate(models: dict[str, CCAPFN]) -> dict:
    """Mean held-out component-1 correlation and linear R^2 per width and size."""
    g = torch.Generator().manual_seed(4321)
    results: dict = {}
    for p in WIDTHS:
        for n in SIZES:
            x, y, rho = sample_tasks(TASKS, n + TEST, p, p, g)
            cx, cy, tx, ty = x[:, :n], y[:, :n], x[:, n:], y[:, n:]
            wx, wy, _, mx, my = linear_cca(cx, cy, 0.0)
            cca = column_correlations((tx - mx) @ wx, (ty - my) @ wy)[:, 0]
            entry = {"rho1": rho[:, 0].mean().item(), "cca": cca.mean().item()}
            for name, model in models.items():
                torch.manual_seed(0)
                with torch.no_grad():
                    u, v, _, _ = pfn_outputs(model, cx, cy, tx, ty)
                entry[name] = column_correlations(u, v)[:, 0].mean().item()
                entry[f"{name}_r2"] = linear_r2(tx, u).nanmean(0).tolist()
            results[f"{p}x{n}"] = entry
            print(p, n, {k: v for k, v in entry.items() if not k.endswith("_r2")})
    return results


def plot(results: dict, names: list[str], out: Path) -> None:
    """Three width panels of the ratio to CCA, then linear R^2 at 8 + 8."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    fig, axes = plt.subplots(
        1, 4, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.4]}
    )
    for ax, p in zip(axes[:3], WIDTHS):
        ax.axhline(1, c=muted, lw=1, ls=":")
        for name, colour in zip(names, colours):
            ratio = [
                results[f"{p}x{n}"][name] / results[f"{p}x{n}"]["cca"] for n in SIZES
            ]
            ax.plot(SIZES, ratio, "o-", c=colour, lw=2, ms=8, label=name)
            ax.annotate(
                f"{ratio[0]:.2f}",
                (SIZES[0], ratio[0]),
                xytext=(-6, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=9,
                color=ink,
            )
        ax.set(
            xscale="log",
            ylim=(0.4, 1.05),
            xlim=(20, 300),
            title=f"{p} + {p} features",
            xlabel="context rows",
        )
        ax.set_xticks(SIZES, [str(n) for n in SIZES])
        ax.minorticks_off()
    axes[0].set_ylabel("component-1 held-out correlation / CCA's")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[3]
    width = 0.8 / len(names)
    for i, (name, colour) in enumerate(zip(names, colours)):
        r2 = results[f"8x{SIZES[-1]}"][f"{name}_r2"]
        xs = [k + (i - (len(names) - 1) / 2) * width for k in range(K_MAX)]
        bars = ax.bar(xs, r2, width * 0.9, color=colour, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, color=ink, padding=2)
    ax.set_xticks(range(K_MAX), [f"comp. {k + 1}" for k in range(K_MAX)])
    ax.set(
        ylim=(0, 1.1),
        ylabel="R² of the score on the row's X",
        title=f"How linear the scores are (8 + 8, {SIZES[-1]} rows)",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", c=grid, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "dimension_check.png", dpi=150)


def main() -> None:
    """Evaluate the named checkpoints and save the numbers and the figure."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    named = dict(arg.split("=", 1) for arg in sys.argv[2:])
    results = evaluate({name: load(path) for name, path in named.items()})
    (out / "dimension_check.json").write_text(json.dumps(results, indent=1))
    plot(results, list(named), out)


if __name__ == "__main__":
    main()
