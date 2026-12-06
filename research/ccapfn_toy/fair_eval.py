"""Compare a trained toy CCAPFN with tuned classical baselines on fresh prior tasks.

Scores: ridge CCA whose shrinkage is picked per task by 5-fold cross-validation
of the component-1 correlation, refit on all context rows.

Spectrum: for rho_1, the in-sample CCA correlation, the cross-validated
correlation at the chosen shrinkage, and a bias-corrected bootstrap; for 80%
intervals, percentile and basic bootstrap intervals; for the number of real
components, Bartlett's sequential chi-squared test.

Run: python fair_eval.py --checkpoint run/ccapfn.pt --out run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ccapfn_toy import (
    CCAPFN,
    REAL,
    column_correlations,
    linear_cca,
    sample_tasks,
)
from scipy.stats import chi2
from torch import Tensor

GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99)
SIZES = (32, 64, 128, 256)


def pfn_outputs(
    model: CCAPFN, cx: Tensor, cy: Tensor, tx: Tensor, ty: Tensor
) -> tuple[Tensor, ...]:
    """The model's scores, quantiles and logits, in chunks of 32 tasks."""
    chunks = [
        model(cx[i : i + 32], cy[i : i + 32], tx[i : i + 32], ty[i : i + 32])
        for i in range(0, cx.shape[0], 32)
    ]
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def cv_ridge_cca(x: Tensor, y: Tensor, folds: int = 5) -> tuple[Tensor, ...]:
    """Per-task shrinkage chosen by pooled cross-validated component-1 correlation.

    Returns the refit weights and means, the chosen shrinkage, and the
    cross-validated correlation at that shrinkage.
    """
    b, n, _ = x.shape
    fold = torch.arange(n) % folds
    sums = torch.zeros(len(GRID), b, 3)
    for f in range(folds):
        val = fold == f
        for i, shrinkage in enumerate(GRID):
            wx, wy, _, mx, my = linear_cca(x[:, ~val], y[:, ~val], shrinkage)
            a = ((x[:, val] - mx) @ wx[..., :1])[..., 0]
            c = ((y[:, val] - my) @ wy[..., :1])[..., 0]
            sums[i] += torch.stack([(a * c).sum(1), (a * a).sum(1), (c * c).sum(1)], -1)
    cv = sums[..., 0] / (sums[..., 1] * sums[..., 2]).sqrt()
    best = cv.argmax(0)
    refits = [linear_cca(x, y, s) for s in GRID]
    pick = torch.arange(b)
    wx = torch.stack([r[0] for r in refits])[best, pick]
    wy = torch.stack([r[1] for r in refits])[best, pick]
    mx = torch.stack([r[3] for r in refits])[best, pick]
    my = torch.stack([r[4] for r in refits])[best, pick]
    return wx, wy, mx, my, torch.tensor(GRID)[best], cv[best, pick]


def bootstrap_rho1(x: Tensor, y: Tensor, draws: int, g: torch.Generator) -> Tensor:
    """In-sample CCA rho_1 on ``draws`` row resamples: (draws, b)."""
    n = x.shape[1]
    out = []
    for _ in range(draws):
        idx = torch.randint(0, n, (n,), generator=g)
        out.append(linear_cca(x[:, idx], y[:, idx], 0.0)[2][:, 0])
    return torch.stack(out)


def bartlett_rank(s: Tensor, n: int, p: int, q: int, alpha: float = 0.05) -> np.ndarray:
    """Bartlett's sequential test: first k whose remaining correlations look null."""
    s = s.clamp(max=1 - 1e-6).numpy()
    m = min(p, q)
    rank = np.full(s.shape[0], m)
    decided = np.zeros(s.shape[0], dtype=bool)
    for k in range(m):
        stat = -(n - 1 - (p + q + 1) / 2) * np.log(1 - s[:, k:m] ** 2).sum(1)
        accept = chi2.sf(stat, (p - k) * (q - k)) > alpha
        rank[accept & ~decided] = k
        decided |= accept
    return np.minimum(rank, s.shape[1])


def evaluate(model: CCAPFN, tasks: int, draws: int) -> dict:
    """Every metric at every context size, as lists over tasks."""
    g = torch.Generator().manual_seed(2468)
    results = {}
    for n in SIZES:
        x, y, rho = sample_tasks(tasks, n + 256, 8, 8, g)
        cx, cy, tx, ty = x[:, :n], y[:, :n], x[:, n:], y[:, n:]
        with torch.no_grad():
            u, v, quantiles, logits = pfn_outputs(model, cx, cy, tx, ty)
        wx, wy, mx, my, chosen, cv_rho1 = cv_ridge_cca(cx, cy)
        tuned = column_correlations((tx - mx) @ wx, (ty - my) @ wy)
        plain_w = linear_cca(cx, cy, 0.0)
        plain = column_correlations(
            (tx - plain_w[3]) @ plain_w[0], (ty - plain_w[4]) @ plain_w[1]
        )
        insample = plain_w[2]
        boot = bootstrap_rho1(cx, cy, draws, g)
        bq = torch.quantile(boot, torch.tensor([0.1, 0.5, 0.9]), dim=0).T
        theta = insample[:, 0]
        pfn_pairs = column_correlations(u, v)
        results[str(n)] = {
            "rho1": rho[:, 0].tolist(),
            "rho2": rho[:, 1].tolist(),
            "true_rank": (rho >= REAL).sum(1).tolist(),
            "pfn_heldout1": pfn_pairs[:, 0].tolist(),
            "pfn_heldout2": pfn_pairs[:, 1].tolist(),
            "pfn_u1_u2": column_correlations(u[..., :1], u[..., 1:2])[:, 0].tolist(),
            "cv_ridge_heldout1": tuned[:, 0].tolist(),
            "cv_ridge_heldout2": tuned[:, 1].tolist(),
            "cca_heldout1": plain[:, 0].tolist(),
            "cca_heldout2": plain[:, 1].tolist(),
            "chosen_shrinkage": chosen.tolist(),
            "pfn_q": quantiles[:, 0].tolist(),
            "pfn_rank": (torch.sigmoid(logits) > 0.5).sum(1).tolist(),
            "insample_rho1": theta.tolist(),
            "cv_rho1": cv_rho1.tolist(),
            "boot_corrected_rho1": (2 * theta - bq[:, 1]).tolist(),
            "boot_percentile": bq[:, [0, 2]].tolist(),
            "boot_basic": torch.stack(
                [2 * theta - bq[:, 2], 2 * theta - bq[:, 0]], 1
            ).tolist(),
            "bartlett_rank": bartlett_rank(insample, n, 8, 8).tolist(),
        }
        print(n, json.dumps(summarise(results[str(n)])), flush=True)
    return results


def summarise(e: dict) -> dict:
    """Task-averaged numbers for one context size."""
    rho = np.array(e["rho1"])
    q = np.array(e["pfn_q"])

    def coverage(lo_hi: list) -> float:
        lo_hi = np.asarray(lo_hi)
        return float(((rho >= lo_hi[:, 0]) & (rho <= lo_hi[:, 1])).mean())

    def width(lo_hi: list) -> float:
        lo_hi = np.asarray(lo_hi)
        return float((lo_hi[:, 1] - lo_hi[:, 0]).mean())

    pfn_interval = q[:, [0, 2]]
    truth = np.array(e["true_rank"])
    out = {
        key: float(np.nanmean(e[key]))
        for key in (
            "pfn_heldout1",
            "cv_ridge_heldout1",
            "cca_heldout1",
            "pfn_heldout2",
            "cv_ridge_heldout2",
            "cca_heldout2",
        )
    }
    out |= {
        "pfn_abs_u1_u2": float(np.nanmean(np.abs(e["pfn_u1_u2"]))),
        "mae_pfn_median": float(np.abs(q[:, 1] - rho).mean()),
        "mae_insample": float(np.abs(np.array(e["insample_rho1"]) - rho).mean()),
        "mae_cv": float(np.abs(np.array(e["cv_rho1"]) - rho).mean()),
        "mae_boot_corrected": float(
            np.abs(np.array(e["boot_corrected_rho1"]) - rho).mean()
        ),
        "cover_pfn": coverage(pfn_interval),
        "cover_boot_percentile": coverage(e["boot_percentile"]),
        "cover_boot_basic": coverage(e["boot_basic"]),
        "width_pfn": width(pfn_interval),
        "width_boot": width(e["boot_percentile"]),
        "rank_acc_pfn": float((np.array(e["pfn_rank"]) == truth).mean()),
        "rank_acc_bartlett": float((np.array(e["bartlett_rank"]) == truth).mean()),
    }
    return {k: round(v, 3) for k, v in out.items()}


def plot(summaries: dict[int, dict], out: Path) -> None:
    """Four panels sized for a slide content box."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = list(summaries)
    pfn, base, weak = "#1f5fa8", "#c2571a", "#8a8a8a"
    fig, axes = plt.subplots(1, 4, figsize=(13.33, 5.6))

    def series(
        ax: plt.Axes, key: str, label: str, color: str, style: str = "o-"
    ) -> None:
        ax.plot(sizes, [summaries[n][key] for n in sizes], style, c=color, label=label)

    ax = axes[0]
    series(ax, "pfn_heldout1", "CCAPFN, comp. 1", pfn)
    series(ax, "cv_ridge_heldout1", "CV-tuned ridge CCA, comp. 1", base)
    series(ax, "cca_heldout1", "plain CCA, comp. 1", weak)
    series(ax, "pfn_heldout2", "CCAPFN, comp. 2", pfn, "s--")
    series(ax, "cv_ridge_heldout2", "CV-tuned ridge CCA, comp. 2", base, "s--")
    ax.set(ylabel="held-out canonical correlation", title="Scores on new rows")

    ax = axes[1]
    series(ax, "mae_pfn_median", "CCAPFN median", pfn)
    series(ax, "mae_cv", "cross-validated rho_1", base)
    series(ax, "mae_boot_corrected", "bootstrap bias-corrected", base, "s--")
    series(ax, "mae_insample", "in-sample CCA", weak)
    ax.set(ylabel="mean absolute error", title="Estimating population rho_1")

    ax = axes[2]
    series(ax, "cover_pfn", "CCAPFN 80% interval", pfn)
    series(ax, "cover_boot_basic", "basic bootstrap", base)
    series(ax, "cover_boot_percentile", "percentile bootstrap", base, "s--")
    ax.axhline(0.8, c="k", lw=1, ls=":")
    ax.set(ylim=(0, 1), ylabel="coverage of population rho_1", title="80% intervals")

    ax = axes[3]
    series(ax, "rank_acc_pfn", "CCAPFN", pfn)
    series(ax, "rank_acc_bartlett", "Bartlett test (5%)", base)
    ax.set(
        ylim=(0, 1),
        ylabel=f"exact accuracy (rho >= {REAL})",
        title="Number of real components",
    )

    for ax in axes:
        ax.set(xscale="log", xlabel="context rows (8 + 8 features)")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fair_eval.png", dpi=150)


def main() -> None:
    """Load the checkpoint, evaluate, save numbers and the plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="run/ccapfn.pt")
    parser.add_argument("--tasks", type=int, default=256)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--out", default="run")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    trained = state["args"]
    model = CCAPFN(
        trained["d"],
        trained["layers"],
        trained["heads"],
        head=trained.get("head", "free"),
    )
    model.load_state_dict(state["model"])
    model.eval()
    results = evaluate(model, args.tasks, args.draws)
    out = Path(args.out)
    (out / "fair_eval.json").write_text(json.dumps(results))
    plot({int(n): summarise(e) for n, e in results.items()}, out)


if __name__ == "__main__":
    main()
