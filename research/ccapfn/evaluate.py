"""Evaluate a CCAPFN checkpoint on two-view tasks against classical baselines.

For each nonlinearity (linear, monotone warps, coupling flows), view width and
context size, fresh tasks from the prior are scored on 256 held-out rows:

* the CCAPFN's component-1 held-out correlation;
* ridge CCA on the raw views, with the shrinkage chosen on the held-out rows
  themselves, so an optimistic bound on any tuned ridge CCA;
* the same after a rank-based normal-scores transform per column (copula CCA),
  which undoes monotone warps;
* the same on the views before any nonlinearity, an oracle that knows the maps;
* the population ceiling, the leading canonical correlation.

It also reports the spectrum head's error and interval coverage for the
leading component against the cross-validated copula estimate.

Run: python evaluate.py --checkpoint run/ccapfn.pt --out run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from model import CCAPFN
from prior import FLOW, LINEAR, MONOTONE, REAL, sample
from train import correlation

GRID = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
KINDS = {"linear": LINEAR, "monotone": MONOTONE, "flow": FLOW}


def ridge_cca(
    x: torch.Tensor, y: torch.Tensor, shrinkage: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched ridge CCA's leading weights and the training means."""
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    n = x.shape[1] - 1

    def inv_sqrt(c: torch.Tensor) -> torch.Tensor:
        diag = torch.diag_embed(torch.diagonal(c, dim1=1, dim2=2))
        vals, vecs = torch.linalg.eigh((1 - shrinkage) * c + shrinkage * diag)
        return vecs @ torch.diag_embed(vals.clamp_min(1e-8) ** -0.5) @ vecs.mT

    wx = inv_sqrt((x - mx).mT @ (x - mx) / n)
    wy = inv_sqrt((y - my).mT @ (y - my) / n)
    left, _, right = torch.linalg.svd(wx @ ((x - mx).mT @ (y - my) / n) @ wy)
    return wx @ left[..., :1], wy @ right.mT[..., :1], mx, my


def best_ridge(
    x: torch.Tensor, y: torch.Tensor, xt: torch.Tensor, yt: torch.Tensor
) -> torch.Tensor:
    """Held-out correlation of ridge CCA at the best shrinkage per task."""
    scores = []
    for s in GRID:
        wx, wy, mx, my = ridge_cca(x, y, s)
        scores.append(correlation(((xt - mx) @ wx)[..., 0], ((yt - my) @ wy)[..., 0]))
    return torch.stack(scores).amax(0)


def normal_scores(
    context: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal scores of context and other rows by their rank among context rows."""
    ordered = context.sort(1).values.mT.contiguous()
    n = context.shape[1]

    def transform(t: torch.Tensor) -> torch.Tensor:
        t = t.mT.contiguous()
        below = torch.searchsorted(ordered, t, right=False)
        upto = torch.searchsorted(ordered, t, right=True)
        return torch.special.ndtri((below + upto + 1) / (2 * (n + 1))).mT

    return transform(context), transform(rows)


def cv_rho1(x: torch.Tensor, y: torch.Tensor, folds: int = 5) -> torch.Tensor:
    """Cross-validated correlation of ridge CCA's (shrinkage 0.1) first pair."""
    fold = torch.arange(x.shape[1]) % folds
    u, v = torch.zeros(x.shape[:2]), torch.zeros(x.shape[:2])
    for f in range(folds):
        train, test = fold != f, fold == f
        wx, wy, mx, my = ridge_cca(x[:, train], y[:, train], 0.1)
        u[:, test] = ((x[:, test] - mx) @ wx)[..., 0]
        v[:, test] = ((y[:, test] - my) @ wy)[..., 0]
    return correlation(u, v)


@torch.no_grad()
@torch.inference_mode()
def evaluate(model: CCAPFN, tasks_per_cell: int, device: torch.device) -> dict:
    """Metrics per (nonlinearity, width, context rows) cell."""
    model.eval()
    g = torch.Generator().manual_seed(2468)
    results = {}
    for kind_name, kind in KINDS.items():
        for width in (8, 16, 32):
            for rows in (32, 64, 128, 256):
                t = sample(
                    tasks_per_cell,
                    rows,
                    width,
                    2,
                    256,
                    g,
                    exact=True,
                    kind=kind,
                    missing=False,
                )
                scores, quantiles, logits = [], [], []
                for i in range(0, tasks_per_cell, 8):
                    out = model(
                        t.context[i : i + 8].to(device),
                        t.observed[i : i + 8].to(device),
                        t.queries[i : i + 8].to(device),
                        t.columns[i : i + 8].to(device),
                        2,
                    )
                    for store, value in zip((scores, quantiles, logits), out[:3]):
                        store.append(value.float().cpu())
                scores, quantiles, logits = (
                    torch.cat(s) for s in (scores, quantiles, logits)
                )
                x, y = t.context[..., :width], t.context[..., width:]
                xt, yt = t.queries[..., :width], t.queries[..., width:]
                (xr, xtr), (yr, ytr) = normal_scores(x, xt), normal_scores(y, yt)
                lx, ly = t.linear_context[..., :width], t.linear_context[..., width:]
                lxt, lyt = t.linear_queries[..., :width], t.linear_queries[..., width:]
                rho = t.strength
                q = quantiles[:, 0]
                results[f"{kind_name}/{width}/{rows}"] = {
                    "rho1": float(rho[:, 0].mean()),
                    "pfn": float(
                        correlation(scores[:, 0, :, 0], scores[:, 1, :, 0]).mean()
                    ),
                    "ridge_best": float(best_ridge(x, y, xt, yt).mean()),
                    "copula_best": float(best_ridge(xr, yr, xtr, ytr).mean()),
                    "oracle_best": float(best_ridge(lx, ly, lxt, lyt).mean()),
                    "pfn_mae": float((q[:, 1] - rho[:, 0]).abs().mean()),
                    "cv_copula_mae": float((cv_rho1(xr, yr) - rho[:, 0]).abs().mean()),
                    "pfn_cover80": float(
                        ((rho[:, 0] >= q[:, 0]) & (rho[:, 0] <= q[:, 2])).float().mean()
                    ),
                    "pfn_rank_accuracy": float(
                        ((torch.sigmoid(logits) > 0.5).sum(1) == (rho >= REAL).sum(1))
                        .float()
                        .mean()
                    ),
                }
                print(
                    kind_name,
                    width,
                    rows,
                    json.dumps(results[f"{kind_name}/{width}/{rows}"]),
                    flush=True,
                )
    return results


def main() -> None:
    """Load a checkpoint, evaluate it and save the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--out", default="run")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    trained = state["args"]
    model = CCAPFN(trained["d"], trained["layers"], trained["heads"])
    model.load_state_dict(state["model"])
    device = torch.device(args.device)
    results = evaluate(model.to(device), args.tasks, device)
    Path(args.out, "evaluation.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
