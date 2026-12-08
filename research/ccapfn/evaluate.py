"""Evaluate a CCAPFN checkpoint on two-view tasks against classical baselines.

For each nonlinearity (linear, monotone warps, coupling flows), view width and
context size, fresh tasks from the prior are scored on 256 held-out rows:

* the CCAPFN's component-1 held-out correlation, and each component's;
* ridge CCA on the raw views, with the shrinkage chosen by 5-fold
  cross-validation on the context rows, and, as an optimistic bound on any
  tuned ridge CCA, on the held-out rows themselves;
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
from baselines import (
    correlation,
    cv_rho1,
    heldout_by_shrinkage,
    normal_scores,
    tuned_ridge,
)
from prior import KINDS, REAL, sample
from train import build


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, tasks_per_cell: int, device: torch.device, path: Path
) -> None:
    """Metrics per (nonlinearity, width, context rows) cell, saved to ``path``.

    The file is rewritten after every cell, and cells already in it are skipped
    on a rerun. Their tasks are still drawn, so every cell sees the same tasks
    whether or not the run was resumed.
    """
    model.eval()
    g = torch.Generator().manual_seed(2468)
    results = json.loads(path.read_text()) if path.exists() else {}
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
                if f"{kind_name}/{width}/{rows}" in results:
                    continue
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
                ridge_cv, ridge_best = tuned_ridge(x, y, xt, yt)
                copula_cv, copula_best = tuned_ridge(xr, yr, xtr, ytr)
                q = quantiles[:, 0]
                results[f"{kind_name}/{width}/{rows}"] = {
                    "rho1": float(rho[:, 0].mean()),
                    "pfn": float(
                        correlation(scores[:, 0, :, 0], scores[:, 1, :, 0]).mean()
                    ),
                    "pfn_components": [
                        float(
                            correlation(scores[:, 0, :, k], scores[:, 1, :, k]).mean()
                        )
                        for k in range(scores.shape[3])
                    ],
                    "rho_components": rho.mean(0).tolist(),
                    "ridge_cv": float(ridge_cv.mean()),
                    "ridge_best": float(ridge_best.mean()),
                    "copula_cv": float(copula_cv.mean()),
                    "copula_best": float(copula_best.mean()),
                    "oracle_best": float(
                        heldout_by_shrinkage(lx, ly, lxt, lyt).amax(0).mean()
                    ),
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
                path.write_text(json.dumps(results))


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
    model = build(trained, start=False)
    model.load_state_dict(state["model"])
    device = torch.device(args.device)
    evaluate(model.to(device), args.tasks, device, Path(args.out, "evaluation.json"))


if __name__ == "__main__":
    main()
