"""Oracle references for the synthetic evaluation.

Draws exactly the tasks evaluate_joint.py scores (same seed, same order), maps
context and queries to canonical coordinates with the true maps, then fits a
Gaussian there: by maximum likelihood, and by a normal-inverse-Wishart
posterior predictive centred on the truth's mean and unit variances, with its
strength tuned per cell in hindsight. What remains is the cost of learning
the correlations alone; every warp and coupling is given.

Run: python oracle_floor.py out.json
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import torch
from evaluate_joint import ROWS, VIEWS, WIDTHS
from prior import K_MAX, KINDS, Tasks, sample

TASKS, STRENGTHS = 64, tuple(2**k for k in range(16))


def gaussian(x: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Log density of rows x under N(mean, cov)."""
    normal = torch.distributions.MultivariateNormal(mean, covariance_matrix=cov)
    return normal.log_prob(x)


def student(
    x: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor, dof: float
) -> torch.Tensor:
    """Log density of rows x under a multivariate t."""
    d = x.shape[-1]
    chol = torch.linalg.cholesky(scale)
    white = torch.linalg.solve_triangular(chol, (x - loc).mT, upper=False).mT
    return (
        math.lgamma((dof + d) / 2) - math.lgamma(dof / 2)
        - 0.5 * d * math.log(dof * math.pi) - torch.log(torch.diagonal(chol)).sum()
        - 0.5 * (dof + d) * torch.log1p((white**2).sum(-1) / dof)
    )  # fmt: skip


def canonical(t: Tasks, x: torch.Tensor) -> torch.Tensor:
    """Rows x (b, m, M * P) in the truth's canonical coordinates."""
    width = t.density.valid.shape[2]
    return torch.cat(
        [t.density.canonical(x.double()[..., v * width : (v + 1) * width], v)[0]
         for v in range(VIEWS)], -1,
    )  # fmt: skip


def cell(t: Tasks) -> dict:
    """Mean excess per cell over the truth of both oracle fits, one batch."""
    context, queries = canonical(t, t.context), canonical(t, t.queries)
    b, c = t.columns.shape
    load = t.density.loadings.double().reshape(b, c, K_MAX)
    true = load @ load.mT
    true = true - torch.diag_embed(torch.diagonal(true, dim1=1, dim2=2)) + torch.eye(c)
    mle, bayes = [], {s: [] for s in STRENGTHS}
    for i in range(b):
        keep = t.columns[i]
        x, q = context[i][:, keep], queries[i][:, keep]
        n, d = x.shape
        truth = gaussian(q, torch.zeros(d, dtype=q.dtype), true[i][keep][:, keep])
        mean = x.mean(0)
        scatter = (x - mean).mT @ (x - mean)
        mle.append(float((truth - gaussian(q, mean, scatter / n)).mean()) / d)
        kappa = 1 + n  # prior mean 0 with weight 1
        shift = n / kappa * torch.outer(mean, mean)
        for s in STRENGTHS:  # prior covariance I with weight s
            dof = s + n + 2
            scale = (s * torch.eye(d, dtype=q.dtype) + scatter + shift) * (
                (kappa + 1) / (kappa * dof)
            )
            fit = student(q, n * mean / kappa, scale, dof)
            bayes[s].append(float((truth - fit).mean()) / d)
    best = min(STRENGTHS, key=lambda s: sum(bayes[s]))
    return {"mle": sum(mle) / b, "shrunk": sum(bayes[best]) / b, "strength": best}


def main() -> None:
    """Score both oracles on every evaluation cell and write them out."""
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(2468)
    results = {}
    for kind, width, rows in itertools.product(KINDS, WIDTHS, ROWS):
        t = sample(
            TASKS, rows, width, VIEWS, 256, g, exact=True,
            kind=KINDS[kind], missing=False, density=True,
        )  # fmt: skip
        results[f"{kind}/{width}/{rows}"] = cell(t)
        print(f"{kind}/{width}/{rows}", json.dumps(results[f"{kind}/{width}/{rows}"]))
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
