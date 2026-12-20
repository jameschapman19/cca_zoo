"""Why clusters lose on near-deterministic tables: floor, shrinkage or capacity.

The heavy-tailed cluster head (results/tabjoint_tilted) beats the t-kernel head
on most real tables but loses on video transcoding, naval propulsion and miami
housing, where some columns almost fix others. This asks, with no network,
which of three things the loss comes from, on the benchmark's own tasks
(evaluate_real.tasks: 8 or 16 columns, 64 or 256 context rows, 64 held-out
rows), with the copula baseline's kernel marginals standing in for TabPFN's:

- floor: every component's diagonal gets ``floor`` added; the head adds 1e-4
  (joint.NOISE), which in normal scores is a standard deviation of 0.01;
- shrinkage: each cluster's covariance is pulled towards the context's
  overall covariance with ``s`` pseudo-rows;
- capacity: K clusters against one bump per row.

Scorers, all Gaussian mixtures on normal scores, each against the copula (one
Gaussian) in nats per cell of held-out rows:

- ``kde``: a bump on every row, shaped like the overall covariance, its scale
  chosen by leave-one-out likelihood on the context;
- ``parzen``: a bump on every row shaped by its 8 nearest rows' scatter,
  shrunk halfway to the overall covariance, scale by leave-one-out;
- ``em/K/s``: K tilted clusters fitted by EM with shrinkage s.

Every scorer runs at each floor. A family's best over its grid, picked on the
held-out rows, bounds what a perfectly tuned member of it can do.

Run: python nearexact.py --cache openml --out results/tabjoint_longer
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import copula
import numpy as np
import pandas as pd
import torch
from atoms import log_densities, scores
from evaluate_real import continuous, fetch, tasks

TABLES = ("video_transcoding", "naval_propulsion_plant", "miami_housing",
          "abalone", "california_housing", "kin8nm")  # fmt: skip
NEAR_EXACT = TABLES[:3]
FLOORS = (1e-4, 1e-6)
CLUSTERS = (4, 16, 64, 128)
SHRINK = (0.01, 0.1, 1.0)
SCALES = torch.logspace(-2.5, 0, 16, dtype=torch.float64)
NEIGHBOURS = 8
STEPS = 60


def mixture(z: torch.Tensor, mu: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Log density (m,) of z under equal-weight Gaussians at mu with cov."""
    log_w = torch.full((len(mu),), -math.log(len(mu)), dtype=z.dtype)
    return torch.logsumexp(log_densities(z, log_w, mu, cov), 1)


def leave_one_out(z: torch.Tensor, shapes: torch.Tensor, floor: float) -> float:
    """The bump scale that best predicts each context row from the others.

    Bumps are shape times scale^2, plus the floor on the diagonal.
    """
    n, c = z.shape
    eye = torch.eye(c, dtype=z.dtype)
    best, chosen = -math.inf, float(SCALES[0])
    for h in SCALES:
        cov = h**2 * shapes + floor * eye
        log = log_densities(z, torch.zeros(n, dtype=z.dtype), z, cov)
        log = log.masked_fill(torch.eye(n, dtype=torch.bool), -math.inf)
        score = float((torch.logsumexp(log, 1) - math.log(n - 1)).mean())
        if score > best:
            best, chosen = score, float(h)
    return chosen


def local_shapes(z: torch.Tensor, overall: torch.Tensor) -> torch.Tensor:
    """Each row's 8 nearest rows' scatter about it, shrunk halfway to overall."""
    d = torch.cdist(z, z)
    d.fill_diagonal_(math.inf)
    near = d.topk(NEIGHBOURS, largest=False).indices  # (n, k)
    gap = z[near] - z[:, None]  # (n, k, c)
    scatter = gap.mT @ gap / NEIGHBOURS
    return 0.5 * scatter + 0.5 * overall


def em(
    z: torch.Tensor, k: int, shrink: float, floor: float, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """K tilted clusters by EM, each covariance shrunk to the overall one."""
    n, c = z.shape
    eye = torch.eye(c, dtype=z.dtype)
    overall = torch.cov(z.T)
    mu = z[torch.randperm(n, generator=g)[:k]]
    cov = (overall + floor * eye).expand(k, c, c).clone()
    log_w = torch.full((k,), -math.log(k), dtype=z.dtype)
    for _ in range(STEPS):
        resp = torch.softmax(log_densities(z, log_w, mu, cov), 1)
        count = resp.sum(0)
        log_w = (count / n).log()
        mu = resp.T @ z / count[:, None].clamp_min(1e-12)
        gap = z[None] - mu[:, None]  # (k, n, c)
        scatter = torch.einsum("nk,kni,knj->kij", resp, gap, gap)
        cov = (scatter + shrink * overall) / (count + shrink)[:, None, None]
        cov = cov + floor * eye
    return log_w, mu, cov


def score_task(x: np.ndarray, xq: np.ndarray, g: torch.Generator) -> dict[str, float]:
    """Every scorer's gain per cell over the copula on one task."""
    n, c = x.shape
    xt, xqt = torch.from_numpy(x), torch.from_numpy(xq)
    fitted = copula.fit(
        xt[None].float(), torch.ones(1, n, dtype=torch.bool),
        torch.ones(1, c, dtype=torch.bool),
    )  # fmt: skip
    z, _ = scores(fitted, xt.float())
    zq, _ = scores(fitted, xqt.float())
    z, zq = z.double(), zq.double()
    eye = torch.eye(c, dtype=z.dtype)
    overall = torch.cov(z.T)
    base = mixture(zq, z.mean(0, keepdim=True), (overall + 1e-6 * eye)[None])
    out = {}
    shapes = {"kde": overall.expand(n, c, c), "parzen": local_shapes(z, overall)}
    for floor in FLOORS:
        for name, shape in shapes.items():
            h = leave_one_out(z, shape, floor)
            log = mixture(zq, z, h**2 * shape + floor * eye)
            out[f"{floor:g}/{name}"] = float((log - base).mean()) / c
        for k in CLUSTERS:
            if 2 * k > n:
                continue
            for s in SHRINK:
                log_w, mu, cov = em(z, k, s, floor, g)
                log = torch.logsumexp(log_densities(zq, log_w, mu, cov), 1)
                out[f"{floor:g}/em/{k}/{s:g}"] = float((log - base).mean()) / c
    return out


def main() -> None:
    """Score every table, width and context size, and write nearexact.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default="openml", help="real tables' parquet")
    parser.add_argument("--tasks", type=int, default=6, help="tasks per cell")
    parser.add_argument("--out", default="results/tabjoint_longer")
    args = parser.parse_args()
    found = fetch(Path(args.cache))
    g = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    result: dict = {}
    for name in TABLES:
        path, ignored = found[name]
        data = continuous(pd.read_parquet(path), ignored)
        for width in (4, 8):
            for rows in (64, 256):
                table = tasks(data, width, rows, args.tasks, rng)
                cells = []
                for i in range(args.tasks):
                    on = table.columns[i]
                    x = table.context[i][:, on].double().numpy()
                    xq = table.queries[i][:, on].double().numpy()
                    cells.append(score_task(x, xq, g))
                key = f"{name}/{width}/{rows}"
                result[key] = {
                    k: round(float(np.mean([cell[k] for cell in cells])), 4)
                    for k in cells[0]
                }
                print(key, json.dumps(result[key]), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nearexact.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
