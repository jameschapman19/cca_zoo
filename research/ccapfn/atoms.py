"""Atom families fitted by plain EM: what the population head's family can do.

Each column goes to normal scores through the copula baseline's kernel
marginals, and the scores get a mixture of M Gaussian atoms whose covariances
are diagonal (a latent class model: cells independent given the atom), a
diagonal plus their top RANK directions (close to a mixture of factor
analysers), or full. Densities stay exact: the mixture's log density in scores
plus the marginals' log Jacobians.

``capacity`` fits each family by EM to a large sample of synthetic tasks with
exact densities and scores fresh rows against the truth, for M from 1 to 1,024:
how many atoms of each shape the family needs, with data not the limit.

``context`` is the classical per-table analyst: on each 32 to 256-row
validation context, EM for every M in CONTEXT_ATOMS and both diagonal and full
atoms, picking the fit with the best BIC. It is the population head without
the network.

``real`` asks the capacity question of real tables, where no truth exists:
on each OpenML-CTR23 table's continuous columns, with 8 and with 16 columns
drawn at random, EM fits each family to up to ``--rows`` rows and scores
held-out rows, reported as the gain per cell over the Gaussian copula (one
full atom). Whether product atoms can beat the copula on real data with
plenty of rows, and how many it takes, bounds what TabCensus can reach.

Run: python atoms.py capacity --out results/population
     python atoms.py context --out results/population
     python atoms.py real --cache openml --out results/census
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
from prior import KINDS, Tasks, sample

LOG2PI = math.log(2 * math.pi)
VIEWS, WIDTHS, ROWS = 2, (4, 8), (32, 64, 128, 256)
RANK = 2
CAPACITY_ATOMS = (1, 4, 16, 64, 256, 1024)
CONTEXT_ATOMS = (1, 2, 4, 8, 16)
RIDGE = 1e-3  # added to every atom's diagonal, in score units
CHUNK = 1024  # rows per E-step pass


def scores(fitted: copula.Copula, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal scores (m, c) of rows x, and their summed log Jacobians (m,).

    Uses one task's kernel marginals, 256 rows at a time.
    """
    parts = [fitted.warp(x[None, i : i + 256]) for i in range(0, len(x), 256)]
    z = torch.cat([z for z, _ in parts], 1)[0]
    log = torch.cat([log for _, log in parts], 1)[0]
    return z, log.sum(-1)


def restrict(cov: torch.Tensor, shape: str) -> torch.Tensor:
    """Covariances (M, c, c) cut to a diagonal, rank RANK plus diagonal, or kept."""
    if shape == "full":
        return cov
    diagonal = torch.diagonal(cov, dim1=-2, dim2=-1)
    if shape == "diag":
        return torch.diag_embed(diagonal)
    values, vectors = torch.linalg.eigh(cov)
    top = vectors[..., -RANK:] * values[..., None, -RANK:].clamp_min(0).sqrt()
    kept = top @ top.mT
    rest = (diagonal - torch.diagonal(kept, dim1=-2, dim2=-1)).clamp_min(0)
    return kept + torch.diag_embed(rest)


def log_densities(
    z: torch.Tensor, log_w: torch.Tensor, mu: torch.Tensor, cov: torch.Tensor
) -> torch.Tensor:
    """Log (weight times density) (m, M) of rows z (m, c) under every atom."""
    chol = torch.linalg.cholesky(cov)
    logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    out = []
    for i in range(0, z.shape[0], CHUNK):
        gap = (z[i : i + CHUNK][None] - mu[:, None]).mT  # (M, c, m)
        white = torch.linalg.solve_triangular(chol, gap, upper=False)
        quad = (white**2).sum(1).T  # (m, M)
        out.append(log_w - 0.5 * (quad + logdet + LOG2PI * z.shape[1]))
    return torch.cat(out)


def em(
    z: torch.Tensor, atoms: int, shape: str, steps: int, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EM for M atoms of one shape on rows z (n, c).

    Returns log weights, means and covariances. Atoms start on random rows with
    the overall covariance.
    """
    n, c = z.shape
    eye = torch.eye(c, dtype=z.dtype)
    overall = torch.cov(z.T).reshape(c, c) + RIDGE * eye
    pick = torch.randperm(n, generator=g)[:atoms]
    mu = z[pick]
    cov = restrict(overall.expand(atoms, c, c), shape) + RIDGE * eye
    log_w = torch.full((atoms,), -math.log(atoms), dtype=z.dtype)
    for _ in range(steps):
        resp = torch.softmax(log_densities(z, log_w, mu, cov), 1)  # (n, M)
        count = resp.sum(0) + 1e-10
        log_w = (count / n).log()
        mu = resp.T @ z / count[:, None]
        second = (resp.T @ (z[:, :, None] * z[:, None]).reshape(n, c * c)).reshape(
            atoms, c, c
        ) / count[:, None, None]
        cov = second - mu[:, :, None] * mu[:, None]
        # an atom with a row or two gets pulled towards the overall covariance
        cov = (count[:, None, None] * cov + overall) / (count[:, None, None] + 1)
        cov = restrict(cov, shape) + RIDGE * eye
    return log_w, mu, cov


def mixture_log_prob(z: torch.Tensor, fit: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Log density (m,) of scores z (m, c) under a fitted mixture."""
    return torch.logsumexp(log_densities(z, *fit), 1)


def parameters(atoms: int, c: int, shape: str) -> int:
    """Free parameters of a mixture, for BIC."""
    per = {"diag": c, "rank": c + RANK * c - RANK * (RANK - 1) // 2,
           "full": c * (c + 1) // 2}[shape]  # fmt: skip
    return atoms - 1 + atoms * (c + per)


def capacity(args: argparse.Namespace) -> dict:
    """Excess over the truth per cell, by kind, width, shape and atom count."""
    g = torch.Generator().manual_seed(11)
    out = {}
    sizes = tuple(map(int, args.atoms.split(",")))
    for kind, width in ((k, w) for k in KINDS for w in WIDTHS):
        t = sample(
            args.tasks, args.rows, width, VIEWS, 2000, g, exact=True,
            kind=KINDS[kind], missing=False, density=True, ancestral=True,
        )  # fmt: skip
        truth = t.density.log_prob(t.queries).double()
        c = 2 * width
        for i in range(args.tasks):
            context, queries = t.context[i].double(), t.queries[i].double()
            rows = torch.ones(1, len(context), dtype=torch.bool)
            fitted = copula.fit(context[None, : args.kde], rows[:, : args.kde],
                                t.columns[i : i + 1])  # fmt: skip
            z, _ = scores(fitted, context)
            zq, jac = scores(fitted, queries)
            for shape in ("diag", "rank", "full"):
                for atoms in sizes:
                    if shape == "full" and atoms > 256:
                        continue
                    fit = em(z, atoms, shape, args.steps, g)
                    logp = mixture_log_prob(zq, fit) + jac
                    excess = float((truth[i] - logp).mean()) / c
                    out.setdefault(f"{kind}/{width}/{shape}/{atoms}", []).append(excess)
                    print(kind, width, i, shape, atoms, round(excess, 4), flush=True)
    return {k: sum(v) / len(v) for k, v in out.items()}


def context_fits(t: Tasks, steps: int, g: torch.Generator) -> torch.Tensor:
    """Each task's held-out log p (b, m) under its BIC-chosen mixture."""
    out = []
    for i in range(len(t.context)):
        context, queries = t.context[i].double(), t.queries[i].double()
        n, c = context.shape
        rows = torch.ones(1, n, dtype=torch.bool)
        fitted = copula.fit(context[None], rows, t.columns[i : i + 1])
        z, jac_c = scores(fitted, context)
        zq, jac = scores(fitted, queries)
        best, chosen = -math.inf, None
        for shape in ("diag", "full"):
            for atoms in CONTEXT_ATOMS:
                if atoms * 2 > n:
                    continue
                fit = em(z, atoms, shape, steps, g)
                loglik = float((mixture_log_prob(z, fit) + jac_c).sum())
                bic = loglik - 0.5 * parameters(atoms, c, shape) * math.log(n)
                if bic > best:
                    best, chosen = bic, fit
        out.append(mixture_log_prob(zq, chosen) + jac)
    return torch.stack(out)


def context(args: argparse.Namespace) -> dict:
    """Excess over the truth per cell of the BIC-chosen mixture, the copula too."""
    g = torch.Generator().manual_seed(2025)
    out = {}
    for kind, width, rows in ((k, w, r) for k in KINDS for w in WIDTHS for r in ROWS):
        t = sample(
            args.tasks, rows, width, VIEWS, 256, g, exact=True,
            kind=KINDS[kind], missing=False, density=True, ancestral=True,
        )  # fmt: skip
        truth = t.density.log_prob(t.queries).double()
        c = 2 * width
        mixture = context_fits(t, args.steps, g)
        cop = copula.fit(t.context, t.observed.any(2), t.columns).log_prob(
            t.queries.double()
        )
        out[f"{kind}/{width}/{rows}"] = {
            "mixture": float((truth - mixture).mean()) / c,
            "copula": float((truth - cop).mean()) / c,
        }
        print(kind, width, rows, out[f"{kind}/{width}/{rows}"], flush=True)
    return out


def real(args: argparse.Namespace) -> dict:
    """Held-out gain per cell over the copula, by table, columns, shape and M."""
    from evaluate_real import continuous, fetch

    g = torch.Generator().manual_seed(13)
    rng = np.random.default_rng(13)
    sizes = tuple(map(int, args.atoms.split(",")))
    families = [("diag", m) for m in sizes] + [("full", m) for m in (4, 16)]
    out = {}
    index, shards = map(int, args.shard.split("/"))
    tables = sorted(fetch(Path(args.cache)).items())[index::shards]
    for name, (path, ignored) in tables:
        data = continuous(pd.read_parquet(path), ignored)
        n, available = data.shape
        if available < 4:
            continue
        for c in sorted({min(8, available), min(16, available)}):
            for _ in range(args.tasks):
                picked = rng.permutation(available)[:c]
                order = rng.permutation(n)
                test = order[: min(2000, n // 5)]
                train = order[len(test) :][: args.rows]
                x = torch.from_numpy(data[np.ix_(train, picked)])
                xq = torch.from_numpy(data[np.ix_(test, picked)])
                kde = min(args.kde, len(x))
                fitted = copula.fit(
                    x[None, :kde], torch.ones(1, kde, dtype=torch.bool),
                    torch.ones(1, c, dtype=torch.bool),
                )  # fmt: skip
                z, _ = scores(fitted, x)
                zq, _ = scores(fitted, xq)
                base = mixture_log_prob(zq, em(z, 1, "full", args.steps, g))
                for shape, atoms in families:
                    if atoms * 4 > len(x):
                        continue
                    fit = em(z, atoms, shape, args.steps, g)
                    gain = float((mixture_log_prob(zq, fit) - base).mean()) / c
                    out.setdefault(name, {}).setdefault(
                        f"{c}/{shape}/{atoms}", []
                    ).append(gain)
                    print(name, n, c, shape, atoms, round(gain, 4), flush=True)
    return {
        name: {k: sum(v) / len(v) for k, v in cells.items()}
        for name, cells in out.items()
    }


def main() -> None:
    """Parse arguments, run one test and save it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=("capacity", "context", "real"))
    parser.add_argument("--tasks", type=int, default=2, help="tasks per cell")
    parser.add_argument("--rows", type=int, default=8000, help="capacity sample size")
    parser.add_argument("--kde", type=int, default=2000, help="rows the marginals use")
    parser.add_argument("--steps", type=int, default=60, help="EM iterations")
    parser.add_argument(
        "--atoms",
        default=",".join(map(str, CAPACITY_ATOMS)),
        help="atom counts for the capacity test",
    )
    parser.add_argument("--cache", default="openml", help="real tables' parquet files")
    parser.add_argument(
        "--shard", default="0/1", help="i/k: every k-th real table from i"
    )
    parser.add_argument("--out", default="results/population")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    result = {"capacity": capacity, "context": context, "real": real}[args.test](args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.test}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
