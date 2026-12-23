"""Three ways to break EY on residuals: dependent sources, few rows, the basis.

Predicted before running:

1. Dependence. Correlated Gaussian sources: recovers the canonical variates of
   the sources (they are independent) at every c. Second source partly the
   square of the first (mean dependence): finds the new part z. Scale of the
   second depending on the first: finds it, mean independence still holds.
2. Rows. At n = 300 the default fails beyond the first component: 200 features
   against 240 rows lets the projection absorb anything. TabICL ACECCA and, on
   monotone mixing, linear CCA do better.
3. Basis. At n = 5000 bandwidth 0.5-2 and 50-200 features give the same answer.

Usage: ``stress.py nets`` or ``stress.py ace``. Finished jobs are skipped.
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from nested import mlp
from sklearn.preprocessing import QuantileTransformer
from torch import Tensor, nn

from cca_zoo.linear import CCA
from cca_zoo.tabular import ACECCA

OUT = Path(__file__).parent / "stress.jsonl"
N_TEST = 2000
DEFAULT = {"features": 200, "bandwidth": 1.0, "ridge": 1e-3}


def rotate(angle: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """The pair ``(a, b)`` turned by a row-wise angle."""
    c, s = np.cos(angle), np.sin(angle)
    return [a * c - b * s, a * s + b * c]


def sources(
    design: str, c: float, rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both views' latents, and the ``(n, m)`` targets a method should match."""
    rho = np.array([0.9, 0.8, 0.5]) if design in ("spiral3", "trap") else [0.9, 0.5]
    rho = np.asarray(rho)
    u = rng.standard_normal((n, len(rho)))
    targets = u.copy()
    if design == "correlated":
        cov = np.array([[1, c], [c, 1]])
        u = u @ np.linalg.cholesky(cov).T
        # The canonical variates of the latents, from their population moments.
        vals, vecs = np.linalg.eigh(cov)
        root = vecs @ np.diag(vals**-0.5) @ vecs.T
        cross = cov * rho
        view2 = np.outer(rho, rho) * cov + np.diag(1 - rho**2)
        vals2, vecs2 = np.linalg.eigh(view2)
        root2 = vecs2 @ np.diag(vals2**-0.5) @ vecs2.T
        targets = u @ root @ np.linalg.svd(root @ cross @ root2)[0]
    if design == "mean":
        z = u[:, 1].copy()
        u[:, 1] = c * (u[:, 0] ** 2 - 1) / np.sqrt(2) + np.sqrt(1 - c**2) * z
        targets = np.column_stack([u[:, 0], z, u[:, 1]])
    if design == "scale":
        u[:, 1] *= np.sqrt(1 - c + c * u[:, 0] ** 2)
        targets = u.copy()
    v = rho * u + np.sqrt(1 - rho**2) * rng.standard_normal(u.shape)
    return u, v, targets


def mix(design: str, latent: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One view: monotone warps for ``trap``, rotations by earlier latents else."""
    n = len(latent)
    noise = rng.standard_normal((n, 4))
    if design == "trap":
        warped = [np.exp(latent[:, 0]), latent[:, 1] ** 3, np.tanh(latent[:, 2])]
        return np.column_stack([*warped, noise[:, :2]])
    first, second = latent[:, 0], latent[:, 1]
    columns = [first, *rotate(first, second, noise[:, 0])]
    if design == "spiral3":
        columns += rotate(second, latent[:, 2], noise[:, 1])
    else:
        columns += [noise[:, 1], noise[:, 2]]
    return np.column_stack(columns)


def data(job: dict) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Training views, test views and the test rows' targets."""
    rng = np.random.default_rng(job["seed"])
    n = job["n"]
    u, v, targets = sources(job["design"], job["c"], rng, n + N_TEST)
    train, test = [], []
    for latent in (u, v):
        view = mix(job["design"], latent, rng)
        scaler = QuantileTransformer(
            output_distribution="normal", n_quantiles=min(1000, n)
        ).fit(view[:n])
        out = scaler.transform(view).astype(np.float32)
        train.append(out[:n])
        test.append(out[n:])
    return train, test, targets[n:]


class Basis:
    """A constant, the earlier scores and random Fourier features of them."""

    def __init__(self, features: int, bandwidth: float, linear: bool) -> None:
        rng = torch.Generator().manual_seed(0)
        features = 0 if linear else features
        self.freqs = torch.randn(3, features, generator=rng) / bandwidth
        self.phases = 2 * torch.pi * torch.rand(features, generator=rng)

    def __call__(self, s: Tensor) -> Tensor:
        """The basis at standardised earlier scores."""
        waves = torch.cos(s @ self.freqs[: s.shape[1]] + self.phases)
        return torch.cat([torch.ones(len(s), 1), s, waves], 1)


def project(out: Tensor, fit: Tensor, basis: Basis, ridge: float) -> list[Tensor]:
    """Each score's residual on the earlier ones, coefficients from ``fit``."""
    mean, sd = fit.mean(0).detach(), fit.std(0).detach()
    scores = [out[:, :1] - fit[:, :1].mean(0)]
    for k in range(1, out.shape[1]):
        P = basis(((fit[:, :k] - mean[:k]) / sd[:k]).detach())
        gram = P.T @ P / len(P) + ridge * torch.eye(P.shape[1])
        beta = torch.linalg.solve(gram, P.T @ fit[:, k : k + 1] / len(P))
        here = basis(((out[:, :k] - mean[:k]) / sd[:k]).detach())
        residual = out[:, k : k + 1] - here @ beta
        scores.append(residual - (fit[:, k : k + 1] - P @ beta).mean())
    return scores


class Heads(nn.Module):
    """One small network per component, so a later one cannot move an earlier."""

    def __init__(self, width: int, k: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([mlp(width, 1) for _ in range(k)])

    def forward(self, x: Tensor) -> Tensor:
        """The ``(n, k)`` scores."""
        return torch.cat([h(x) for h in self.heads], 1)


def residual_ey(
    train: list[np.ndarray], test: list[np.ndarray], k: int, job: dict
) -> list[np.ndarray]:
    """Test scores of the residual objective.

    A fifth of the training rows stops the fit; projections are refitted on the
    other four fifths to score new rows.
    """
    basis = Basis(job["features"], job["bandwidth"], job["method"] == "linear")
    n_fit = int(0.8 * len(train[0]))
    x, y = (torch.tensor(v) for v in train)

    def loss(a: Tensor, b: Tensor) -> Tensor:
        total = 0.0
        for r, s in zip(
            project(a, a, basis, job["ridge"]), project(b, b, basis, job["ridge"])
        ):
            total += -2 * (r * s).sum() / (len(r) - 1) + r.var() * s.var()
        return total

    best_value, best_state = np.inf, None
    for decay in [0.0] if job["n"] > 1000 else [0.0, 0.01, 0.1]:
        torch.manual_seed(job["seed"])
        f, g = Heads(x.shape[1], k), Heads(y.shape[1], k)
        params = [*f.parameters(), *g.parameters()]
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=decay)
        best, since, state = np.inf, 0, None
        for _ in range(5000):
            rows = torch.randperm(n_fit)[:1024]
            opt.zero_grad()
            loss(f(x[rows]), g(y[rows])).backward()
            opt.step()
            with torch.no_grad():
                value = loss(f(x[n_fit:]), g(y[n_fit:])).item()
            if value < best - 1e-4:
                best, since = value, 0
                state = copy.deepcopy((f, g))
            else:
                since += 1
            if since == 300:
                break
        if best < best_value:
            best_value, best_state = best, state
    f, g = best_state
    with torch.no_grad():
        return [
            torch.cat(
                project(net(torch.tensor(new)), net(old[:n_fit]), basis, job["ridge"]),
                1,
            ).numpy()
            for net, new, old in zip((f, g), test, (x, y))
        ]


def run(job: dict) -> dict:
    """Fit one job and score it on the test rows."""
    torch.set_num_threads(4 if job["method"] == "ace" else 1)
    train, test, targets = data(job)
    k = 3 if job["design"] in ("spiral3", "trap") else 2
    if job["method"] in ("residual", "linear"):
        p, q = residual_ey(train, test, k, job)
    else:
        if job["method"] == "ace":
            model = ACECCA(n_components=k, random_state=job["seed"])
        else:
            model = CCA(n_components=k)
        p, q = model.fit(train).transform(test)
    found = p.shape[1]
    match = np.abs(np.corrcoef(p.T, targets.T)[:found, found:])
    corr = [float(np.corrcoef(p[:, i], q[:, i])[0, 1]) for i in range(found)]
    return job | {"corr": corr, "match": match.tolist()}


def job(
    design: str,
    n: int,
    seed: int,
    method: str = "residual",
    c: float = 0.0,
    **basis: float,
) -> dict:
    """A job's full description, which is also its identity."""
    return {"design": design, "c": c, "n": n, "seed": seed, "method": method} | (
        DEFAULT | basis
    )


def jobs() -> list[dict]:
    """Every network and linear-CCA job."""
    seeds = range(5)
    out = []
    for method, seed in itertools.product(["residual", "linear"], seeds):
        out += [job("correlated", 5000, seed, method, c) for c in (0.3, 0.6, 0.9)]
        out += [
            job(d, 5000, seed, method, c)
            for d, c in itertools.product(["mean", "scale"], (0.3, 0.6, 0.9))
        ]
    for design, n, seed in itertools.product(
        ["spiral2", "spiral3", "trap"], [300, 1000, 5000], seeds
    ):
        out += [job(design, n, seed, m) for m in ("residual", "linear", "cca")]
    variants = [
        {"features": 20},
        {"features": 50},
        {"bandwidth": 0.5},
        {"bandwidth": 2.0},
        {"ridge": 1e-4},
        {"ridge": 1e-2},
        {"ridge": 1e-1},
    ]
    for design, n, seed, variant in itertools.product(
        ["spiral3", "trap"], [300, 5000], seeds, variants
    ):
        out.append(job(design, n, seed, **variant))
    return out


KEYS = ["design", "c", "n", "seed", "method", "features", "bandwidth", "ridge"]

if __name__ == "__main__":
    done = set()
    if OUT.exists():
        done = {
            tuple(json.loads(line)[k] for k in KEYS)
            for line in OUT.read_text().splitlines()
        }
    if sys.argv[1] == "ace":
        todo = [
            job(d, n, s, "ace")
            for n, s, d in itertools.product(
                [300, 1000], range(5), ["spiral2", "spiral3", "trap"]
            )
        ]
        workers = 1
    else:
        todo, workers = jobs(), 4
    todo = [j for j in todo if tuple(j[k] for k in KEYS) not in done]
    print(f"{len(todo)} jobs", flush=True)
    with ProcessPoolExecutor(workers) as pool, OUT.open("a") as handle:
        for future in as_completed([pool.submit(run, j) for j in todo]):
            handle.write(json.dumps(future.result()) + "\n")
            handle.flush()
