"""residual.py for k components, with a joint basis of the earlier scores.

Gaussian pairs with correlations 0.9, 0.8, 0.5 (and a two-component subtype
case). The product u1 u2 correlates 0.72, above the third association's 0.5.

Predicted before running: the three components are u1, u2, u3 in that order,
none of them the product or a square; plain sequential (linear) deflation would
take He2(u1) second.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nested import mlp
from sigreg import subtype
from torch import Tensor, nn

OUT = Path(__file__).parent / "residual_k.jsonl"
RHO = np.array([0.9, 0.8, 0.5])
# Random Fourier features of up to three earlier scores, bandwidth 1.
_rng = torch.Generator().manual_seed(0)
FREQS = torch.randn(3, 200, generator=_rng)
PHASES = 2 * torch.pi * torch.rand(200, generator=_rng)
LINEAR = False


def trap(seed: int, n: int) -> tuple[list[Tensor], np.ndarray]:
    """Two views of three warped latents and two noise columns."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, 3))
    v = RHO * u + np.sqrt(1 - RHO**2) * rng.standard_normal((n, 3))
    views = []
    for latent in (u, v):
        warped = np.column_stack(
            [np.exp(latent[:, 0]), latent[:, 1] ** 3, np.tanh(latent[:, 2]),
             rng.standard_normal((n, 2))]
        )  # fmt: skip
        ranks = warped.argsort(0).argsort(0)
        ranked = torch.distributions.Normal(0.0, 1.0).icdf(
            torch.tensor((ranks + 0.5) / n, dtype=torch.float64)
        )
        views.append(ranked.float())
    return views, u


def basis(s: Tensor) -> Tensor:
    """A constant, the standardised earlier scores and random features of them."""
    features = torch.cos(s @ FREQS[: s.shape[1]] + PHASES)
    if LINEAR:  # the control: sequential CCA, removing linear functions only
        features = features[:, :0]
    return torch.cat([torch.ones(len(s), 1), s, features], 1)


def project(out: Tensor, fit: Tensor) -> list[Tensor]:
    """Each score's residual on the earlier ones, coefficients from ``fit``."""
    mean, sd = fit.mean(0).detach(), fit.std(0).detach()
    scores = []
    for k in range(out.shape[1]):
        if k == 0:
            scores.append(out[:, :1] - fit[:, :1].mean(0))
            continue
        P = basis(((fit[:, :k] - mean[:k]) / sd[:k]).detach())
        gram = P.T @ P / len(P) + 1e-3 * torch.eye(P.shape[1])
        beta = torch.linalg.solve(gram, P.T @ fit[:, k : k + 1] / len(P))
        here = basis(((out[:, :k] - mean[:k]) / sd[:k]).detach())
        residual = out[:, k : k + 1] - here @ beta
        scores.append(residual - (fit[:, k : k + 1] - P @ beta).mean())
    return scores


def loss(f: list[Tensor], g: list[Tensor]) -> Tensor:
    """The sum of one rank-1 EY loss per component."""
    total = 0.0
    for a, b in zip(f, g):
        total += -2 * (a * b).sum() / (len(a) - 1) + a.var() * b.var()
    return total


class Heads(nn.Module):
    """One small network per component, so a later one cannot move an earlier."""

    def __init__(self, width: int, k: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([mlp(width, 1) for _ in range(k)])

    def forward(self, x: Tensor) -> Tensor:
        """The ``(n, k)`` scores."""
        return torch.cat([h(x) for h in self.heads], 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed, case = int(sys.argv[1]), sys.argv[2]
    LINEAR = sys.argv[3:] == ["linear"]
    torch.manual_seed(seed)
    (x, y), u = (trap if case == "trap" else subtype)(seed, 7000)
    k = u.shape[1]
    f, g = Heads(x.shape[1], k), Heads(y.shape[1], k)
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=3e-3)
    best, since, state = np.inf, 0, None
    for _ in range(5000):
        rows = torch.randperm(4000)[:1024]
        opt.zero_grad()
        a, b = f(x[rows]), g(y[rows])
        loss(project(a, a), project(b, b)).backward()
        opt.step()
        with torch.no_grad():
            a, b = f(x[4000:5000]), g(y[4000:5000])
            value = loss(project(a, a), project(b, b)).item()
        if value < best - 1e-4:
            best, since = value, 0
            state = copy.deepcopy((f.state_dict(), g.state_dict()))
        else:
            since += 1
        if since == 300:
            break
    f.load_state_dict(state[0])
    g.load_state_dict(state[1])
    with torch.no_grad():
        p = torch.cat(project(f(x[5000:]), f(x[:4000])), 1).numpy()
        q = torch.cat(project(g(y[5000:]), g(y[:4000])), 1).numpy()
    match = np.abs(np.corrcoef(p.T, u[5000:].T)[:k, k:])
    product = np.abs(
        [np.corrcoef(p[:, i], u[5000:, 0] * u[5000:, 1])[0, 1] for i in range(k)]
    )
    corr = [float(np.corrcoef(p[:, i], q[:, i])[0, 1]) for i in range(k)]
    with OUT.open("a") as handle:
        row = {"case": case, "seed": seed, "linear": LINEAR, "corr": corr, "match": match.tolist(),
               "product": product.tolist()}  # fmt: skip
        handle.write(json.dumps(row) + "\n")
    print(case, seed, np.round(corr, 2), "diag", np.round(np.diag(match), 2),
          "product", np.round(product, 2), flush=True)  # fmt: skip
