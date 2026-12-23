"""EY on what the earlier scores cannot predict.

Component 1 is rank-1 EY. Component 2 is rank-1 EY on the residuals of f2 and g2
after least-squares projection on a basis of f1 and g1 (their own view), solved
inside the loss. A linear basis would give sequential CCA.

Predicted before running: finds u2 at kappa 0, 0.16 and 0.35; at 0.56 only as
often as the learnability control (1 seed in 5); on the subtype data recovers
both associations.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nested import mlp
from overlap import data
from sigreg import subtype
from torch import Tensor

OUT = Path(__file__).parent / "residual.jsonl"
CENTRES = torch.linspace(-3, 3, 20)


def basis(s: Tensor, mean: Tensor, sd: Tensor) -> Tensor:
    """Gaussian bumps and a line in the standardised earlier score."""
    z = ((s - mean) / sd).detach()
    bumps = torch.exp(-((z - CENTRES) ** 2) / (2 * 0.3**2))
    return torch.cat([torch.ones_like(z), z, bumps], 1)


def project(out: Tensor, fit: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Scores (first, residual of the second), and the projection used.

    ``out`` is a network's ``(n, 2)`` output. ``fit`` supplies the mean, scale
    and coefficients of another sample; without it they come from ``out``.
    """
    ref = out if fit is None else fit
    mean, sd = ref[:, :1].mean(0).detach(), ref[:, :1].std(0).detach()
    P = basis(ref[:, :1], mean, sd)
    gram = P.T @ P / len(P) + 1e-4 * torch.eye(P.shape[1])
    beta = torch.linalg.solve(gram, P.T @ ref[:, 1:] / len(P))
    second = out[:, 1:] - basis(out[:, :1], mean, sd) @ beta
    return out[:, :1] - mean, second - second.mean()


def loss(f: tuple[Tensor, Tensor], g: tuple[Tensor, Tensor]) -> Tensor:
    """The sum of one rank-1 EY loss per component."""
    total = 0.0
    for a, b in zip(f, g):
        total += -2 * (a * b).sum() / (len(a) - 1) + a.var() * b.var()
    return total


class Heads(torch.nn.Module):
    """One small network per component, so the second cannot move the first."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = torch.nn.ModuleList([mlp(5, 1), mlp(5, 1)])

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([h(x) for h in self.heads], 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    case = sys.argv[1]
    for seed in range(5):
        torch.manual_seed(seed)
        if case == "subtype":
            (x, y), u = subtype(seed, 7000)
        else:
            (x, y), u = data(seed, float(case), 7000)
        f, g = Heads(), Heads()
        opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=3e-3)
        best, since, state = np.inf, 0, None
        for _ in range(5000):
            rows = torch.randperm(4000)[:1024]
            opt.zero_grad()
            loss(project(f(x[rows])), project(g(y[rows]))).backward()
            opt.step()
            with torch.no_grad():
                value = loss(project(f(x[4000:5000])), project(g(y[4000:5000]))).item()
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
        match = np.abs(np.corrcoef(p.T, u[5000:].T)[:2, 2:])
        corr = [float(np.corrcoef(p[:, i], q[:, i])[0, 1]) for i in range(2)]
        with OUT.open("a") as handle:
            row = {"case": case, "seed": seed, "corr": corr, "match": match.tolist()}
            handle.write(json.dumps(row) + "\n")
        print(seed, np.round(corr, 2), np.round(match, 2).tolist(), flush=True)
