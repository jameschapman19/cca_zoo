"""Does the alignment price tax a real association that shares inputs?

``u1 = x1`` and ``u2 = x2 cos(a x1) + x3 sin(a x1)``, in both views. ``u2`` is
independent of ``u1`` for every ``a``, but its gradient has a component along
``x1`` of size ``a w``, with ``w`` standard normal, so
``kappa = E[a^2 w^2 / (1 + a^2 w^2)]``. Canonical correlations are 0.9 and 0.5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from hscore import canonical, train
from nested import mlp
from torch import Tensor

RHO = np.array([0.9, 0.5])
OUT = Path(__file__).parent / "overlap.jsonl"


def data(seed: int, a: float, n: int) -> tuple[list[Tensor], np.ndarray]:
    """Two views of five standard normal columns, and view 1's latents."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, 2))
    v = RHO * u + np.sqrt(1 - RHO**2) * rng.standard_normal((n, 2))
    views = []
    for latent in (u, v):
        first, second = latent.T
        other = rng.standard_normal(n)
        c, s = np.cos(a * first), np.sin(a * first)
        x = np.column_stack(
            [first, second * c - other * s, second * s + other * c,
             rng.standard_normal((n, 2))]
        )  # fmt: skip
        views.append(torch.tensor(x, dtype=torch.float32))
    return views, u


def kappa(a: float) -> float:
    """The mean squared alignment of the true gradients."""
    w2 = (a * np.random.default_rng(0).standard_normal(10**6)) ** 2
    return float(np.mean(w2 / (1 + w2)))


def supervised(x: Tensor, target: Tensor) -> float:
    """Held-out correlation of an MLP regressing the true ``u2``: is it learnable?"""
    net = mlp(x.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(1500):
        opt.zero_grad()
        ((net(x[:4000])[:, 0] - target[:4000]) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        pred = net(x[5000:])[:, 0].numpy()
    return float(np.corrcoef(pred, target[5000:].numpy())[0, 1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = float(sys.argv[1])
    for seed in range(5):
        for mode in ("0", "1", "free"):
            torch.manual_seed(seed)
            (x, y), u = data(seed, a, 7000)
            f, g = train(x, y, mode)
            with torch.no_grad():
                p, q = f(x).numpy(), g(y).numpy()
            mf, mg, Wf, Wg = canonical(p[:4000], q[:4000])
            A, B, z = (p[5000:] - mf) @ Wf, (q[5000:] - mg) @ Wg, u[5000:]
            corr = lambda s, t: abs(float(np.corrcoef(s, t)[0, 1]))  # noqa: E731
            row = {
                "a": a, "seed": seed, "mode": mode,
                "first": corr(A[:, 0], B[:, 0]), "second": corr(A[:, 1], B[:, 1]),
                "u2": corr(A[:, 1], z[:, 1]), "square": corr(A[:, 1], z[:, 0] ** 2),
            }  # fmt: skip
            if mode == "0":
                row["learnable"] = supervised(x, torch.tensor(u[:, 1]).float())
            with OUT.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
