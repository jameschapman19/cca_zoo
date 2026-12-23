"""LeJEPA (alignment plus SIGReg) against plain EY, on two tests.

``overlap``: two independent Gaussian associations whose gradients align by
kappa (overlap.py). ``subtype``: the stronger association is a two-group label
(correlation 0.9) beside a Gaussian one (0.5).

Predicted before running: LeJEPA finds the second association at every kappa,
since the true scores are jointly Gaussian; on subtype it loses part of the
label, which no Gaussian score can carry, and EY does not.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hscore import canonical, train
from nested import mlp
from overlap import data
from torch import Tensor, nn

from cca_zoo.deep._lejepa import _sigreg

OUT = Path(__file__).parent / "sigreg.jsonl"


def subtype(seed: int, n: int) -> tuple[list[Tensor], np.ndarray]:
    """A shared two-group label and a shared Gaussian variable, in noise."""
    rng = np.random.default_rng(seed)
    label = rng.choice([-1.0, 1.0], n)
    other = label * np.where(rng.random(n) < 0.05, -1.0, 1.0)
    z = rng.standard_normal(n)
    w = 0.5 * z + np.sqrt(0.75) * rng.standard_normal(n)
    views = [
        np.column_stack([first, second, rng.standard_normal((n, 3))])
        for first, second in ((label, z), (other, w))
    ]
    views = [torch.tensor(v, dtype=torch.float32) for v in views]
    return views, np.column_stack([label, z])


def lejepa(x: Tensor, y: Tensor, lam: float) -> tuple[nn.Module, nn.Module]:
    """``cca_zoo.deep.LeJEPA``'s loss on minibatches, stopped on rows 4000-4999."""
    f, g = mlp(5, 2), mlp(5, 2)
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=3e-3)

    def objective(rows: slice | Tensor, seed: int) -> Tensor:
        z = torch.stack([f(x[rows]), g(y[rows])])
        sim = (z.mean(0) - z).square().mean()
        penalty = (
            _sigreg(z[0], seed, 256, 17, 5.0) + _sigreg(z[1], seed, 256, 17, 5.0)
        ) / 2
        return (1 - lam) * sim + lam * penalty

    best, since, state = np.inf, 0, None
    for step in range(6000):
        opt.zero_grad()
        objective(torch.randperm(4000)[:512], step).backward()
        opt.step()
        if step % 10 == 0:
            with torch.no_grad():
                value = objective(slice(4000, 5000), 0).item()
            if value < best - 1e-4:
                best, since = value, 0
                state = copy.deepcopy((f.state_dict(), g.state_dict()))
            else:
                since += 1
            if since == 100:
                break
    f.load_state_dict(state[0])
    g.load_state_dict(state[1])
    return f, g


if __name__ == "__main__":
    torch.set_num_threads(1)
    case = sys.argv[1]
    modes = ["lejepa 0.05", "lejepa 0.5"] + (["ey"] if case == "subtype" else [])
    for seed in range(5):
        for mode in modes:
            torch.manual_seed(seed)
            if case == "subtype":
                (x, y), u = subtype(seed, 7000)
            else:
                (x, y), u = data(seed, float(case), 7000)
            if mode == "ey":
                f, g = train(x, y, "0")
            else:
                f, g = lejepa(x, y, float(mode.split()[1]))
            with torch.no_grad():
                p, q = f(x).numpy(), g(y).numpy()
            mf, mg, Wf, Wg = canonical(p[:4000], q[:4000])
            A, B, truth = (p[5000:] - mf) @ Wf, (q[5000:] - mg) @ Wg, u[5000:]
            # |correlation| of each held-out component with each latent.
            match = np.abs(np.corrcoef(A.T, truth.T)[:2, 2:])
            corr = [float(np.corrcoef(A[:, i], B[:, i])[0, 1]) for i in range(2)]
            with OUT.open("a") as handle:
                row = {"case": case, "seed": seed, "mode": mode, "corr": corr,
                       "match": match.tolist()}  # fmt: skip
                handle.write(json.dumps(row) + "\n")
