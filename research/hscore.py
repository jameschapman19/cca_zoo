"""The H-score (EY of the density ratio) at rank 2: which second component?

``L = -2 E[f . g] + tr(E[f f'] E[g g'])`` on centred scores, full batch, with
early stopping on validation rows. The data are nested.py's: the square of the
first association (0.81) outranks the second (0.5).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from nested import data, mlp
from torch import Tensor


def loss(f: Tensor, g: Tensor) -> Tensor:
    """The H-score loss of two score matrices."""
    f, g = f - f.mean(0), g - g.mean(0)
    n = len(f) - 1
    return -2 * (f * g).sum() / n + torch.trace((f.T @ f / n) @ (g.T @ g / n))


def canonical(f: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, ...]:
    """Means and weights of linear CCA between two score matrices."""
    mf, mg = f.mean(0), g.mean(0)
    Wf, Wg = (np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T for z in (f, g))
    C = Wf.T @ ((f - mf).T @ (g - mg) / (len(f) - 1)) @ Wg
    U, _, Vt = np.linalg.svd(C)
    return mf, mg, Wf @ U, Wg @ Vt.T


if __name__ == "__main__":
    torch.set_num_threads(2)
    corr = lambda p, q: abs(float(np.corrcoef(p, q)[0, 1]))  # noqa: E731
    for seed in range(5):
        torch.manual_seed(seed)
        (x, y), u = data(seed, 7000)
        fit, stop, test = slice(0, 4000), slice(4000, 5000), slice(5000, 7000)
        f, g = mlp(5, 2), mlp(5, 2)
        opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=3e-3)
        best, since, state = np.inf, 0, None
        for _ in range(5000):
            opt.zero_grad()
            loss(f(x[fit]), g(y[fit])).backward()
            opt.step()
            with torch.no_grad():
                value = loss(f(x[stop]), g(y[stop])).item()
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
            a, b = f(x).numpy(), g(y).numpy()
        mf, mg, Wf, Wg = canonical(a[fit], b[fit])
        A, B, z = (a[test] - mf) @ Wf, (b[test] - mg) @ Wg, u[test]
        print(
            f"seed {seed}: first {corr(A[:, 0], B[:, 0]):.2f}  "
            f"second {corr(A[:, 1], B[:, 1]):.2f}  "
            f"|corr| of second with u2 {corr(A[:, 1], z[:, 1]):.2f}, "
            f"with u1^2 {corr(A[:, 1], z[:, 0] ** 2):.2f}, loss {best:.3f}",
            flush=True,
        )
