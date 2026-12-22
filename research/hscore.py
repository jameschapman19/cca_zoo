"""The H-score (EY of the density ratio) at rank 2: which second component?

``L = -2 E[f . g] + tr(E[f f'] E[g g'])`` on centred scores, full batch, with
early stopping on validation rows. The data are nested.py's: the square of the
first association (0.81) outranks the second (0.5).
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import torch
from nested import data, mlp
from torch import Tensor, nn


def loss(f: Tensor, g: Tensor) -> Tensor:
    """The H-score loss of two score matrices."""
    f, g = f - f.mean(0), g - g.mean(0)
    n = len(f) - 1
    return -2 * (f * g).sum() / n + torch.trace((f.T @ f / n) @ (g.T @ g / n))


def gaussianise(v: Tensor) -> Tensor:
    """Each column's ranks mapped to standard normal quantiles."""
    ranks = v.argsort(0).argsort(0)
    return torch.special.ndtri((ranks + 0.5) / len(v))


def dependence(z: Tensor, x: Tensor, metric: Tensor, average: bool = True) -> Tensor:
    """``-log det`` of the correlation of the score gradients, averaged over rows.

    Zero when the gradients are orthogonal in ``metric``, and unbounded when one
    score is locally a function of the other.
    """
    J = torch.stack(
        [torch.autograd.grad(z[:, i].sum(), x, create_graph=True)[0] for i in range(2)],
        1,
    )
    G = J @ metric @ J.transpose(1, 2)
    d = torch.diagonal(G, dim1=1, dim2=2).sqrt()
    R = G / (d[:, :, None] * d[:, None, :])
    value = -torch.log(1 - R[:, 0, 1] ** 2 + 1e-4)
    return value.mean() if average else value


def balance(f: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
    """``(A, A^-T)`` making both views' score covariances the same diagonal.

    ``loss`` is unchanged by ``f -> A f, g -> A^-T g``, so scores must be
    priced in a basis the loss itself picks out, not the network's outputs.
    """
    Cf, Cg = torch.cov(f.T).detach(), torch.cov(g.T).detach()
    L = torch.linalg.cholesky(Cf)
    s2, U = torch.linalg.eigh(L.T @ Cg @ L)
    A = torch.diag(s2.clamp_min(1e-12) ** 0.25) @ U.T @ torch.linalg.inv(L)
    return A, torch.linalg.inv(A).T


def free_loss(
    f: Tensor, g: Tensor, zf: Tensor, x: Tensor, zg: Tensor, y: Tensor, metrics: list
) -> Tensor:
    """``loss`` with each off-diagonal ``V_ij^2`` priced by gradient alignment.

    ``V_ii V_jj E[cos^2(grad f_i, grad f_j)]`` equals ``V_ij^2`` for linear
    encoders, so nothing is added to the EY loss and there is no weight to set.
    ``zf`` and ``zg`` are the scores of the rows ``x`` and ``y``.
    """
    A, B = balance(f, g)
    f, g, zf, zg = f @ A.T, g @ B.T, zf @ A.T, zg @ B.T
    f, g = f - f.mean(0), g - g.mean(0)
    n = len(f) - 1
    reward = -2 * (f * g).sum() / n
    Vf, Vg = f.var(0), g.var(0)
    cf, cg = (
        1 - torch.exp(-dependence(z, v, m, average=False))
        for z, v, m in zip((zf, zg), (x, y), metrics)
    )
    cross = cf.mean() * Vf[0] * Vf[1] + cg.mean() * Vg[0] * Vg[1]
    return reward + (Vf * Vg).sum() + cross


def canonical(f: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, ...]:
    """Means and weights of linear CCA between two score matrices."""
    mf, mg = f.mean(0), g.mean(0)
    Wf, Wg = (np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T for z in (f, g))
    C = Wf.T @ ((f - mf).T @ (g - mg) / (len(f) - 1)) @ Wg
    U, _, Vt = np.linalg.svd(C)
    return mf, mg, Wf @ U, Wg @ Vt.T


def train(x: Tensor, y: Tensor, mode: str) -> tuple[nn.Module, nn.Module]:
    """Encoders fitted on rows 0-3999, stopped early on rows 4000-4999.

    ``mode`` is ``"free"`` for ``free_loss``, or the weight of the log-det penalty.
    """
    lam = 0.0 if mode == "free" else float(mode)
    fit, stop = slice(0, 4000), slice(4000, 5000)
    f, g = mlp(5, 2), mlp(5, 2)
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=3e-3)
    best, since, state = np.inf, 0, None
    for _ in range(5000):
        opt.zero_grad()
        if mode == "free":
            rows = torch.randperm(4000)[:512]
            bx, by = x[fit][rows].requires_grad_(), y[fit][rows].requires_grad_()
            metrics = [torch.cov(v[fit].T) for v in (x, y)]
            value = free_loss(f(x[fit]), g(y[fit]), f(bx), bx, g(by), by, metrics)
        else:
            value = loss(f(x[fit]), g(y[fit]))
        if lam:
            rows = torch.randperm(4000)[:512]
            for net, view in ((f, x), (g, y)):
                batch = view[rows].requires_grad_()
                metric = torch.cov(view[fit].T)
                value = value + lam * dependence(net(batch), batch, metric)
        value.backward()
        opt.step()
        if mode == "free":
            bx, by = (
                x[stop].clone().requires_grad_(),
                y[stop].clone().requires_grad_(),
            )
            metrics = [torch.cov(v[fit].T) for v in (x, y)]
            value = free_loss(f(bx), g(by), f(bx), bx, g(by), by, metrics).item()
        else:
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
    return f, g


if __name__ == "__main__":
    torch.set_num_threads(2)
    corr = lambda p, q: abs(float(np.corrcoef(p, q)[0, 1]))  # noqa: E731
    mode = sys.argv[1] if len(sys.argv) > 1 else "0"
    for seed in range(5):
        torch.manual_seed(seed)
        (x, y), u = data(seed, 7000)
        # Rank-Gaussian columns: the warps' heavy tails otherwise dominate training.
        x, y = (gaussianise(v) for v in (x, y))
        fit, test = slice(0, 4000), slice(5000, 7000)
        f, g = train(x, y, mode)
        with torch.no_grad():
            a, b = f(x).numpy(), g(y).numpy()
        mf, mg, Wf, Wg = canonical(a[fit], b[fit])
        A, B, z = (a[test] - mf) @ Wf, (b[test] - mg) @ Wg, u[test]
        print(
            f"seed {seed}: first {corr(A[:, 0], B[:, 0]):.2f}  "
            f"second {corr(A[:, 1], B[:, 1]):.2f}  "
            f"|corr| of second with u2 {corr(A[:, 1], z[:, 1]):.2f}, "
            f"with u1^2 {corr(A[:, 1], z[:, 0] ** 2):.2f}, ",
            flush=True,
        )
