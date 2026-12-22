"""Does a flexible critic on the first component stop its square being the second?

Gaussian pairs with correlations 0.9 and 0.5 under monotone warps: the square
of the first correlates at 0.81. ``plain`` fits a rank-2 critic ``f . g``;
``nested`` fits ``T(f1, g1) (1 + f2 g2)``, with ``T`` a network on the first
component's scores.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

RHO = np.array([0.9, 0.5])
STEPS, BATCH = 1200, 256


def data(seed: int, n: int) -> tuple[list[Tensor], np.ndarray]:
    """Two warped Gaussian pairs beside three noise columns, and the latents."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, 2))
    v = RHO * u + np.sqrt(1 - RHO**2) * rng.standard_normal((n, 2))
    views = [
        np.column_stack([np.exp(u), rng.standard_normal((n, 3))]),
        np.column_stack([v**3, rng.standard_normal((n, 3))]),
    ]
    views = [(x - x.mean(0)) / x.std(0) for x in views]
    return [torch.tensor(x, dtype=torch.float32) for x in views], u


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    """Two hidden layers of 64."""
    return nn.Sequential(
        nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, outputs),
    )  # fmt: skip


def ratio_loss(critic: Callable, x: Tensor, y: Tensor) -> Tensor:
    """``-2 E_joint[r] + E_independent[r^2]``, the second over all batch pairs."""
    r = critic(x, y)
    off = ~torch.eye(len(r), dtype=torch.bool)
    return -2 * r.diagonal().mean() + (r[off] ** 2).mean()


def train(modules: list[nn.Module], critic: Callable, views: list[Tensor]) -> None:
    """Minimise the ratio loss over minibatches."""
    params = [p for m in modules for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        rows = torch.randperm(len(views[0]))[:BATCH]
        opt.zero_grad()
        ratio_loss(critic, views[0][rows], views[1][rows]).backward()
        opt.step()
        schedule.step()


def encoder(outputs: int) -> nn.Sequential:
    """An MLP with standardised outputs."""
    return nn.Sequential(mlp(5, outputs), nn.BatchNorm1d(outputs, affine=False))


def plain(views: list[Tensor]) -> list[nn.Module]:
    """Encoders of the rank-2 critic ``1 + f . g``."""
    f, g = encoder(2), encoder(2)
    scale = nn.Linear(2, 1, bias=False)
    nn.init.constant_(scale.weight, 0.3)

    def critic(x: Tensor, y: Tensor) -> Tensor:
        return 1 + (f(x) * scale.weight) @ g(y).T

    train([f, g, scale], critic, views)
    return [f.eval(), g.eval()]


class Critic(nn.Module):
    """``T(a, b)`` on every pair of a batch of first scores."""

    def __init__(self) -> None:
        super().__init__()
        self.net = mlp(2, 1)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        """``T`` at every pair of ``a`` and ``b``."""
        n = len(a)
        pairs = torch.stack([a.expand(n, n), b.T.expand(n, n)], -1)
        return self.net(pairs)[..., 0]


def nested(views: list[Tensor]) -> list[list[nn.Module]]:
    """The first pair, then a second that pays only for what ``T`` cannot."""
    f1, g1 = plain_one(views)
    T = Critic()
    with torch.no_grad():
        a, b = f1(views[0]), g1(views[1])
    train([T], T, [a, b])
    f2, g2 = encoder(1), encoder(1)
    scale = nn.Parameter(torch.tensor(0.3))
    holder = nn.ParameterList([scale])

    def critic(x: Tensor, y: Tensor) -> Tensor:
        with torch.no_grad():
            base = T(f1(x), g1(y))
        return base * (1 + scale * f2(x) @ g2(y).T)

    train([f2, g2, holder], critic, views)
    return [[f1, f2.eval()], [g1, g2.eval()]]


def plain_one(views: list[Tensor]) -> list[nn.Module]:
    """Encoders of the rank-1 critic."""
    f, g = encoder(1), encoder(1)
    scale = nn.Linear(1, 1, bias=False)
    nn.init.constant_(scale.weight, 0.3)

    def critic(x: Tensor, y: Tensor) -> Tensor:
        return 1 + (f(x) * scale.weight) @ g(y).T

    train([f, g, scale], critic, views)
    return [f.eval(), g.eval()]


def report(name: str, seed: int, a: np.ndarray, b: np.ndarray, u: np.ndarray) -> None:
    """Held-out correlation of the second pair and what its score is."""
    corr = lambda p, q: abs(float(np.corrcoef(p, q)[0, 1]))  # noqa: E731
    print(
        f"{name:7s} seed {seed}: first {corr(a[:, 0], b[:, 0]):.2f}  "
        f"second {corr(a[:, 1], b[:, 1]):.2f}  "
        f"|corr| with u2 {corr(a[:, 1], u[:, 1]):.2f}, "
        f"with u1^2 {corr(a[:, 1], u[:, 0] ** 2):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in range(5):
        torch.manual_seed(seed)
        views, u = data(seed, 6000)
        fit, test = [v[:4000] for v in views], [v[4000:] for v in views]
        f, g = plain(fit)
        with torch.no_grad():
            a, b = f(fit[0]).numpy(), g(fit[1]).numpy()
            A, B = f(test[0]).numpy(), g(test[1]).numpy()
        # Order the rank-2 subspace by CCA on the training scores.
        wa, wb = (np.linalg.cholesky(np.linalg.inv(np.cov(z.T))) for z in (a, b))
        U, _, Vt = np.linalg.svd(np.cov((a @ wa).T, (b @ wb).T)[:2, 2:])
        report("plain", seed, A @ wa @ U, B @ wb @ Vt.T, u[4000:])
        fs, gs = nested(fit)
        with torch.no_grad():
            A = torch.cat([m(test[0]) for m in fs], 1).numpy()
            B = torch.cat([m(test[1]) for m in gs], 1).numpy()
        report("nested", seed, A, B, u[4000:])
