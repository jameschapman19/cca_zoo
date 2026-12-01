"""Pretraining on the synthetic prior, and the population objective."""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from cca_zoo.pfn._network import PFNCCANet, standardise
from cca_zoo.pfn._prior import sample_covariance, sample_data


def standardised_covariance(
    cov: torch.Tensor, x_std: torch.Tensor, y_std: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Population covariance blocks of the views after dividing by sample stds."""
    std = torch.cat([x_std, y_std], dim=-1).squeeze(-2)
    scaled = cov / (std[:, :, None] * std[:, None, :])
    p = x_std.shape[-1]
    return scaled[:, :p, :p], scaled[:, :p, p:], scaled[:, p:, p:]


def population_regret(
    wx: torch.Tensor,
    wy: torch.Tensor,
    sxx: torch.Tensor,
    sxy: torch.Tensor,
    syy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Excess Eckart-Young loss of ``(wx, wy)`` over the best rank-K pair, and a scale.

    With ``M`` the whitened cross-covariance, the loss
    ``-2 tr(Wx' Sxy Wy) + tr(Wx' Sxx Wx Wy' Syy Wy)`` is
    ``||M - a b'||^2 - ||M||^2`` for ``a = Sxx^{1/2} Wx``, ``b = Syy^{1/2} Wy``,
    minimised by the best rank-K approximation of ``M``.
    """
    k = wx.shape[-1]
    ax = wx.transpose(1, 2) @ sxx @ wx
    ay = wy.transpose(1, 2) @ syy @ wy
    loss = -2 * (wx.transpose(1, 2) @ sxy @ wy).diagonal(dim1=1, dim2=2).sum(-1)
    loss = loss + (ax * ay).sum((1, 2))
    ex, ux = torch.linalg.eigh(sxx)
    ey, uy = torch.linalg.eigh(syy)
    inv_x = ux @ torch.diag_embed(ex.clamp_min(1e-8).rsqrt()) @ ux.transpose(1, 2)
    inv_y = uy @ torch.diag_embed(ey.clamp_min(1e-8).rsqrt()) @ uy.transpose(1, 2)
    corr = torch.linalg.svdvals(inv_x @ sxy @ inv_y)
    best = -(corr[:, :k] ** 2).sum(-1)
    scale = (corr**2).sum(-1)
    return loss - best, scale


def draw_batch(
    batch: int, n: int, p: int, q: int, g: torch.Generator
) -> tuple[torch.Tensor, ...]:
    """Standardised views and their population covariance blocks."""
    cov = sample_covariance(batch, p, q, g)
    data = sample_data(cov, n, g)
    x, _, xs = standardise(data[..., :p])
    y, _, ys = standardise(data[..., p:])
    return (x, y, *standardised_covariance(cov, xs, ys))


def pretrain(
    net: PFNCCANet,
    steps: int = 2000,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    seed: int = 0,
    rows: tuple[int, int] = (16, 160),
    features: tuple[int, int] = (2, 10),
    log: Callable[[str], None] = print,
    log_every: int = 50,
) -> PFNCCANet:
    """Train ``net`` on the prior to minimise the relative population regret."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=learning_rate, total_steps=steps, pct_start=0.1
    )
    start, running = time.time(), 0.0
    for step in range(1, steps + 1):
        n = int(torch.randint(rows[0], rows[1] + 1, (1,), generator=g))
        p = int(torch.randint(features[0], features[1] + 1, (1,), generator=g))
        q = int(torch.randint(features[0], features[1] + 1, (1,), generator=g))
        x, y, sxx, sxy, syy = draw_batch(batch_size, n, p, q, g)
        wx, wy = net(x, y, g)
        regret, scale = population_regret(wx, wy, sxx, sxy, syy)
        loss = (regret / (scale + 0.1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % log_every == 0:
            log(
                f"step {step} loss {running / log_every:.4f} "
                f"({time.time() - start:.0f}s)"
            )
            running = 0.0
    return net


def save_checkpoint(net: PFNCCANet, path: str) -> None:
    """Write ``net``'s configuration and weights to ``path``."""
    config = {
        "dim": net.dim,
        "heads": net.heads,
        "layers": net.layers,
        "n_outputs": net.n_outputs,
    }
    torch.save({"config": config, "state": net.state_dict()}, path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Pretrain the CCA prior-fitted network."
    )
    parser.add_argument("output")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    trained = pretrain(PFNCCANet(), args.steps, args.batch_size, args.lr, args.seed)
    save_checkpoint(trained, args.output)
