"""The synthetic-task prior a CCA prior-fitted network is pretrained on.

Each task is a Gaussian (or scale-mixture-of-Gaussians) pair of views with a
known population covariance: shared latent factors, view-private factors,
diagonal or autoregressive noise, sparse or dense loadings and a random
rotation of the feature basis. Knowing the covariance lets the network be
trained on the *population* objective, not on a noisy held-out sample.
"""

from __future__ import annotations

import torch


def _log_uniform(
    shape: tuple[int, ...], low: float, high: float, g: torch.Generator
) -> torch.Tensor:
    """Log-uniform samples in ``[low, high]``."""
    u = torch.rand(shape, generator=g)
    return low * (high / low) ** u


def _loadings(
    batch: int, features: int, rank: torch.Tensor, max_rank: int, g: torch.Generator
) -> torch.Tensor:
    """Loadings (batch, features, max_rank), zero beyond each task's rank."""
    a = torch.randn(batch, features, max_rank, generator=g)
    keep = (
        torch.rand(batch, features, max_rank, generator=g)
        < torch.rand(batch, 1, 1, generator=g) * 0.8 + 0.2
    )
    scale = torch.exp(0.5 * torch.randn(batch, features, 1, generator=g))
    active = torch.arange(max_rank)[None, None, :] < rank[:, None, None]
    return a * keep * scale * active


def sample_covariance(
    batch: int, p: int, q: int, g: torch.Generator, max_rank: int = 4
) -> torch.Tensor:
    """Population covariances of ``batch`` tasks, shape (batch, p + q, p + q)."""
    f = p + q
    rank = torch.randint(1, min(max_rank, p, q) + 1, (batch,), generator=g)
    private = torch.randint(0, 4, (batch,), generator=g)
    # Columns: shared latents, then x-private, then y-private.
    shared_x = _loadings(batch, p, rank, max_rank, g)
    shared_y = _loadings(batch, q, rank, max_rank, g)
    # Per-component signal strength, so canonical correlations decay.
    strength = torch.rand(batch, 1, max_rank, generator=g) ** 1.5 * 2.0
    strength = strength.sort(-1, descending=True).values
    shared_x, shared_y = shared_x * strength, shared_y * strength
    priv_x = _loadings(batch, p, private, 3, g) * _log_uniform(
        (batch, 1, 1), 0.2, 3.0, g
    )
    priv_y = _loadings(batch, q, private, 3, g) * _log_uniform(
        (batch, 1, 1), 0.2, 3.0, g
    )
    g_all = torch.zeros(batch, f, max_rank + 6)
    g_all[:, :p, :max_rank] = shared_x
    g_all[:, p:, :max_rank] = shared_y
    g_all[:, :p, max_rank : max_rank + 3] = priv_x
    g_all[:, p:, max_rank + 3 :] = priv_y
    cov = g_all @ g_all.transpose(1, 2)
    # Noise: heteroscedastic diagonal, or autoregressive within each view.
    noise_scale = _log_uniform((batch, 1), 0.05, 3.0, g)
    diag = noise_scale * torch.exp(0.5 * torch.randn(batch, f, generator=g))
    noise = torch.diag_embed(diag)
    rho = torch.rand(batch, 1, 1, generator=g) * 0.9
    idx = torch.arange(f)
    dist = (idx[:, None] - idx[None, :]).abs()
    same_view = (idx[:, None] < p) == (idx[None, :] < p)
    ar = rho**dist * same_view
    use_ar = torch.rand(batch, 1, 1, generator=g) < 0.3
    noise = torch.where(use_ar, noise_scale[:, :, None] * ar, noise)
    cov = cov + noise
    # A random rotation of each view's feature basis, for half the tasks.
    rotation = torch.zeros(batch, f, f)
    for block, start in ((p, 0), (q, p)):
        qmat, _ = torch.linalg.qr(torch.randn(batch, block, block, generator=g))
        eye = torch.eye(block).expand(batch, block, block)
        rotate = torch.rand(batch, 1, 1, generator=g) < 0.5
        rotation[:, start : start + block, start : start + block] = torch.where(
            rotate, qmat, eye
        )
    return rotation @ cov @ rotation.transpose(1, 2)


def sample_data(cov: torch.Tensor, n: int, g: torch.Generator) -> torch.Tensor:
    """``n`` rows per task from the covariances, shape (batch, n, p + q).

    About a fifth of the tasks are heavy-tailed: each row is scaled by the
    square root of a unit-mean log-normal, which leaves the population
    covariance unchanged. Every task also gets a random mean offset.
    """
    batch, f, _ = cov.shape
    chol = torch.linalg.cholesky(cov + 1e-6 * torch.eye(f))
    z = torch.randn(batch, n, f, generator=g) @ chol.transpose(1, 2)
    sigma = torch.rand(batch, 1, 1, generator=g) * 1.0 + 0.3
    mix = torch.exp(
        0.5 * (sigma * torch.randn(batch, n, 1, generator=g) - sigma**2 / 2)
    )
    heavy = torch.rand(batch, 1, 1, generator=g) < 0.2
    z = torch.where(heavy, z * mix, z)
    sd = torch.diagonal(cov, dim1=1, dim2=2)[:, None].sqrt()
    return z + torch.randn(batch, 1, f, generator=g) * sd
