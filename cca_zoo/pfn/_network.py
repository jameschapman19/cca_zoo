"""The prior-fitted network: an axial transformer over a table of two views."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_CLIP = 8.0


def standardise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centre and scale each column over rows (dim -2); returns ``(z, mean, std)``."""
    mean = x.mean(-2, keepdim=True)
    std = x.std(-2, keepdim=True).clamp_min(1e-8)
    return (x - mean) / std, mean, std


class _Attention(nn.Module):
    """Multi-head self-attention over the second-to-last dimension."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (
            a.view(b, t, self.heads, d // self.heads).transpose(1, 2)
            for a in self.qkv(x).chunk(3, dim=-1)
        )
        o = F.scaled_dot_product_attention(q, k, v)
        return self.out(o.transpose(1, 2).reshape(b, t, d))


class _Block(nn.Module):
    """Attention across features (within a row), across rows (within a column), MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.across_features = _Attention(dim, heads)
        self.across_rows = _Attention(dim, heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, n, f, d = h.shape
        x = self.norms[0](h).reshape(b * n, f, d)
        h = h + self.across_features(x).view(b, n, f, d)
        x = self.norms[1](h).transpose(1, 2).reshape(b * f, n, d)
        h = h + self.across_rows(x).view(b, f, n, d).transpose(1, 2)
        return h + self.mlp(self.norms[2](h))


class PFNCCANet(nn.Module):
    """Maps two standardised views to ``n_outputs`` directions per feature.

    Every cell of the table of rows by features is a token. Attention runs
    across the features of a row and across the rows of a column, so the
    network is invariant to row order and equivariant to the order of the
    features in each view, and takes any number of rows and features. A
    random identity vector per feature (as in TabPFN) lets features tell each
    other apart; a learned vector per view tells the views apart.

    Args:
        dim: Token width.
        heads: Attention heads.
        layers: Transformer blocks.
        n_outputs: Directions produced per view; the model's component limit.
    """

    def __init__(
        self, dim: int = 64, heads: int = 4, layers: int = 4, n_outputs: int = 5
    ) -> None:
        super().__init__()
        self.dim, self.heads, self.layers, self.n_outputs = (
            dim,
            heads,
            layers,
            n_outputs,
        )
        self.value = nn.Linear(1, dim)
        self.view = nn.Embedding(2, dim)
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, n_outputs)
        )

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Directions ``(Wx, Wy)`` for standardised views.

        Args:
            x: Standardised first view, shape (batch, rows, p).
            y: Standardised second view, shape (batch, rows, q).
            generator: Source of the random feature identities.

        Returns:
            ``Wx`` of shape (batch, p, n_outputs) and ``Wy`` (batch, q, n_outputs).
        """
        p = x.shape[-1]
        cells = torch.cat([x, y], dim=-1).clamp(-_CLIP, _CLIP)
        b, _, f = cells.shape
        ident = torch.randn(b, 1, f, self.dim, generator=generator) / self.dim**0.5
        which = (torch.arange(f) >= p).long()
        h = self.value(cells[..., None]) + ident + self.view(which)
        for block in self.blocks:
            h = block(h)
        w = self.head(self.norm(h.mean(dim=1)))
        return w[:, :p], w[:, p:]


def _inverse_sqrt(c: torch.Tensor, rel: float = 1e-6) -> torch.Tensor:
    """Symmetric inverse square root of PSD matrices, dropping null directions."""
    ev, vec = torch.linalg.eigh(c)
    keep = ev > rel * ev.amax(-1, keepdim=True)
    inv = torch.where(keep, ev.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev))
    return vec @ torch.diag_embed(inv) @ vec.transpose(-1, -2)


def canonical_rotation(
    x: torch.Tensor, y: torch.Tensor, wx: torch.Tensor, wy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CCA inside the span of the network's directions.

    Returns weights whose scores are ordered, uncorrelated within a view and
    unit-variance, together with the sample canonical correlations of the
    scores. ``x`` and ``y`` are centred (batch, rows, features).
    """
    zx, zy = x @ wx, y @ wy
    m = zx.shape[-2] - 1
    tx = _inverse_sqrt(zx.transpose(-1, -2) @ zx / m)
    ty = _inverse_sqrt(zy.transpose(-1, -2) @ zy / m)
    u, s, vh = torch.linalg.svd(tx @ (zx.transpose(-1, -2) @ zy / m) @ ty)
    return wx @ tx @ u, wy @ ty @ vh.transpose(-1, -2), s
