"""Transformers that predict an outcome's interventional distribution.

``InterventionalPFN`` reads row by row: each row is one token. Its input is five
features per variable slot: value, intervention flag, observed flag, present flag
(the slot holds a variable in this task) and target flag (the variable a query asks
about; zero on context rows). A query row shows its do-value and, optionally, some
of its own other cells, so the model can also give in-row conditionals p(X_o |
do(X_c = v), X_S, context).

Every token attends to the context rows only, so context rows see each other and
query rows see the context but not each other. There is no positional encoding:
outputs are invariant to the order of the context rows.

``CellPFN`` reads cell by cell, as TabPFN does: each cell is a token, and layers
alternate attention among a row's cells with attention down each column. The same
weights serve every variable in any position, so it takes any number of variables
and its outputs also don't depend on their order.

The output is a bar distribution over the standardised outcome, as in TabPFN: K
bins whose borders are prior-sample quantiles, uniform density inside each inner
bin, and half-normal tails on the two outer bins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from prior import Task
from torch import Tensor, nn
from torch.nn.functional import gelu, log_softmax, scaled_dot_product_attention

FEATURES = 5  # value, intervened, observed, present, target
TAIL = 1 / (math.sqrt(2) * torch.erfinv(torch.tensor(0.5)).item())  # median -> scale


@dataclass(frozen=True)
class ModelConfig:
    """Transformer sizes."""

    # what one token is: "rows" (InterventionalPFN) or "cells" (CellPFN)
    tokens: str = "rows"
    max_vars: int = 5
    d_model: int = 256
    layers: int = 6
    heads: int = 8
    ff: int = 1024
    bins: int = 100


class BarDistribution(nn.Module):
    """TabPFN's Riemann distribution with half-normal tails on the outer bins."""

    def __init__(self, borders: Tensor) -> None:
        super().__init__()
        assert borders.dim() == 1, borders.shape
        assert bool((borders.diff() > 0).all()), "borders must increase"
        self.register_buffer("borders", borders.float())

    @property
    def bins(self) -> int:
        """Number of bins."""
        return self.borders.numel() - 1

    def log_prob(self, logits: Tensor, y: Tensor) -> Tensor:
        """Log density of y under the distributions given by logits (..., K)."""
        assert logits.shape[-1] == self.bins, (logits.shape, self.bins)
        assert logits.shape[:-1] == y.shape, (logits.shape, y.shape)
        borders = self.borders
        width = borders.diff()
        log_mass = log_softmax(logits.float(), -1)
        index = (torch.searchsorted(borders, y.contiguous(), right=True) - 1).clamp(
            0, self.bins - 1
        )
        inner = log_mass.gather(-1, index[..., None])[..., 0] - width[index].log()
        # Outer bins: a half-normal running outwards from the inner border, whose
        # median is the bin's width, carrying that bin's mass.
        left_scale, right_scale = width[0] * TAIL, width[-1] * TAIL
        left = log_mass[..., 0] + _half_normal(borders[1] - y, left_scale)
        right = log_mass[..., -1] + _half_normal(y - borders[-2], right_scale)
        out = torch.where(y < borders[1], left, inner)
        return torch.where(y >= borders[-2], right, out)

    def moments(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and sd of the distributions given by logits (..., K)."""
        assert logits.shape[-1] == self.bins, (logits.shape, self.bins)
        probs = torch.softmax(logits.float(), -1)
        low, high = self.borders[:-1], self.borders[1:]
        mean = (low + high) / 2
        second = (low**2 + low * high + high**2) / 3
        # Outer bins: half-normals of scale s running out from the inner borders.
        root = math.sqrt(2 / math.pi)
        for k, edge, sign in ((0, self.borders[1], -1), (-1, self.borders[-2], 1)):
            scale = (high[k] - low[k]) * TAIL
            mean[k] = edge + sign * scale * root
            second[k] = edge**2 + 2 * sign * edge * scale * root + scale**2
        first = (probs * mean).sum(-1)
        variance = (probs * second).sum(-1) - first**2
        return first, variance.clamp(min=0).sqrt()

    def cdf(self, logits: Tensor, y: Tensor) -> Tensor:
        """P(Y <= y) under the distributions given by logits (..., K)."""
        assert logits.shape[-1] == self.bins, (logits.shape, self.bins)
        assert logits.shape[:-1] == y.shape, (logits.shape, y.shape)
        borders, width = self.borders, self.borders.diff()
        mass = torch.softmax(logits.float(), -1)
        below = torch.cumsum(mass, -1) - mass
        index = (torch.searchsorted(borders, y.contiguous(), right=True) - 1).clamp(
            0, self.bins - 1
        )
        share = ((y - borders[index]) / width[index]).clamp(0, 1)
        inner = below.gather(-1, index[..., None])[..., 0]
        inner = inner + mass.gather(-1, index[..., None])[..., 0] * share
        # A half-normal of scale s is beyond distance d with probability
        # erfc(d / (s sqrt 2)).
        root = math.sqrt(2)
        left_d = (borders[1] - y).clamp(min=0) / (width[0] * TAIL * root)
        right_d = (y - borders[-2]).clamp(min=0) / (width[-1] * TAIL * root)
        left = mass[..., 0] * torch.erfc(left_d)
        right = 1 - mass[..., -1] * torch.erfc(right_d)
        out = torch.where(y < borders[1], left, inner)
        return torch.where(y >= borders[-2], right, out)

    def entropy(self, logits: Tensor) -> Tensor:
        """Differential entropy of the distributions given by logits (..., K).

        An inner bin of mass p and width w adds -p log(p / w); an outer bin adds
        -p log p plus p times its half-normal's entropy, 0.5 log(pi e s^2 / 2).
        """
        assert logits.shape[-1] == self.bins, (logits.shape, self.bins)
        log_mass = log_softmax(logits.float(), -1)
        width = self.borders.diff()
        constant = width.log()
        for k in (0, -1):
            scale = width[k] * TAIL
            constant[k] = 0.5 * torch.log(math.pi * math.e * scale**2 / 2)
        return (log_mass.exp() * (constant - log_mass)).sum(-1)

    def sample(self, logits: Tensor, generator: torch.Generator) -> Tensor:
        """One draw per distribution in logits (..., K), matching ``log_prob``."""
        probs = torch.softmax(logits.float(), -1)
        flat = probs.reshape(-1, self.bins)
        index = torch.multinomial(flat, 1, generator=generator)[:, 0]
        index = index.view(probs.shape[:-1])
        borders, width = self.borders, self.borders.diff()
        device = logits.device
        unit = torch.rand(index.shape, generator=generator, device=device)
        normal = torch.randn(index.shape, generator=generator, device=device).abs()
        inner = borders[index] + unit * width[index]
        left = borders[1] - normal * width[0] * TAIL
        right = borders[-2] + normal * width[-1] * TAIL
        out = torch.where(index == 0, left, inner)
        return torch.where(index == self.bins - 1, right, out)


def _half_normal(distance: Tensor, scale: Tensor) -> Tensor:
    """Log density of a half-normal at distance >= 0 (clamped for the unused side)."""
    z = distance.clamp(min=0) / scale
    return math.log(2) - 0.5 * math.log(2 * math.pi) - scale.log() - 0.5 * z**2


class Attention(nn.Module):
    """Pre-norm self-attention, returned without the residual."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.heads = config.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: Tensor, keys: int, mask: Tensor | None = None) -> Tensor:
        """x: (b, t, d); every token attends to the first ``keys`` tokens."""
        b, t, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, h, d // h).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = k[:, :, :keys], v[:, :, :keys]
        attended = scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(attended.transpose(1, 2).reshape(b, t, d))


class CellBlock(nn.Module):
    """Attention among each row's cells, then down each column, then an MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.across, self.down_column = Attention(config), Attention(config)
        self.norm = nn.LayerNorm(d)
        self.up, self.down = nn.Linear(d, config.ff), nn.Linear(config.ff, d)

    def forward(self, x: Tensor, context: int, present: Tensor) -> Tensor:
        """x: (b, m, D, d), context rows first; present: (b, D) bool."""
        b, m, D, d = x.shape
        mask = present[:, None].expand(b, m, D).reshape(b * m, 1, 1, D)
        x = x + self.across(x.reshape(b * m, D, d), D, mask).view(b, m, D, d)
        columns = x.transpose(1, 2).reshape(b * D, m, d)
        columns = self.down_column(columns, context).view(b, D, m, d)
        x = x + columns.transpose(1, 2)
        return x + self.down(gelu(self.up(self.norm(x))))


class Block(nn.Module):
    """Pre-norm transformer block where every token attends to the context rows."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.heads = config.heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, config.ff), nn.Linear(config.ff, d)

    def forward(self, x: Tensor, context: int) -> Tensor:
        """x: (b, n + q, d); the first ``context`` tokens are the context rows."""
        b, t, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, h, d // h).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = k[:, :, :context], v[:, :, :context]
        attended = scaled_dot_product_attention(q, k, v)
        x = x + self.out(attended.transpose(1, 2).reshape(b, t, d))
        return x + self.down(gelu(self.up(self.norm2(x))))


class InterventionalPFN(nn.Module):
    """Predicts p(outcome | do(cause = v), context) as a bar distribution."""

    def __init__(self, config: ModelConfig, borders: Tensor) -> None:
        super().__init__()
        assert borders.numel() == config.bins + 1, (borders.shape, config.bins)
        self.config = config
        d = config.d_model
        self.embed = nn.Sequential(
            nn.Linear(FEATURES * config.max_vars, d), nn.GELU(), nn.Linear(d, d)
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, config.bins)
        self.bar = BarDistribution(borders)

    def forward(self, task: Task) -> Tensor:
        """(b, q, bins) logits of each query's outcome distribution."""
        context, queries = _context_and_queries(task)
        n = context.shape[1]
        x = self.embed(torch.cat([context, queries], 1))
        for block in self.blocks:
            x = block(x, n)
        with torch.autocast(x.device.type, enabled=False):
            return self.head(self.norm(x[:, n:].float()))

    def log_prob(self, task: Task) -> Tensor:
        """(b, q, s) log density of each query's true samples, standardised units."""
        logits = self(task)[:, :, None]
        expanded = logits.expand(*task.query_samples.shape, self.config.bins)
        return self.bar.log_prob(expanded, task.query_samples)


class CellPFN(InterventionalPFN):
    """The same predictor with a token per cell, read out at the target's cell."""

    def __init__(self, config: ModelConfig, borders: Tensor) -> None:
        nn.Module.__init__(self)
        assert borders.numel() == config.bins + 1, (borders.shape, config.bins)
        self.config = config
        d = config.d_model
        self.embed = nn.Sequential(nn.Linear(FEATURES, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(CellBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, config.bins)
        self.bar = BarDistribution(borders)

    def forward(self, task: Task) -> Tensor:
        """(b, q, bins) logits of each query's outcome distribution."""
        b, n, D = task.values.shape
        q = task.query_target.shape[1]
        x = self.embed(torch.cat(_context_and_queries(task), 1).view(b, n + q, D, -1))
        for block in self.blocks:
            x = block(x, n, task.present)
        index = task.query_target[:, :, None, None].expand(b, q, 1, x.shape[-1])
        target = x[:, n:].gather(2, index)[:, :, 0]
        with torch.autocast(x.device.type, enabled=False):
            return self.head(self.norm(target.float()))


def build_model(config: ModelConfig, borders: Tensor) -> InterventionalPFN:
    """The network that ``config.tokens`` names."""
    return {"rows": InterventionalPFN, "cells": CellPFN}[config.tokens](config, borders)


def _context_and_queries(task: Task) -> tuple[Tensor, Tensor]:
    """Row features of the context (b, n, D * FEATURES) and queries (b, q, ...)."""
    context = rows(task.values, task.intervened, task.observed, task.present)
    target = nn.functional.one_hot(task.query_target, task.present.shape[1]).bool()
    queries = rows(
        task.query_values,
        task.query_intervened,
        task.query_observed,
        task.present,
        target,
    )
    return context, queries


def rows(
    values: Tensor,
    intervened: Tensor,
    observed: Tensor,
    present: Tensor,
    target: Tensor | None = None,
) -> Tensor:
    """(b, m, D * FEATURES) row features from per-slot tensors (b, m, D)."""
    b, m, D = values.shape
    assert intervened.shape == observed.shape == (b, m, D), (intervened.shape, b, m, D)
    assert present.shape == (b, D), present.shape
    target = torch.zeros_like(intervened) if target is None else target
    assert target.shape == (b, m, D), target.shape
    flags = [intervened, observed, present[:, None].expand(b, m, D), target]
    flags = [f.to(values.dtype) for f in flags]
    features = torch.stack([values * observed, *flags], -1)
    return features.view(b, m, D * FEATURES)


def prior_borders(sample: Tensor, bins: int) -> Tensor:
    """Bin borders at evenly spaced quantiles of standardised outcome samples."""
    levels = torch.linspace(0, 1, bins + 1, dtype=torch.float64)
    return torch.quantile(sample.double().flatten(), levels).float()
