"""The masked-head baseline: a histogram for each hidden cell of a held-out row.

The CCAPFN body reads the context once and keeps each layer's keys and values.
A held-out row then goes through every layer with some cells hidden behind the
body's masked token, its cells attending to the whole row and to the context
rows. For each hidden cell the head gives a histogram over the cell's
context-standardised value: BINS equal bins on [-EDGE, EDGE] and a half-normal
tail either side, each with its own scale.

Training hides a random number of each row's cells, chosen at random, and
scores every hidden cell. A question about several cells chains one pass per
cell in an order drawn from a seed, so two seeds answer the same question twice
and nothing makes the answers agree: their gap is the baseline's
inconsistency. ``forward`` returns an object with the joint head's
``log_prob`` and ``conditional``, so the same evaluation scores both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from model import CCAPFN, KeysValues, _standard, warm_start
from torch import nn

BINS, EDGE = 128, 4.0
WIDTH = 2 * EDGE / BINS


def _half_normal(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Log density at t >= 0 of a half-normal with this scale."""
    return 0.5 * math.log(2 / math.pi) - scale.log() - 0.5 * (t / scale) ** 2


class MaskedHead(nn.Module):
    """Log density of a cell's standardised value z from its final token."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, BINS + 4)
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Tokens h (..., d) and values z (...) to log p(z) (...)."""
        out = self.out(h).float()
        mass = out[..., : BINS + 2].log_softmax(-1)  # left tail, bins, right tail
        scale = F.softplus(out[..., BINS + 2 :]) + 0.05
        index = ((z + EDGE) / WIDTH).floor().clamp(0, BINS - 1).long()
        inside = mass[..., 1:-1].gather(-1, index[..., None])[..., 0] - math.log(WIDTH)
        left = mass[..., 0] + _half_normal((-EDGE - z).clamp_min(0), scale[..., 0])
        right = mass[..., -1] + _half_normal((z - EDGE).clamp_min(0), scale[..., 1])
        return torch.where(z < -EDGE, left, torch.where(z > EDGE, right, inside))


@dataclass
class Chained:
    """A batch of contexts run through the body, ready for any question."""

    model: MaskedPFN
    mean: torch.Tensor  # (b, c) context means and spreads
    std: torch.Tensor
    ids: torch.Tensor  # (b, c, d) the view and column embeddings drawn
    columns: torch.Tensor  # (b, c)
    rows: torch.Tensor  # (b, n) context rows that exist
    keys: list[KeysValues]  # per layer, over the context rows

    def cells(self, x: torch.Tensor, shown: torch.Tensor) -> torch.Tensor:
        """Log p (b, m, c) of every cell of rows x given their ``shown`` cells."""
        body = self.model.body
        values = body.value(_standard(x, self.mean, self.std)[..., None]).float()
        h = torch.where(shown[..., None], values, body.masked) + self.ids[:, None]
        for layer, kv in zip(body.layers, self.keys, strict=True):
            h = layer.held_out(h, 1, self.columns, self.rows, kv)
        z = (x.float() - self.mean[:, None]) / self.std[:, None]
        return self.model.head(body.norm(h), z) - self.std.log()[:, None]

    def loss(self, x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        """Mean negative log p per hidden cell, hiding a random subset per row."""
        b, m, c = x.shape
        exist = self.columns[:, None].expand(b, m, c)
        count = exist.sum(-1)
        k = (torch.rand(b, m, generator=g).to(x.device) * count).floor() + 1
        key = torch.where(exist, torch.rand(b, m, c, generator=g).to(x.device), 2.0)
        hidden = key.argsort(-1).argsort(-1) < k[..., None]
        logp = self.cells(x, exist & ~hidden)
        return -(logp * hidden).sum() / hidden.sum()

    def conditional(
        self, x: torch.Tensor, hidden: torch.Tensor, seed: int = 0
    ) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells given the rest, chained.

        One pass per hidden cell, in an order drawn from ``seed`` for each task.
        """
        b, m, c = x.shape
        hidden = hidden.expand(b, m, c) & self.columns[:, None]
        g = torch.Generator().manual_seed(seed)
        key = torch.rand(b, 1, c, generator=g).to(x.device)
        order = torch.where(hidden, key, 2.0).argsort(-1)
        shown = self.columns[:, None] & ~hidden
        total = torch.zeros(b, m, device=x.device)
        for step in range(int(hidden.sum(-1).max())):
            column = order[..., step, None]
            active = hidden.gather(-1, column)[..., 0]
            logp = self.cells(x, shown).gather(-1, column)[..., 0]
            total = total + torch.where(active, logp, 0.0)
            shown = shown | (F.one_hot(column[..., 0], c).bool() & active[..., None])
        return total

    def log_prob(self, x: torch.Tensor, seed: int = 0) -> torch.Tensor:
        """Log p (b, m) of whole rows, chained over every cell."""
        return self.conditional(x, self.columns[:, None], seed)


class MaskedPFN(nn.Module):
    """A CCAPFN body with the masked head in place of its CCA heads."""

    def __init__(
        self,
        d: int = 128,
        layers: int = 12,
        heads: int = 4,
        warm_from: Path | None = None,
    ) -> None:
        super().__init__()
        self.body = CCAPFN(d, layers, heads)
        if warm_from is not None:
            warm_start(self.body, warm_from)
        self.body.score = self.body.spectrum = self.body.members = None
        self.head = MaskedHead(d)

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> Chained:
        """The context run through the body, ready for held-out rows."""
        _, mean, std, ids, rows, keys = self.body.encode(
            context, observed, columns, views
        )
        return Chained(self, mean, std, ids, columns, rows, keys)

    def load_body(self, checkpoint: Path) -> None:
        """Load a masked checkpoint whole, or a joint checkpoint's body alone."""
        state = torch.load(checkpoint, map_location="cpu")["model"]
        if state.keys() == self.state_dict().keys():
            self.load_state_dict(state)
            return
        self.body.load_state_dict(
            {
                k.removeprefix("body."): v
                for k, v in state.items()
                if k.startswith("body.")
            }
        )

    def fresh_parameters(self) -> list[nn.Parameter]:
        """The head's parameters, which a warm start leaves untrained."""
        return list(self.head.parameters())
