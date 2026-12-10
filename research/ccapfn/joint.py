"""A consistent joint head: one density over a whole row, from the context alone.

Each column gets a monotone warp to normal scores, z = warp(x), and the warped
row gets a mixture of K Gaussians whose covariances are low rank plus diagonal.
Every parameter comes from the context's column tokens and never from a query
row's values, so every query, under any mask, is an exact conditional of one
joint: log p(x_M | x_O) = log p(x_O, x_M) - log p(x_O), each in closed form.

The warp works on context-standardised values s = (x - mean) / std. Inside
[-EDGE, EDGE] it is z = Phi^-1(F(s)) with F piecewise linear over BINS equal
bins; beyond, z continues linearly in s with its own slope, which gives the tail
mass left over Gaussian tails. Every bin and both tails keep at least FLOOR of
the mass, so z stays finite in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from model import CCAPFN, warm_start
from torch import nn

BINS = 64
EDGE = 4.0
FLOOR = 1e-4
NOISE = 1e-3  # least diagonal variance of a component, in warped units
LOG2PI = math.log(2 * math.pi)
WIDTH = 2 * EDGE / BINS


def ndtri(p: torch.Tensor) -> torch.Tensor:
    """The standard normal quantile, through erfinv, which XLA lowers."""
    return math.sqrt(2) * torch.erfinv(2 * p - 1)


@dataclass
class Joint:
    """A batch of joints over rows of c columns, padded columns marked."""

    mean: torch.Tensor  # (b, c) context means and spreads, for standardising
    std: torch.Tensor
    columns: torch.Tensor  # (b, c) column exists
    mass: torch.Tensor  # (b, c, BINS + 2): left tail, the bins, right tail
    slope: torch.Tensor  # (b, c, 2) dz/ds beyond the bins, left and right
    logit: torch.Tensor  # (b, K) mixture weights
    mu: torch.Tensor  # (b, K, c)
    loading: torch.Tensor  # (b, K, c, r)
    noise: torch.Tensor  # (b, K, c) diagonal variances

    def __getitem__(self, index: slice) -> Joint:
        """The joints of the tasks ``index`` picks."""
        return Joint(*(getattr(self, f.name)[index] for f in fields(self)))

    def warp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Warped rows z (b, m, c) and log dz/dx (b, m, c), both zero when padded."""
        s = (x - self.mean[:, None]) / self.std[:, None]
        position = ((s + EDGE) / WIDTH).mT  # (b, c, m)
        index = position.floor().clamp(0, BINS - 1)
        within = (position - index).clamp(0, 1)
        index = index.long()
        left = torch.cumsum(self.mass, -1)[..., :BINS]  # F at each bin's left edge
        bin_mass = self.mass[..., 1:-1].gather(2, index)
        inside = ndtri(left.gather(2, index) + within * bin_mass).mT
        log_inside = (bin_mass / WIDTH).log().mT + 0.5 * inside**2 + 0.5 * LOG2PI
        z_left = ndtri(self.mass[..., 0])[:, None]
        z_right = ndtri(1 - self.mass[..., -1])[:, None]
        low, high = self.slope[..., 0][:, None], self.slope[..., 1][:, None]
        below, above = s < -EDGE, s > EDGE
        z = torch.where(below, z_left + (s + EDGE) * low, inside)
        z = torch.where(above, z_right + (s - EDGE) * high, z)
        log = torch.where(below, low.log(), torch.where(above, high.log(), log_inside))
        log = log - self.std[:, None].log()
        exists = self.columns[:, None]
        return z * exists, log * exists

    def log_prob(
        self, x: torch.Tensor, shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Log p (b, m) of the cells of rows x (b, m, c) that ``shown`` marks.

        ``shown`` is (b, 1, c) or (b, m, c) and defaults to every existing
        column. Hidden cells are marginalised out exactly.
        """
        shown = (
            self.columns[:, None] if shown is None else shown & self.columns[:, None]
        )
        z, log = self.warp(x)
        on = shown[:, :, None].to(z.dtype)  # (b, ., 1, c)
        loading = self.loading[:, None] * on[..., None]
        cov = loading @ loading.mT + torch.diag_embed(
            torch.where(on.bool(), self.noise[:, None], 1.0)
        )
        centred = (z[:, :, None] - self.mu[:, None]) * on  # (b, m, K, c)
        chol = torch.linalg.cholesky(cov)
        white = torch.linalg.solve_triangular(chol, centred[..., None], upper=False)
        logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
        count = shown.sum(-1, keepdim=True).to(z.dtype)  # (b, ., 1)
        gaussian = -0.5 * ((white[..., 0] ** 2).sum(-1) + logdet + LOG2PI * count)
        weights = torch.log_softmax(self.logit, -1)[:, None]
        return torch.logsumexp(weights + gaussian, -1) + (log * shown).sum(-1)

    def conditional(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells (b, 1 or m, c) given the rest."""
        rest = self.columns[:, None] & ~hidden
        return self.log_prob(x) - self.log_prob(x, rest)


class JointHead(nn.Module):
    """Column tokens to a Joint: each token writes its column's parameters.

    A token gives its column's warp and, for each component, its entry of the
    mean, its row of the loading matrix and its diagonal variance. The weights
    come from the tokens' average over existing columns.
    """

    def __init__(self, d: int, components: int = 4, rank: int = 16) -> None:
        super().__init__()
        self.components, self.rank = components, rank
        out = BINS + 4 + components * (rank + 2)
        self.column = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, out)
        )
        self.weight = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, components))
        last = self.column[-1]
        nn.init.normal_(last.weight, std=0.01)
        # Start at an identity warp (standard normal masses), unit tail slopes,
        # spread-out means and small random loadings, so components differ.
        edges = torch.linspace(-EDGE, EDGE, BINS + 1)
        normal = torch.distributions.Normal(0.0, 1.0)
        bins = normal.cdf(edges[1:]) - normal.cdf(edges[:-1])
        tails = normal.cdf(torch.tensor([-EDGE, -EDGE]))
        k = components
        with torch.no_grad():
            last.bias.zero_()
            last.bias[: BINS + 2] = torch.cat([tails[:1], bins, tails[1:]]).log()
            last.bias[BINS + 2 : BINS + 4] = math.log(math.expm1(1.0))
            start = BINS + 4
            last.bias[start : start + k] = torch.randn(k) * 0.5
            last.bias[start + k : start + k + k * rank] = torch.randn(k * rank) * 0.1
            last.bias[start + k + k * rank :] = math.log(math.expm1(1.0))

    def forward(
        self,
        tokens: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from column tokens (b, c, d) and the context's moments (b, c)."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.weight[-1].weight.dtype
            tokens = tokens.to(dtype)
            b, c, _ = tokens.shape
            k, r = self.components, self.rank
            out = self.column(tokens)
            mass = torch.softmax(out[..., : BINS + 2], -1)
            mass = FLOOR + (1 - (BINS + 2) * FLOOR) * mass
            slope = nn.functional.softplus(out[..., BINS + 2 : BINS + 4]) + 0.05
            rest = out[..., BINS + 4 :]
            mu = rest[..., :k].mT
            loading = rest[..., k : k + k * r].view(b, c, k, r).transpose(1, 2)
            noise = nn.functional.softplus(rest[..., k + k * r :]).mT + NOISE
            exists = columns[..., None].to(tokens.dtype)
            pooled = (tokens * exists).sum(1) / exists.sum(1)
            return Joint(
                mean.to(dtype), std.to(dtype), columns, mass, slope,
                self.weight(pooled), mu * columns[:, None],
                loading * columns[:, None, :, None], noise,
            )  # fmt: skip


class JointPFN(nn.Module):
    """A CCAPFN body with the joint head in place of its CCA heads.

    The body encodes the context and its summary row; each column's summary
    token feeds the head. The score, spectrum and membership heads are dropped
    after any warm start, so every parameter left is trained.
    """

    def __init__(
        self,
        d: int = 128,
        layers: int = 12,
        heads: int = 4,
        components: int = 4,
        rank: int = 16,
        warm_from: Path | None = None,
    ) -> None:
        super().__init__()
        self.body = CCAPFN(d, layers, heads)
        if warm_from is not None:
            warm_start(self.body, warm_from)
        self.body.score = self.body.spectrum = self.body.members = None
        self.head = JointHead(d, components, rank)

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> Joint:
        """The joint of each task's rows, from its context alone."""
        h, mean, std, *_ = self.body.encode(context, observed, columns, views)
        return self.head(self.body.norm(h[:, -1]), mean, std, columns)

    def fresh_parameters(self) -> list[nn.Parameter]:
        """The head's parameters, which a warm start leaves untrained."""
        return list(self.head.parameters())
