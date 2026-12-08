"""Multiview tasks with exact ground truth, for training a CCAPFN.

A task has M views of the same rows. Each Gaussian factor links a random set S
of at least two views: within each of those views it occupies one canonical
coordinate, and these coordinates correlate pairwise at the factor's strength
r. Every other canonical coordinate is independent noise. Each view's canonical
coordinates then pass through a structured linear map and, in some tasks, an
invertible nonlinear one.

An invertible map leaves the set of functions of a view unchanged, so the
population answer is that of the Gaussian latent. With A the cross-view and B
the within-view covariance blocks, the generalised eigenvalues of (A, B) are
(|S| - 1) r, one per factor. We report them divided by M - 1, which for two
views is the canonical correlation; the nonlinear (maximal) correlations of a
two-view task are products of these (Lancaster).

Tasks are padded to fixed shapes: rows to a bucket size N, and every view to
the same width P, with masks marking what exists. Fixed shapes let a TPU
compile once per bucket, and the masks double as missing-view markers.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, fields

import torch

K_MAX = 4  # components the model gives
REAL = 0.1  # a component at least this strong counts as real
LINEAR, MONOTONE, FLOW = 0, 1, 2  # the nonlinearity a task gets
KINDS = {"linear": LINEAR, "monotone": MONOTONE, "flow": FLOW}


@dataclass
class Tasks:
    """A padded batch, M views side by side, each padded to P columns."""

    context: torch.Tensor  # (b, N, M*P), zero where not observed
    observed: torch.Tensor  # (b, N, M*P): row and column exist, view not missing
    queries: torch.Tensor  # (b, m, M*P) held-out rows with every view present
    columns: torch.Tensor  # (b, M*P) column exists
    strength: torch.Tensor  # (b, K_MAX) normalised eigenvalues, descending
    members: torch.Tensor  # (b, K_MAX, M) views sharing each component
    kind: torch.Tensor  # (b,) LINEAR, MONOTONE or FLOW
    linear_context: torch.Tensor  # the views before any nonlinearity
    linear_queries: torch.Tensor

    @property
    def views(self) -> int:
        """Number of views, M."""
        return self.members.shape[2]

    def to(self, device: torch.device) -> Tasks:
        """The same batch on ``device``."""
        return Tasks(*(getattr(self, f.name).to(device) for f in fields(self)))

    def __getitem__(self, index: slice) -> Tasks:
        """The tasks ``index`` picks."""
        return Tasks(*(getattr(self, f.name)[index] for f in fields(self)))


def _factors(
    widths: torch.Tensor, g: torch.Generator, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor loadings, strengths and memberships, sorted by strength.

    Loadings (b, M, P, K) are on canonical coordinates; strengths are (b, K)
    and memberships (b, K, M).
    """
    b, views = widths.shape
    loadings = torch.zeros(b, views, width, K_MAX)
    strength = torch.zeros(b, K_MAX)
    members = torch.zeros(b, K_MAX, views, dtype=torch.bool)
    count = torch.randint(0, K_MAX + 1, (b,), generator=g)
    r = torch.rand(b, K_MAX, generator=g) * 0.95
    sizes = torch.randint(2, views + 1, (b, K_MAX), generator=g)
    order = torch.rand(b, K_MAX, views, generator=g).argsort(-1)
    for t in range(b):
        used = [0] * views
        for i in range(int(count[t])):
            room = [v for v in order[t, i].tolist() if used[v] < widths[t, v]]
            share = room[: int(sizes[t, i])]
            if len(share) < 2:
                continue
            for v in share:
                loadings[t, v, used[v], i] = math.sqrt(r[t, i])
                used[v] += 1
            strength[t, i] = (len(share) - 1) * r[t, i] / (views - 1)
            members[t, i, share] = True
    rank = strength.argsort(1, descending=True)
    strength = strength.gather(1, rank)
    members = members.gather(1, rank[..., None].expand(-1, -1, views))
    return loadings, strength, members


def _structured_mixing(valid: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """(b, P, P) maps from canonical to observed coordinates, ``x = a @ mix``.

    Variances decay as a power law with a random exponent in [0, 2]. The leading
    canonical coordinates, which carry the factors, load on the principal axes
    through an orthogonal matrix drawn towards the high-variance axes with a
    random strength in [0, 2] (0 is no preference), so ridge- and PCA-style
    shrinkage help in some tasks. Padded coordinates map to themselves.
    """
    b, width = valid.shape
    decay = torch.rand(b, 1, generator=g) * 2
    variances = torch.arange(1, width + 1).expand(b, width) ** -decay
    variances = torch.where(valid, variances, 1.0)
    mean = (variances * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
    variances = torch.where(valid, variances / mean, 1.0)
    pull = torch.rand(b, 1, 1, generator=g) * 2
    block = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(width).expand(b, width, width)
    loadings, _ = torch.linalg.qr(
        torch.where(
            block,
            variances[..., None] ** (pull / 2)
            * torch.randn(b, width, width, generator=g),
            eye,
        )
    )
    axes, _ = torch.linalg.qr(
        torch.where(block, torch.randn(b, width, width, generator=g), eye)
    )
    return loadings.mT @ torch.diag_embed(variances.sqrt()) @ axes.mT


def _monotone_warp(
    z: torch.Tensor, g: torch.Generator, knots: int = 257, features: int = 8
) -> torch.Tensor:
    """A random smooth increasing map per column, with no named family.

    The map's log-slope is a random smooth function, a sum of random Fourier
    features with a random length scale in [0.5, 4] and a random amplitude in
    [0, 3] (0 is linear), so its shape can be convex, concave, sigmoidal or
    stepped. The log-slope is squashed into [-3, 3], so slopes differ by at most
    a factor of e^6 and the map stays invertible in float32. It is integrated on
    a grid over [-6, 6], interpolated, extended linearly beyond the grid, and
    standardised.
    """
    b, _, width = z.shape
    grid = torch.linspace(-6, 6, knots)
    step = grid[1] - grid[0]
    shape = (b, width, 1, features)
    scale = torch.empty(shape).uniform_(math.log(0.5), math.log(4), generator=g)
    frequency = torch.randn(shape, generator=g) / scale.exp()
    phase = 2 * math.pi * torch.rand(shape, generator=g)
    amplitude = 3 * torch.rand(b, width, 1, 1, generator=g)
    weight = amplitude * torch.randn(shape, generator=g) * math.sqrt(2 / features)
    log_slope = (weight * torch.cos(frequency * grid[:, None] + phase)).sum(-1)
    slope = torch.exp(3 * torch.tanh(log_slope / 3))
    area = torch.cumsum((slope[..., 1:] + slope[..., :-1]) / 2 * step, -1)
    on_grid = torch.cat([torch.zeros(b, width, 1), area], -1)  # (b, P, knots)
    position = (z.mT - grid[0]) / step
    left = position.floor().clamp(0, knots - 2).long()
    low, high = on_grid.gather(2, left), on_grid.gather(2, left + 1)
    out = (low + (position - left) * (high - low)).mT
    return (out - out.mean(1, keepdim=True)) / out.std(1, keepdim=True)


def _coupling(
    z: torch.Tensor, valid: torch.Tensor, g: torch.Generator, layers: int = 2
) -> torch.Tensor:
    """Additive coupling layers, invertible whatever the coupling function.

    In each layer a random half of the columns moves by a random function of
    the other half, which mixes columns nonlinearly; rank-based (copula) CCA
    undoes monotone warps but not this.
    """
    b, _, width = z.shape
    strength = torch.rand(b, 1, 1, generator=g) * 2
    for _ in range(layers):
        moved = (torch.rand(b, 1, width, generator=g) < 0.5) & valid[:, None]
        fixed = ~moved & valid[:, None]
        w1 = torch.randn(b, width, 16, generator=g) * 2 / math.sqrt(width)
        c1 = torch.randn(b, 1, 16, generator=g)
        w2 = torch.randn(b, 16, width, generator=g) / 4
        z = z + strength * moved * (torch.tanh((z * fixed) @ w1 + c1) @ w2)
    return z


def _view(
    canonical: torch.Tensor,
    valid: torch.Tensor,
    kind: torch.Tensor,
    g: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A view from its canonical coordinates: observed, and linear (b, rows, P)."""
    b, _, width = canonical.shape
    mix = _structured_mixing(valid, g)
    linear = canonical @ mix
    z = linear / torch.diagonal(mix.mT @ mix, dim1=1, dim2=2).sqrt()[:, None]
    coupled = _coupling(z, valid, g)
    coupled = coupled / coupled.std(1, keepdim=True)
    z = torch.where((kind == FLOW)[:, None, None], coupled, z)
    z = torch.where((kind >= MONOTONE)[:, None, None], _monotone_warp(z, g), z)
    scale = torch.exp(torch.empty(b, 1, width).uniform_(-1, 1, generator=g))
    observed = z * scale + torch.randn(b, 1, width, generator=g) * 3
    return observed * valid[:, None], linear * valid[:, None]


def sample(
    b: int,
    rows: int,
    width: int,
    views: int,
    queries: int,
    g: torch.Generator,
    *,
    exact: bool = False,
    kind: int | None = None,
    missing: bool = True,
) -> Tasks:
    """``b`` tasks padded to fixed shapes.

    Each task has ``views`` views padded to ``rows`` context rows and width
    ``width`` per view, plus ``queries`` held-out rows.

    The actual context rows and view widths are drawn from the upper half of the
    bucket (2 to 4 for width 4, 16 to 32 rows for 32), or equal it if ``exact``.
    ``kind=None`` draws each task's nonlinearity; ``missing`` lets some tasks
    lose views in some context rows, at a rate up to 0.3.
    """
    low_rows = rows if exact else (16 if rows <= 32 else rows // 2 + 1)
    low_width = width if exact else (2 if width <= 4 else width // 2 + 1)
    n = torch.randint(low_rows, rows + 1, (b,), generator=g)
    widths = torch.randint(low_width, width + 1, (b, views), generator=g)
    loadings, strength, members = _factors(widths, g, width)
    kinds = (
        torch.randint(0, 3, (b,), generator=g)
        if kind is None
        else torch.full((b,), kind)
    )
    total = rows + queries
    z = torch.randn(b, total, K_MAX, generator=g)
    observed, linear, valid = [], [], []
    for v in range(views):
        load = loadings[:, v]
        noise = torch.sqrt(1 - (load**2).sum(-1))[:, None]
        canonical = z @ load.mT + noise * torch.randn(b, total, width, generator=g)
        valid.append(torch.arange(width) < widths[:, v, None])
        x, lin = _view(canonical, valid[-1], kinds, g)
        observed.append(x)
        linear.append(lin)
    observed, linear = torch.cat(observed, 2), torch.cat(linear, 2)
    columns = torch.cat(valid, 1)
    some = torch.rand(b, 1, 1, generator=g) < 0.5
    rate = torch.rand(b, 1, 1, generator=g) * 0.3 * some
    lost = torch.rand(b, rows, views, generator=g) < rate * missing
    present = (torch.arange(rows) < n[:, None])[..., None] & columns[:, None]
    present = present & ~lost.repeat_interleave(width, 2)
    return Tasks(
        context=observed[:, :rows] * present,
        observed=present,
        queries=observed[:, rows:],
        columns=columns,
        strength=strength,
        members=members,
        kind=kinds,
        linear_context=linear[:, :rows],
        linear_queries=linear[:, rows:],
    )


def maximal_correlations(rho: torch.Tensor) -> torch.Tensor:
    """The K_MAX largest nonlinear canonical correlations of a two-view task.

    They are the products prod_i rho_i^a_i over multi-indices with |a| >= 1; each
    product of degree d is below d - 1 others, so degree K_MAX is enough.
    """
    powers = torch.tensor(
        [
            e
            for e in itertools.product(range(K_MAX + 1), repeat=K_MAX)
            if 1 <= sum(e) <= K_MAX
        ],
        dtype=rho.dtype,
        device=rho.device,
    )
    products = torch.exp(torch.log(rho.clamp_min(1e-30)) @ powers.T)
    return products.topk(K_MAX, dim=1).values
