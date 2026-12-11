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

Every map is invertible with a cheap Jacobian, so a task's rows have an exact
density (``Density``): undo the maps to the Gaussian canonical coordinates and
add the log-Jacobians. The maps' standardising constants come from reference
rows drawn with their own generator, so they are fixed per task, not per sample.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, fields, replace

import scm
import torch
from warps import invert_warp, monotone_warp

K_MAX = 4  # components the model gives
REAL = 0.1  # a component at least this strong counts as real
LINEAR, MONOTONE, FLOW = 0, 1, 2  # the nonlinearity a task gets
KINDS = {"linear": LINEAR, "monotone": MONOTONE, "flow": FLOW}
CAUSAL = 3  # a structural causal model table, for the joint heads only
JOINT_KINDS = {**KINDS, "causal": CAUSAL}
REFERENCE = 512  # rows that fix each task's standardising constants


@dataclass
class Tasks:
    """A padded batch, M views side by side, each padded to P columns."""

    context: torch.Tensor  # (b, N, M*P), zero where not observed
    observed: torch.Tensor  # (b, N, M*P): row and column exist, view not missing
    queries: torch.Tensor  # (b, m, M*P) held-out rows with every view present
    columns: torch.Tensor  # (b, M*P) column exists
    strength: torch.Tensor  # (b, K_MAX) normalised eigenvalues, descending
    members: torch.Tensor  # (b, K_MAX, M) views sharing each component
    kind: torch.Tensor  # (b,) LINEAR, MONOTONE, FLOW or CAUSAL
    linear_context: torch.Tensor  # the views before any nonlinearity
    linear_queries: torch.Tensor
    density: Density | scm.SCM | None = None  # exact density of rows, if asked

    @property
    def views(self) -> int:
        """Number of views, M."""
        return self.members.shape[2]

    def to(self, device: torch.device) -> Tasks:
        """The same batch on ``device``."""
        return Tasks(
            *(_apply(getattr(self, f.name), "to", device) for f in fields(self))
        )

    def __getitem__(self, index: slice) -> Tasks:
        """The tasks ``index`` picks."""
        return Tasks(
            *(_apply(getattr(self, f.name), "__getitem__", index) for f in fields(self))
        )


def _apply(value: object, method: str, arg: object) -> object:
    """``value.method(arg)``, passing None through."""
    return None if value is None else getattr(value, method)(arg)


@dataclass
class ViewMaps:
    """One view's maps from canonical to observed coordinates, batch first."""

    mix: torch.Tensor  # (b, P, P), linear = canonical @ mix
    norm: torch.Tensor  # (b, P), z = linear / norm
    strength: torch.Tensor  # (b, 1, 1) coupling strength
    moved: torch.Tensor  # (b, layers, 1, P) columns each coupling layer moves
    fixed: torch.Tensor  # (b, layers, 1, P) columns it conditions on
    w1: torch.Tensor  # (b, layers, P, 16)
    c1: torch.Tensor  # (b, layers, 1, 16)
    w2: torch.Tensor  # (b, layers, 16, P)
    spread: torch.Tensor  # (b, 1, P) coupled = coupling(z) / spread
    knots: torch.Tensor  # (b, P, GRID[2]) the monotone warp on its grid
    centre: torch.Tensor  # (b, 1, P) warped = (warp(z) - centre) / width
    width: torch.Tensor  # (b, 1, P)
    scale: torch.Tensor  # (b, 1, P) observed = warped * scale + shift
    shift: torch.Tensor  # (b, 1, P)

    def to(self, device: torch.device | torch.dtype) -> ViewMaps:
        """The same maps on ``device`` or as ``dtype``."""
        return ViewMaps(*(getattr(self, f.name).to(device) for f in fields(self)))

    def __getitem__(self, index: slice) -> ViewMaps:
        """The maps of the tasks ``index`` picks."""
        return ViewMaps(*(getattr(self, f.name)[index] for f in fields(self)))


@dataclass
class Density:
    """The exact density of a batch of tasks' rows."""

    loadings: torch.Tensor  # (b, M, P, K_MAX) factor loadings on canonical coordinates
    valid: torch.Tensor  # (b, M, P) columns that exist
    kind: torch.Tensor  # (b,)
    maps: list[ViewMaps]

    def to(self, device: torch.device) -> Density:
        """The same density on ``device``."""
        return Density(
            self.loadings.to(device), self.valid.to(device), self.kind.to(device),
            [v.to(device) for v in self.maps],
        )  # fmt: skip

    def __getitem__(self, index: slice) -> Density:
        """The density of the tasks ``index`` picks."""
        return Density(
            self.loadings[index], self.valid[index], self.kind[index],
            [v[index] for v in self.maps],
        )  # fmt: skip

    def canonical(self, x: torch.Tensor, v: int) -> tuple[torch.Tensor, torch.Tensor]:
        """View ``v``'s canonical coordinates (b, m, P) from its observed ones.

        Also returns log |d canonical / d observed| (b, m) over existing columns.
        Padded columns come back as zero.
        """
        maps, valid = self.maps[v].to(x.dtype), self.valid[:, v, None]
        y = (x - maps.shift) / maps.scale
        logdet = -maps.scale.log().expand_as(y)
        unwarped, unwarp_logdet = invert_warp(y, maps.knots, maps.centre, maps.width)
        monotone = (self.kind >= MONOTONE)[:, None, None]
        z = torch.where(monotone, unwarped, y)
        logdet = logdet + torch.where(monotone, unwarp_logdet, torch.zeros_like(y))
        flow = (self.kind == FLOW)[:, None, None]
        coupled = z * maps.spread
        for layer in reversed(range(maps.moved.shape[1])):
            hidden = torch.tanh(
                (coupled * maps.fixed[:, layer]) @ maps.w1[:, layer] + maps.c1[:, layer]
            )
            coupled = coupled - maps.strength * maps.moved[:, layer] * (
                hidden @ maps.w2[:, layer]
            )
        z_lin = torch.where(flow, coupled, z)
        logdet = logdet + torch.where(flow, maps.spread.log().expand_as(y), 0.0)
        linear = z_lin * maps.norm[:, None]
        logdet = logdet + maps.norm[:, None].log()
        canonical = torch.linalg.solve(maps.mix.mT[:, None], linear[..., None])[..., 0]
        canonical = canonical * valid
        _, logabs = torch.linalg.slogdet(maps.mix)
        logdet = (logdet * valid).sum(-1) - logabs[:, None]
        return canonical, logdet

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Log p of rows x (b, m, M * P), every view present; (b, m)."""
        x = x.double()
        b, _, c = x.shape
        views, width = self.valid.shape[1:]
        parts = [
            self.canonical(x[..., v * width : (v + 1) * width], v) for v in range(views)
        ]
        canonical = torch.cat([p[0] for p in parts], -1)
        logdet = sum(p[1] for p in parts)
        load = self.loadings.double().reshape(b, c, K_MAX)
        valid = self.valid.reshape(b, c)
        cov = load @ load.mT
        cov = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2)) + torch.eye(c)
        gaussian = torch.distributions.MultivariateNormal(
            torch.zeros(c, dtype=x.dtype), covariance_matrix=cov[:, None]
        )
        padded = (~valid).sum(-1, keepdim=True)
        return (
            gaussian.log_prob(canonical) + logdet + 0.5 * math.log(2 * math.pi) * padded
        )

    def log_prob_view(self, x: torch.Tensor, v: int) -> torch.Tensor:
        """Log p of view ``v`` alone, from rows x (b, m, M * P); (b, m)."""
        width = self.valid.shape[2]
        canonical, logdet = self.canonical(
            x.double()[..., v * width : (v + 1) * width], v
        )
        count = self.valid[:, v].sum(-1, keepdim=True)
        return (
            logdet - 0.5 * (canonical**2).sum(-1) - 0.5 * math.log(2 * math.pi) * count
        )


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


def _coupling(
    z: torch.Tensor, valid: torch.Tensor, g: torch.Generator, layers: int = 2
) -> tuple[torch.Tensor, ...]:
    """Additive coupling layers, invertible whatever the coupling function.

    In each layer a random half of the columns moves by a random function of
    the other half, which mixes columns nonlinearly; rank-based (copula) CCA
    undoes monotone warps but not this. Each layer's Jacobian is triangular with
    a unit diagonal. Returns the coupled rows and the layers' parameters.
    """
    b, _, width = z.shape
    strength = torch.rand(b, 1, 1, generator=g) * 2
    params = []
    for _ in range(layers):
        moved = (torch.rand(b, 1, width, generator=g) < 0.5) & valid[:, None]
        fixed = ~moved & valid[:, None]
        w1 = torch.randn(b, width, 16, generator=g) * 2 / math.sqrt(width)
        c1 = torch.randn(b, 1, 16, generator=g)
        w2 = torch.randn(b, 16, width, generator=g) / 4
        z = z + strength * moved * (torch.tanh((z * fixed) @ w1 + c1) @ w2)
        params.append((moved, fixed, w1, c1, w2))
    stacked = (torch.stack(t, 1) for t in zip(*params))
    return z, strength, *stacked


def _view(
    canonical: torch.Tensor,
    valid: torch.Tensor,
    kind: torch.Tensor,
    g: torch.Generator,
    reference: int,
) -> tuple[torch.Tensor, torch.Tensor, ViewMaps]:
    """A view from its canonical coordinates: observed and linear (b, rows, P).

    The last ``reference`` rows of ``canonical`` only fix the standardising
    constants and are dropped from what is returned; the maps come back too.
    """
    b, _, width = canonical.shape
    mix = _structured_mixing(valid, g)
    linear = canonical @ mix
    norm = torch.diagonal(mix.mT @ mix, dim1=1, dim2=2).sqrt()
    z = linear / norm[:, None]
    coupled, strength, moved, fixed, w1, c1, w2 = _coupling(z, valid, g)
    spread = coupled[:, -reference:].std(1, keepdim=True)
    z = torch.where((kind == FLOW)[:, None, None], coupled / spread, z)
    warped, knots, centre, width_ = monotone_warp(z, g, reference)
    z = torch.where((kind >= MONOTONE)[:, None, None], warped, z)
    scale = torch.exp(torch.empty(b, 1, width).uniform_(-1, 1, generator=g))
    shift = torch.randn(b, 1, width, generator=g) * 3
    observed = z * scale + shift
    maps = ViewMaps(
        mix, norm, strength, moved, fixed, w1, c1, w2, spread, knots, centre,
        width_, scale, shift,
    )  # fmt: skip
    keep = slice(0, -reference)
    return observed[:, keep] * valid[:, None], linear[:, keep] * valid[:, None], maps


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
    density: bool = False,
    causal: float = 0.0,
    ancestral: bool = False,
    discrete: float = 0.0,
) -> Tasks:
    """``b`` tasks padded to fixed shapes.

    Each task has ``views`` views padded to ``rows`` context rows and width
    ``width`` per view, plus ``queries`` held-out rows.

    The actual context rows and view widths are drawn from the upper half of the
    bucket (2 to 4 for width 4, 16 to 32 rows for 32), or equal it if ``exact``.
    ``kind=None`` draws each task's nonlinearity, and takes a share ``causal`` of
    the tasks from the structural causal model prior; ``kind=CAUSAL`` takes them
    all from it. ``missing`` lets some tasks lose views in some context rows,
    and some lose single cells, each at a rate up to 0.3. ``density`` attaches
    the tasks' exact densities; for causal tasks ``ancestral`` puts the first
    nodes in the first view, so that view has an exact density too. A share
    ``discrete`` of the tasks put some columns on a lattice, which leaves them
    without a density. The reference rows come from a generator of their own,
    so ``g`` advances the same however many there are.
    """
    assert not (density and discrete), "rows on a lattice have no density"
    shape = (rows, width, views, queries, g, exact)
    tasks = _draw(b, *shape, kind, missing, density, causal, ancestral)
    return _quantise(tasks, discrete, g) if discrete > 0 else tasks


def _draw(
    b: int,
    rows: int,
    width: int,
    views: int,
    queries: int,
    g: torch.Generator,
    exact: bool,
    kind: int | None,
    missing: bool,
    density: bool,
    causal: float,
    ancestral: bool,
) -> Tasks:
    """The tasks of :func:`sample` before any are put on a lattice."""
    args = (rows, width, views, queries, g, exact, missing, density)
    if kind == CAUSAL:
        return _causal(b, *args, ancestral)
    if kind is None and causal > 0:
        assert not density, "a batch mixing priors has no single density"
        count = int((torch.rand(b, generator=g) < causal).sum())
        if count == 0:
            return _cca(b, *args, None)
        if count == b:
            return _causal(b, *args, ancestral)
        return _concatenate(
            [_cca(b - count, *args, None), _causal(count, *args, ancestral)]
        )
    return _cca(b, *args, kind)


def _quantise(t: Tasks, share: float, g: torch.Generator) -> Tasks:
    """A share of the tasks with about half their columns on a lattice.

    Each such column is rounded, at a random offset, to steps of 4 / L of
    its context standard deviation, for L from 2 to 16 levels, in the
    context and the queries alike: counts, ratings and rounded measurements,
    whose rows tie.
    """
    b, _, c = t.context.shape
    seen = t.observed & t.columns[:, None]
    count = seen.sum(1).clamp_min(2)
    mean = (t.context * seen).sum(1) / count
    spread = (((t.context - mean[:, None]) * seen) ** 2).sum(1).div(count - 1).sqrt()
    some = torch.rand(b, 1, generator=g) < share
    chosen = some & (torch.rand(b, c, generator=g) < 0.5) & t.columns & (spread > 0)
    step = 4 * spread / torch.randint(2, 17, (b, c), generator=g)
    step = torch.where(chosen, step, 1.0)[:, None]
    offset = (torch.rand(b, c, generator=g)[:, None]) * step

    def snap(x: torch.Tensor) -> torch.Tensor:
        rounded = ((x - offset) / step).round() * step + offset
        return torch.where(chosen[:, None], rounded, x)

    context = torch.where(t.observed, snap(t.context), t.context)
    return replace(t, context=context, queries=snap(t.queries), density=None)


def _shapes(
    b: int, rows: int, width: int, views: int, g: torch.Generator, exact: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Context rows (b,) and view widths (b, views) in the bucket's upper half."""
    low_rows = rows if exact else (16 if rows <= 32 else rows // 2 + 1)
    low_width = width if exact else (2 if width <= 4 else width // 2 + 1)
    n = torch.randint(low_rows, rows + 1, (b,), generator=g)
    return n, torch.randint(low_width, width + 1, (b, views), generator=g)


def _present(
    n: torch.Tensor,
    columns: torch.Tensor,
    rows: int,
    views: int,
    g: torch.Generator,
    missing: bool,
) -> torch.Tensor:
    """(b, rows, M*P) context cells present: real rows and columns, less losses.

    With ``missing``, half the tasks lose whole views in some rows, and a
    quarter lose single cells completely at random, each at a rate up to 0.3.
    """
    b, width = n.shape[0], columns.shape[1] // views
    some = torch.rand(b, 1, 1, generator=g) < 0.5
    rate = torch.rand(b, 1, 1, generator=g) * 0.3 * some
    lost = torch.rand(b, rows, views, generator=g) < rate * missing
    present = (torch.arange(rows) < n[:, None])[..., None] & columns[:, None]
    scattered = torch.rand(b, 1, 1, generator=g) < 0.25
    cell_rate = torch.rand(b, 1, 1, generator=g) * 0.3 * scattered
    dropped = torch.rand(b, rows, width * views, generator=g) < cell_rate * missing
    return present & ~lost.repeat_interleave(width, 2) & ~dropped


def _cca(
    b: int,
    rows: int,
    width: int,
    views: int,
    queries: int,
    g: torch.Generator,
    exact: bool,
    missing: bool,
    density: bool,
    kind: int | None,
) -> Tasks:
    """Tasks from Gaussian factors shared across views, then the views' maps."""
    n, widths = _shapes(b, rows, width, views, g, exact)
    loadings, strength, members = _factors(widths, g, width)
    kinds = (
        torch.randint(0, 3, (b,), generator=g)
        if kind is None
        else torch.full((b,), kind)
    )
    total = rows + queries
    z = torch.randn(b, total, K_MAX, generator=g)
    reference = torch.Generator().manual_seed(0)
    z_ref = torch.randn(b, REFERENCE, K_MAX, generator=reference)
    observed, linear, valid, maps = [], [], [], []
    for v in range(views):
        load = loadings[:, v]
        noise = torch.sqrt(1 - (load**2).sum(-1))[:, None]
        canonical = z @ load.mT + noise * torch.randn(b, total, width, generator=g)
        canonical_ref = z_ref @ load.mT + noise * torch.randn(
            b, REFERENCE, width, generator=reference
        )
        valid.append(torch.arange(width) < widths[:, v, None])
        x, lin, m = _view(
            torch.cat([canonical, canonical_ref], 1), valid[-1], kinds, g, REFERENCE
        )
        observed.append(x)
        linear.append(lin)
        maps.append(m)
    observed, linear = torch.cat(observed, 2), torch.cat(linear, 2)
    columns = torch.cat(valid, 1)
    present = _present(n, columns, rows, views, g, missing)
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
        density=Density(loadings, torch.stack(valid, 1), kinds, maps)
        if density
        else None,
    )


def _causal(
    b: int,
    rows: int,
    width: int,
    views: int,
    queries: int,
    g: torch.Generator,
    exact: bool,
    missing: bool,
    density: bool,
    ancestral: bool,
) -> Tasks:
    """Tasks from random structural causal models (``scm``).

    They have no canonical correlations or linear views, so those fields are
    NaN and the CCA objectives cannot train on them by mistake.
    """
    n, widths = _shapes(b, rows, width, views, g, exact)
    x, model = scm.draw(
        widths, width, rows + queries, g, ancestral=ancestral, reference=REFERENCE
    )
    columns = (torch.arange(width) < widths[..., None]).reshape(b, views * width)
    present = _present(n, columns, rows, views, g, missing)
    return Tasks(
        context=x[:, :rows] * present,
        observed=present,
        queries=x[:, rows:],
        columns=columns,
        strength=torch.full((b, K_MAX), torch.nan),
        members=torch.zeros(b, K_MAX, views, dtype=torch.bool),
        kind=torch.full((b,), CAUSAL),
        linear_context=torch.full_like(x[:, :rows], torch.nan),
        linear_queries=torch.full_like(x[:, rows:], torch.nan),
        density=model if density else None,
    )


def _concatenate(parts: list[Tasks]) -> Tasks:
    """Batches of the same shapes, without densities, one after another."""
    return Tasks(
        *(
            None
            if f.name == "density"
            else torch.cat([getattr(t, f.name) for t in parts])
            for f in fields(Tasks)
        )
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
