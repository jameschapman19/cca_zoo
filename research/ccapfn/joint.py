"""A consistent joint head: one density over a whole row, from the context alone.

Each column gets a monotone warp to normal scores, z = warp(x), and the warped
row gets a mixture of K Gaussians. Every parameter comes from the context and
never from a query row's values, so every query, under any mask, is an exact
conditional of one joint: log p(x_M | x_O) = log p(x_O, x_M) - log p(x_O), each
in closed form.

Three heads give the mixture. JointHead has each column token write its column's
entry of every component (low rank plus diagonal covariances). AnchoredHead
splits the context rows softly across the components and takes each component
as the regularised weighted moments of its rows, refined by exact EM steps.
KernelHead gives every context row its own component, shaped by its
neighbourhood: a learned kernel density whose conditionals are attention.
PopulationHead is the anchored head with any number of atoms: slots drawn
afresh for each table split the rows, and each atom's covariance is cut to a
diagonal, or a diagonal plus a few directions, so an atom is (nearly) a
product over cells: a latent class model, fitted by amortised EM. AtomHead
lets the network write the atoms itself: M learned slots run through the body
as rows with every cell unknown, like a test row's target in TabPFN, and each
atom cell's token gives that cell's mean and variance.

The warp works on context-standardised values s = (x - mean) / std. Inside
[-EDGE, EDGE] it is z = Phi^-1(F(s)) with F piecewise linear over BINS equal
bins; beyond, z continues linearly in s with its own slope, which gives the tail
mass left over Gaussian tails. Every bin and both tails keep at least FLOOR of
the mass, so z stays finite in float32. A Joint can instead take its marginals
from TabPFN v2 (Bars): z = Phi^-1(F(s)) with F TabPFN's bar distribution over
standardised values, half-normal beyond its outer borders, computed in float64.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from model import CCAPFN, warm_start
from torch import nn

BINS = 64
EDGE = 4.0
FLOOR = 1e-4
NOISE = 1e-4  # least diagonal variance of a component, in warped units: low
# enough for near-deterministic columns, whose noise is 1-3% of their spread
LOG2PI = math.log(2 * math.pi)
PER_ROW_LIMIT = 2**24  # covariance entries factorised at once when rows differ
RATE_ROWS = 128  # context rows at which the kernel head's constants apply as read
WIDTH = 2 * EDGE / BINS


def ndtri(p: torch.Tensor) -> torch.Tensor:
    """The standard normal quantile, through erfinv, which XLA lowers."""
    return math.sqrt(2) * torch.erfinv(2 * p - 1)


def warp(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    mass: torch.Tensor,
    slope: torch.Tensor,
    columns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warped rows z (b, m, c) and log dz/dx (b, m, c), both zero when padded.

    ``mean`` and ``std`` (b, c) standardise; ``mass`` (b, c, BINS + 2) and
    ``slope`` (b, c, 2) are the warp's bin masses and tail slopes.
    """
    s = (x - mean[:, None]) / std[:, None]
    position = ((s + EDGE) / WIDTH).mT  # (b, c, m)
    index = position.floor().clamp(0, BINS - 1)
    within = (position - index).clamp(0, 1)
    index = index.long()
    left = torch.cumsum(mass, -1)[..., :BINS]  # F at each bin's left edge
    bin_mass = mass[..., 1:-1].gather(2, index)
    inside = ndtri(left.gather(2, index) + within * bin_mass).mT
    log_inside = (bin_mass / WIDTH).log().mT + 0.5 * inside**2 + 0.5 * LOG2PI
    z_left = ndtri(mass[..., 0])[:, None]
    z_right = ndtri(1 - mass[..., -1])[:, None]
    low, high = slope[..., 0][:, None], slope[..., 1][:, None]
    below, above = s < -EDGE, s > EDGE
    z = torch.where(below, z_left + (s + EDGE) * low, inside)
    z = torch.where(above, z_right + (s - EDGE) * high, z)
    log = torch.where(below, low.log(), torch.where(above, high.log(), log_inside))
    log = log - std[:, None].log()
    exists = columns[:, None]
    return z * exists, log * exists


def _floats(obj: object, change: Callable[[torch.Tensor], torch.Tensor]) -> object:
    """A dataclass of tensors with ``change`` applied to every one of them."""
    return type(obj)(*(change(getattr(obj, f.name)) for f in fields(obj)))


@dataclass
class Lattice:
    """Which columns are discrete (b, c), their lattice steps and one level each."""

    discrete: torch.Tensor  # (b, c) bool
    step: torch.Tensor  # (b, c), zero where continuous
    origin: torch.Tensor  # (b, c) a level of each discrete column

    def __getitem__(self, index: slice) -> Lattice:
        """The lattices of the tasks ``index`` picks."""
        return Lattice(self.discrete[index], self.step[index], self.origin[index])

    def reorder(self, order: torch.Tensor) -> Lattice:
        """The same lattices with column i taken from column ``order[:, i]``."""
        return Lattice(
            *(take(v, order, 1) for v in (self.discrete, self.step, self.origin))
        )

    def to(self, dtype: torch.dtype) -> Lattice:
        """The same lattices with their steps and levels in ``dtype``."""
        return Lattice(self.discrete, self.step.to(dtype), self.origin.to(dtype))

    def snap(self, x: torch.Tensor) -> torch.Tensor:
        """Rows x (b, m, c) with discrete cells moved to their nearest level."""
        step = torch.where(self.discrete, self.step, 1.0)[:, None]
        origin = self.origin[:, None]
        level = ((x - origin) / step).round() * step + origin
        return torch.where(self.discrete[:, None], level, x)


def lattice(
    context: torch.Tensor, observed: torch.Tensor, columns: torch.Tensor
) -> Lattice:
    """The context's discrete columns, their lattice steps and smallest levels.

    A column is discrete when its observed context values repeat and sit on
    a lattice, each a whole number of steps from the smallest, the step being
    the smallest gap between distinct values. Continuous values almost never
    tie, so a tie on a lattice marks values that were counted or rounded.
    Both are read from the context alone, so every query of a table treats
    the same columns as discrete.
    """
    seen = observed & columns[:, None]
    count = seen.sum(1)
    values = torch.where(seen, context, math.inf).sort(1)[0]
    spread = torch.where(seen, context, 0.0).std(1).clamp_min(1e-12)
    gaps = values.diff(dim=1)
    distinct = gaps.isfinite() & (gaps > 1e-6 * spread[:, None])
    step = torch.where(distinct, gaps, math.inf).amin(1)
    ratio = (context - values[:, 0:1]) / step[:, None]
    whole = ((ratio - ratio.round()).abs() < 1e-3) | ~seen
    levels = distinct.sum(1) + 1
    discrete = whole.all(1) & step.isfinite() & (levels < count)
    origin = torch.where(discrete, values[:, 0], 0.0)
    return Lattice(discrete, torch.where(discrete, step, 0.0), origin)


def with_lattice(
    joint: Joint | Mixed,
    context: torch.Tensor,
    observed: torch.Tensor,
    columns: torch.Tensor,
) -> Joint | Mixed:
    """``joint`` scoring the context's discrete columns as probabilities."""
    if isinstance(joint, Mixed):
        members = [with_lattice(m, context, observed, columns) for m in joint.members]
        return Mixed(members)
    if isinstance(joint, Powered):  # discrete columns are never moved
        seen = torch.where(observed, joint.map(context)[0], context)
        return replace(joint, inner=with_lattice(joint.inner, seen, observed, columns))
    found = lattice(context, observed, columns).to(joint.mu.dtype)
    return replace(joint, lattice=found)


def log_box(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """log(Phi(high) - Phi(low)) for low <= high, accurate in either tail."""
    upper = low > 0  # both in the upper tail: use the mirror image
    a, b = torch.where(upper, -high, low), torch.where(upper, -low, high)
    top, bottom = torch.special.log_ndtr(b), torch.special.log_ndtr(a)
    return top + torch.log(-torch.expm1((bottom - top).clamp(max=-1e-30)))


def take(values: torch.Tensor, order: torch.Tensor, axis: int) -> torch.Tensor:
    """``values`` with its column axis ``axis`` reindexed by ``order`` (b, c)."""
    shape = [order.shape[0]] + [1] * (values.dim() - 1)
    shape[axis] = order.shape[1]
    index = order.view(shape).expand(
        *values.shape[:axis], -1, *values.shape[axis + 1 :]
    )
    return values.gather(axis, index)


@dataclass
class Spline:
    """Learned monotone warps of each column, as in the module docstring."""

    mean: torch.Tensor  # (b, c) context means and spreads, for standardising
    std: torch.Tensor
    columns: torch.Tensor  # (b, c) column exists
    mass: torch.Tensor  # (b, c, BINS + 2): left tail, the bins, right tail
    slope: torch.Tensor  # (b, c, 2) dz/ds beyond the bins, left and right

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Warped rows z (b, m, c) and log dz/dx (b, m, c), both zero when padded."""
        return warp(x, self.mean, self.std, self.mass, self.slope, self.columns)

    def __getitem__(self, index: slice) -> Spline:
        """The warps of the tasks ``index`` picks."""
        return _floats(self, lambda v: v[index])

    def reorder(self, order: torch.Tensor) -> Spline:
        """The warps with column i taken from column ``order[:, i]``."""
        return _floats(self, lambda v: take(v, order, 1))

    def double(self) -> Spline:
        """The same warps in float64."""
        return _floats(self, lambda v: v.double() if v.is_floating_point() else v)

    def grid(self, column: int, reach: float) -> torch.Tensor:
        """Values x (b, G) of ``column`` reaching z = +-reach, dense in the bins."""
        edges = torch.tensor(
            [-EDGE, EDGE], dtype=self.mean.dtype, device=self.mean.device
        )
        z = ndtri(
            torch.stack([self.mass[:, column, 0], 1 - self.mass[:, column, -1]], 1)
        )
        slope = self.slope[:, column]
        lo = -EDGE - (reach + z[:, 0]).clamp_min(0) / slope[:, 0] - 1
        hi = EDGE + (reach - z[:, 1]).clamp_min(0) / slope[:, 1] + 1
        u = torch.linspace(0, 1, 20000, dtype=lo.dtype, device=lo.device)
        s = torch.cat(
            [
                lo[:, None] + (edges[0] - lo[:, None]) * u,
                (edges[0] + 2 * EDGE * u).expand(lo.shape[0], -1),
                edges[1] + (hi[:, None] - edges[1]) * u,
            ],
            1,
        )
        return self.mean[:, column, None] + self.std[:, column, None] * s


HALF_NORMAL_MEDIAN = 0.6744897501960817  # Phi^-1(3/4): half a half-normal's mass


@dataclass
class Bars:
    """TabPFN v2's marginal of each column, as its FullSupportBarDistribution.

    A bar distribution over standardised values with half-normal tails.
    """

    mean: torch.Tensor  # (b, c) the context moments TabPFN standardised with
    std: torch.Tensor
    columns: torch.Tensor  # (b, c) column exists
    logits: torch.Tensor  # (b, c, B) over the B bars
    borders: torch.Tensor  # (B + 1,) shared by every column

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Warped rows z (b, m, c) and log dz/dx (b, m, c), both zero when padded."""
        borders = self.borders.double()
        width = borders.diff()
        u = ((x.double() - self.mean[:, None]) / self.std[:, None]).mT.contiguous()
        log_p = torch.log_softmax(self.logits.double(), -1)  # (b, c, B)
        p = log_p.exp()
        below = torch.cumsum(p, -1) - p  # mass left of each bar
        above = torch.flip(torch.cumsum(torch.flip(p, [-1]), -1), [-1]) - p
        bar = (torch.searchsorted(borders, u) - 1).clamp(0, len(width) - 1)
        p_bar = p.gather(-1, bar)
        within = ((u - borders[bar]) / width[bar]).clamp(0, 1)
        left = below.gather(-1, bar) + p_bar * within
        right = above.gather(-1, bar) + p_bar * (1 - within)
        log_pdf = log_p.gather(-1, bar) - width[bar].log()
        for side, bar_mass, gap in (
            (0, p[..., :1], borders[1] - u),
            (1, p[..., -1:], u - borders[-2]),
        ):
            scale = width[-side] / HALF_NORMAL_MEDIAN
            tail = gap > 0
            outer = bar_mass * torch.special.erfc(gap / (scale * math.sqrt(2)))
            inner = 1 - outer
            log_tail = (
                bar_mass.log()
                + math.log(2 / math.sqrt(2 * math.pi))
                - scale.log()
                - 0.5 * (gap / scale) ** 2
            )
            log_pdf = torch.where(tail, log_tail, log_pdf)
            if side == 0:
                left, right = (
                    torch.where(tail, outer, left),
                    torch.where(tail, inner, right),
                )
            else:
                left, right = (
                    torch.where(tail, inner, left),
                    torch.where(tail, outer, right),
                )
        tiny = torch.finfo(torch.float64).tiny
        z = torch.where(
            left < 0.5,
            torch.special.ndtri(left.clamp_min(tiny)),
            -torch.special.ndtri(right.clamp_min(tiny)),
        )
        log = log_pdf + 0.5 * z**2 + 0.5 * LOG2PI - self.std[..., None].log()
        exists = self.columns[..., None]
        return (z * exists).mT, (log * exists).mT

    def __getitem__(self, index: slice) -> Bars:
        """The marginals of the tasks ``index`` picks."""
        return Bars(
            self.mean[index], self.std[index], self.columns[index],
            self.logits[index], self.borders,
        )  # fmt: skip

    def reorder(self, order: torch.Tensor) -> Bars:
        """The marginals with column i taken from column ``order[:, i]``."""
        return Bars(
            take(self.mean, order, 1), take(self.std, order, 1),
            take(self.columns, order, 1), take(self.logits, order, 1), self.borders,
        )  # fmt: skip

    def double(self) -> Bars:
        """The same marginals; they are evaluated in float64 already."""
        return Bars(
            self.mean.double(), self.std.double(), self.columns,
            self.logits.double(), self.borders.double(),
        )  # fmt: skip

    def grid(self, column: int, reach: float) -> torch.Tensor:
        """Values x (b, G) of ``column`` reaching z = +-reach, dense in every bar."""
        borders = self.borders.double()
        width = borders.diff()
        p = torch.softmax(self.logits[:, column].double(), -1)
        beyond = math.erfc(reach / math.sqrt(2)) / 2  # Phi(-reach); ndtr underflows
        reaches = []
        for bar_mass, bar_width in ((p[:, 0], width[0]), (p[:, -1], width[-1])):
            scale = bar_width / HALF_NORMAL_MEDIAN
            share = (beyond / (2 * bar_mass)).clamp(max=0.5)
            reaches.append(-scale * torch.special.ndtri(share) + scale)
        u = torch.linspace(0, 1, 20000, dtype=torch.float64, device=borders.device)
        steps = torch.linspace(0, 1, 5, dtype=torch.float64, device=borders.device)[:-1]
        inside = (borders[1:-2, None] + width[1:-1, None] * steps).flatten()
        s = torch.cat(
            [
                borders[1] - reaches[0][:, None] * (1 - u),
                torch.cat([inside, borders[-2:-1]]).expand(len(p), -1),
                borders[-2] + reaches[1][:, None] * u,
            ],
            1,
        )
        return self.mean[:, column, None] + self.std[:, column, None] * s


@dataclass
class Joint:
    """A batch of joints over rows of c columns, padded columns marked.

    Components are Gaussian, or multivariate Student t with ``dof`` degrees of
    freedom and the same scale matrices when ``dof`` is set. Any subset of a
    t's columns is a t with the same degrees of freedom, so marginals and
    conditionals stay exact. Discrete cells keep the Gaussian's interval mass.
    """

    marginal: Spline | Bars  # each column's warp to normal scores
    logit: torch.Tensor  # (b, K) mixture weights
    mu: torch.Tensor  # (b, K, c)
    loading: torch.Tensor  # (b, K, c, r)
    noise: torch.Tensor  # (b, K, c) diagonal variances
    lattice: Lattice | None = None  # discrete columns, if any
    dof: torch.Tensor | None = None  # (b, 1) Student t kernels' degrees of freedom

    @property
    def columns(self) -> torch.Tensor:
        """(b, c) column exists."""
        return self.marginal.columns

    def __getitem__(self, index: slice) -> Joint:
        """The joints of the tasks ``index`` picks."""
        return Joint(
            self.marginal[index], self.logit[index], self.mu[index],
            self.loading[index], self.noise[index],
            None if self.lattice is None else self.lattice[index],
            None if self.dof is None else self.dof[index],
        )  # fmt: skip

    def double(self) -> Joint:
        """The same joint with its floating-point parameters in float64."""
        return Joint(
            self.marginal.double(), self.logit.double(), self.mu.double(),
            self.loading.double(), self.noise.double(),
            None if self.lattice is None else self.lattice.to(torch.float64),
            None if self.dof is None else self.dof.double(),
        )  # fmt: skip

    def reorder(self, order: torch.Tensor) -> Joint:
        """The same joint with column i taken from column ``order[:, i]``."""
        return Joint(
            self.marginal.reorder(order), self.logit, take(self.mu, order, 2),
            take(self.loading, order, 2), take(self.noise, order, 2),
            None if self.lattice is None else self.lattice.reorder(order),
            self.dof,
        )  # fmt: skip

    def reach(self) -> float:
        """Nine standard deviations beyond every component's centre, in scores."""
        sd = ((self.loading**2).sum(-1) + self.noise).sqrt()
        return float((self.mu.abs() + 9 * sd).amax())

    def grid(self, column: int, reach: float) -> torch.Tensor:
        """Values x (b, G) of ``column`` reaching scores +-``reach``."""
        return self.marginal.grid(column, reach)

    def warp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Warped rows z (b, m, c) and log dz/dx (b, m, c), both zero when padded."""
        return self.marginal(x)

    def log_prob(
        self, x: torch.Tensor, shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Log p (b, m) of the cells of rows x (b, m, c) that ``shown`` marks.

        ``shown`` is (b, 1, c) or (b, m, c) and defaults to every existing
        column. Hidden cells are marginalised out exactly. Continuous cells
        contribute log densities; discrete cells log probabilities, each its
        level's interval of scores under the component, in which discrete
        columns are independent.
        """
        shown = (
            self.columns[:, None] if shown is None else shown & self.columns[:, None]
        )
        z, log = self.warp(x)
        z = z.to(self.mu.dtype)
        counted = None
        if self.lattice is not None and bool(self.lattice.discrete.any()):
            counted = shown & self.lattice.discrete[:, None]
            shown = shown & ~self.lattice.discrete[:, None]
            low, high = self._interval(x)
        b, m, c = z.shape
        rows = m if shown.shape[1] == 1 and counted is None else None
        step = rows or max(1, PER_ROW_LIMIT // (b * self.mu.shape[1] * c * c))
        parts = []
        for i in range(0, m, step):
            pick = slice(i, i + step)
            mask = shown if shown.shape[1] == 1 else shown[:, pick]
            part = self._gaussian(z[:, pick], mask)
            if counted is not None:
                kept = counted if counted.shape[1] == 1 else counted[:, pick]
                part = part + self._cells(low[:, pick], high[:, pick], kept)
            parts.append(part)
        components = torch.cat(parts, 1)
        weights = torch.log_softmax(self.logit, -1)[:, None]
        return torch.logsumexp(weights + components, -1) + (log * shown).sum(-1)

    def _interval(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The scores (b, m, c) bounding each cell's level, half a step either way."""
        half = (self.lattice.step / 2)[:, None]
        low = self.warp(x - half)[0].to(self.mu.dtype)
        return low, self.warp(x + half)[0].to(self.mu.dtype)

    def invert(self, z: torch.Tensor) -> torch.Tensor:
        """Rows x (b, m, c) whose scores are z, by bisection on the monotone warps."""
        marginal = self.marginal
        reach = 1e4 * marginal.std[:, None].double()
        centre = marginal.mean[:, None].double()
        low = (centre - reach).expand_as(z).clone()
        high = (centre + reach).expand_as(z).clone()
        for _ in range(100):
            middle = (low + high) / 2
            above = self.warp(middle)[0].double() > z
            low, high = (
                torch.where(above, low, middle),
                torch.where(above, middle, high),
            )
        return ((low + high) / 2).to(z.dtype)

    def sample(
        self, x: torch.Tensor, shown: torch.Tensor, g: torch.Generator
    ) -> torch.Tensor:
        """Rows x (b, m, c) with the cells ``shown`` (b, m, c) leaves out drawn.

        Each row draws a component from its posterior given the shown cells,
        then the rest of its scores from that component's conditional Gaussian,
        mapped back through the warps; discrete cells land on their lattice.
        Hide every cell to draw rows from the joint itself.
        """
        b, m, c = x.shape
        shown = (shown & self.columns[:, None]).expand(b, m, c)
        step = max(1, PER_ROW_LIMIT // (b * self.mu.shape[1] * c * c))
        return torch.cat(
            [
                self._sample(x[:, i : i + step], shown[:, i : i + step], g)
                for i in range(0, m, step)
            ],
            1,
        )

    def _sample(
        self, x: torch.Tensor, shown: torch.Tensor, g: torch.Generator
    ) -> torch.Tensor:
        """:meth:`sample` for rows few enough to factor every component at once."""
        b, m, c = x.shape
        discrete = (
            torch.zeros_like(self.columns) if self.lattice is None
            else self.lattice.discrete
        )[:, None].expand(b, m, c)  # fmt: skip
        fill = torch.where(shown, x, self.marginal.mean[:, None].to(x.dtype))
        z = self.warp(fill)[0].to(self.mu.dtype)
        posterior = torch.log_softmax(self.logit, -1)[:, None] + self._gaussian(
            z, shown & ~discrete
        )
        if self.lattice is not None:
            posterior = posterior + self._cells(*self._interval(fill), shown & discrete)
        k = torch.multinomial(
            torch.softmax(posterior, -1).flatten(0, 1), 1, generator=g
        ).view(b, m)
        mu = self.mu.gather(1, k[..., None].expand(-1, -1, c))  # (b, m, c)
        r = self.loading.shape[-1]
        loading = self.loading.gather(1, k[..., None, None].expand(-1, -1, c, r))
        noise = self.noise.gather(1, k[..., None].expand(-1, -1, c))
        cov = loading @ loading.mT + torch.diag_embed(noise)
        alone = discrete[..., :, None] | discrete[..., None, :]  # independent
        eye = torch.eye(c, dtype=torch.bool, device=cov.device)
        cov = torch.where(alone & ~eye, 0.0, cov)
        exists = self.columns[:, None].expand(b, m, c)
        seen = shown | ~exists
        filled, spread = _condition(
            z.reshape(b * m, 1, c), seen.reshape(b * m, 1, c),
            mu.reshape(b * m, c), cov.reshape(b * m, c, c),
        )  # fmt: skip
        unseen = (~seen).reshape(b * m, 1, c).to(z.dtype)
        chol = torch.linalg.cholesky(spread + torch.diag_embed(1 - unseen))
        noise_draw = torch.randn(
            b * m, 1, c, 1, generator=g, dtype=z.dtype, device=z.device
        )
        step = (chol @ noise_draw)[..., 0]
        if self.dof is not None:  # a t's conditional: Gaussian over a gamma precision
            o = seen.reshape(b * m, 1, c).to(z.dtype)
            known = cov.reshape(b * m, c, c) * (o.mT * o)
            gap = (z.reshape(b * m, 1, c) - mu.reshape(b * m, 1, c)) * o
            fixed = torch.linalg.cholesky(known + torch.diag_embed(1 - o[:, 0]))
            q = (torch.linalg.solve_triangular(fixed, gap.mT, upper=False) ** 2).sum(
                (1, 2)
            )
            d = (shown & exists).reshape(b * m, c).sum(-1).to(z.dtype)
            v = self.dof[:, None].expand(b, m, 1).reshape(b * m)
            precision = _gamma((v + d) / 2, g) / ((v + q) / 2)
            step = step / precision.sqrt()[:, None, None]
        drawn = (filled + step * unseen).view(b, m, c)
        new = self.invert(drawn)
        if self.lattice is not None:
            new = self.lattice.snap(new)
        return torch.where(shown | ~exists, x, new.to(x.dtype))

    def _cells(
        self, low: torch.Tensor, high: torch.Tensor, counted: torch.Tensor
    ) -> torch.Tensor:
        """Log P (b, m, K) under each component of the ``counted`` discrete cells.

        ``low`` and ``high`` (b, m, c) bound each cell's interval of scores.
        """
        sd = ((self.loading**2).sum(-1) + self.noise).sqrt()[:, None]  # (b, 1, K, c)
        mu = self.mu[:, None]
        mass = log_box((low[:, :, None] - mu) / sd, (high[:, :, None] - mu) / sd)
        return torch.where(counted[:, :, None], mass, 0.0).sum(-1)

    def _gaussian(self, z: torch.Tensor, shown: torch.Tensor) -> torch.Tensor:
        """Log N (b, m, K) of each component at the ``shown`` cells of scores z."""
        on = shown[:, :, None].to(z.dtype)  # (b, ., 1, c)
        loading = self.loading[:, None] * on[..., None]
        cov = loading @ loading.mT + torch.diag_embed(
            torch.where(on.bool(), self.noise[:, None], 1.0)
        )
        centred = (z[:, :, None] - self.mu[:, None]) * on  # (b, m, K, c)
        chol = torch.linalg.cholesky(cov)
        if shown.shape[1] == 1:  # one mask for every row: one solve per component
            rhs = centred.permute(0, 2, 3, 1)[:, None]  # (b, 1, K, c, m)
            white = torch.linalg.solve_triangular(chol, rhs, upper=False)
            white = white[:, 0].permute(0, 3, 1, 2)  # (b, m, K, c)
        else:
            white = torch.linalg.solve_triangular(chol, centred[..., None], upper=False)
            white = white[..., 0]
        logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
        count = shown.sum(-1, keepdim=True).to(z.dtype)  # (b, ., 1)
        if self.dof is None:
            return -0.5 * ((white**2).sum(-1) + logdet + LOG2PI * count)
        v = self.dof[:, None]  # (b, 1, 1)
        return (
            torch.lgamma((v + count) / 2) - torch.lgamma(v / 2)
            - count / 2 * torch.log(v * math.pi) - logdet / 2
            - (v + count) / 2 * torch.log1p((white**2).sum(-1) / v)
        )  # fmt: skip

    def conditional(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells (b, 1 or m, c) given the rest."""
        rest = self.columns[:, None] & ~hidden
        return self.log_prob(x) - self.log_prob(x, rest)


@dataclass
class Mixed:
    """The equal mixture of several joints of the same rows: itself one joint.

    Its density is the average of the members' densities, so every marginal
    and conditional is still exact, whatever warps the members use.
    """

    members: list[Joint]

    @property
    def columns(self) -> torch.Tensor:
        """(b, c) column exists."""
        return self.members[0].columns

    def __getitem__(self, index: slice) -> Mixed:
        """The joints of the tasks ``index`` picks."""
        return Mixed([m[index] for m in self.members])

    def double(self) -> Mixed:
        """The same mixture in float64."""
        return Mixed([m.double() for m in self.members])

    def reach(self) -> float:
        """The widest member's reach, in scores."""
        return max(m.reach() for m in self.members)

    def grid(self, column: int, reach: float) -> torch.Tensor:
        """Every member's grid for ``column``, merged and sorted."""
        return torch.cat([m.grid(column, reach) for m in self.members], 1).sort(1)[0]

    def log_prob(
        self, x: torch.Tensor, shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Log p (b, m) of the ``shown`` cells: the log of the members' mean."""
        each = torch.stack([m.log_prob(x, shown) for m in self.members])
        return torch.logsumexp(each, 0) - math.log(len(self.members))

    def conditional(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells (b, 1 or m, c) given the rest."""
        rest = self.columns[:, None] & ~hidden
        return self.log_prob(x) - self.log_prob(x, rest)

    def sample(
        self, x: torch.Tensor, shown: torch.Tensor, g: torch.Generator
    ) -> torch.Tensor:
        """As :meth:`Joint.sample`, each row from a member drawn given its cells."""
        given = torch.stack([m.log_prob(x, shown) for m in self.members], -1)
        pick = torch.multinomial(
            torch.softmax(given, -1).flatten(0, 1), 1, generator=g
        ).view(x.shape[:2])
        drawn = torch.stack([m.sample(x, shown, g) for m in self.members])
        index = pick[None, ..., None].expand(1, *x.shape)
        return drawn.gather(0, index)[0]


POWERS = torch.linspace(0, 2, 9)  # Yeo-Johnson exponents: each maps R onto R


def yeo_johnson(
    s: torch.Tensor, power: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Yeo-Johnson map of s at exponent ``power`` in [0, 2], and its log slope."""
    up = s >= 0
    a, b = power, 2 - power
    near_a, near_b = a.abs() < 1e-6, b.abs() < 1e-6
    big = torch.log1p(s.abs())
    plus = torch.where(near_a, big, torch.expm1(a * big) / torch.where(near_a, 1.0, a))
    minus = torch.where(near_b, big, torch.expm1(b * big) / torch.where(near_b, 1.0, b))
    value = torch.where(up, plus, -minus)
    slope = torch.where(up, (a - 1) * big, (b - 1) * big)
    return value, slope


def yeo_johnson_inverse(t: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    """The s whose Yeo-Johnson map at ``power`` is t."""
    a, b = power, 2 - power
    near_a, near_b = a.abs() < 1e-6, b.abs() < 1e-6
    plus = torch.where(
        near_a,
        t.clamp_min(0),
        torch.log1p(a * t.clamp_min(0)) / torch.where(near_a, 1.0, a),
    )
    minus = torch.where(
        near_b,
        (-t).clamp_min(0),
        torch.log1p(b * (-t).clamp_min(0)) / torch.where(near_b, 1.0, b),
    )
    return torch.where(t >= 0, torch.expm1(plus), -torch.expm1(minus))


@dataclass
class Powered:
    """A joint of rows after per-column power maps, read as a joint of the raw rows.

    Each moved column is standardised by its context moments and passed through
    the Yeo-Johnson map whose exponent best makes its context values normal.
    Exponents stay in [0, 2], where the map takes the line onto the line, so
    the raw density is the inner one at the mapped row times the maps' slopes,
    and every marginal and conditional stays exact.
    """

    inner: Joint | Mixed
    mean: torch.Tensor  # (b, c) context moments of each column
    std: torch.Tensor
    power: torch.Tensor  # (b, c) exponent of each column's map
    moved: torch.Tensor  # (b, c) columns that are mapped

    @staticmethod
    def fit(
        context: torch.Tensor, observed: torch.Tensor, columns: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Each continuous column's moments and most normalising exponent (b, c)."""
        seen = (observed & columns[:, None]).to(context.dtype)
        count = seen.sum(1).clamp_min(2)
        mean = (context * seen).sum(1) / count
        std = ((((context - mean[:, None]) * seen) ** 2).sum(1) / (count - 1)).sqrt()
        std = std.clamp_min(1e-6)
        s = ((context - mean[:, None]) / std[:, None])[..., None]  # (b, n, c, 1)
        powers = POWERS.to(context)
        mapped, slope = yeo_johnson(s, powers)
        w = seen[..., None]
        centre = (mapped * w).sum(1) / count[..., None]
        spread = (((mapped - centre[:, None]) ** 2) * w).sum(1) / count[..., None]
        score = -0.5 * count[..., None] * spread.log() + (slope * w).sum(1)
        power = powers[score.argmax(-1)]
        moved = columns & ~lattice(context, observed, columns).discrete
        return mean, std, power, moved

    def map(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mapped rows (b, m, c) and each cell's log slope, zero where not moved."""
        s = (x - self.mean[:, None]) / self.std[:, None]
        value, slope = yeo_johnson(s, self.power[:, None])
        moved = self.moved[:, None]
        log = slope - self.std[:, None].log()
        return torch.where(moved, value, x), torch.where(moved, log, 0.0)

    def unmap(self, t: torch.Tensor) -> torch.Tensor:
        """Raw rows whose mapped values are t."""
        s = yeo_johnson_inverse(t, self.power[:, None])
        return torch.where(
            self.moved[:, None], self.mean[:, None] + self.std[:, None] * s, t
        )

    @property
    def columns(self) -> torch.Tensor:
        """(b, c) column exists."""
        return self.inner.columns

    def __getitem__(self, index: slice) -> Powered:
        """The joints of the tasks ``index`` picks."""
        return Powered(
            self.inner[index], self.mean[index], self.std[index],
            self.power[index], self.moved[index],
        )  # fmt: skip

    def double(self) -> Powered:
        """The same joint in float64."""
        return Powered(
            self.inner.double(), self.mean.double(), self.std.double(),
            self.power.double(), self.moved,
        )  # fmt: skip

    def reach(self) -> float:
        """The inner joint's reach, in scores."""
        return self.inner.reach()

    def grid(self, column: int, reach: float) -> torch.Tensor:
        """The inner grid for ``column``, mapped back to raw values."""
        inner = self.inner.grid(column, reach)
        full = inner.new_zeros(*inner.shape, self.mean.shape[1])
        full[..., column] = inner
        return self.unmap(full)[..., column]

    def log_prob(
        self, x: torch.Tensor, shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Log p (b, m) of the ``shown`` cells, through the maps' slopes."""
        shown = (
            self.columns[:, None] if shown is None else shown & self.columns[:, None]
        )
        t, log = self.map(x)
        return self.inner.log_prob(t, shown) + (log * shown).sum(-1)

    def conditional(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells (b, 1 or m, c) given the rest."""
        rest = self.columns[:, None] & ~hidden
        return self.log_prob(x) - self.log_prob(x, rest)

    def sample(
        self, x: torch.Tensor, shown: torch.Tensor, g: torch.Generator
    ) -> torch.Tensor:
        """As :meth:`Joint.sample`, drawn in mapped values and mapped back."""
        drawn = self.unmap(self.inner.sample(self.map(x)[0], shown, g))
        return torch.where(shown, x, drawn)


class Averaged(nn.Module):
    """A model whose joint is the mixture of ``members`` of its own joints.

    With ``shuffle``, each member sees each table's existing columns in its own
    random order, and its joint is put back in the table's order; otherwise
    members differ only by the model's own randomness (a CCAPFN body's column
    ids), which keeps its views in place. With ``powered``, every other member
    sees its continuous columns through Yeo-Johnson maps (:class:`Powered`).
    """

    def __init__(
        self, model: nn.Module, members: int, shuffle: bool, powered: bool = False
    ) -> None:
        super().__init__()
        self.model, self.members, self.shuffle = model, members, shuffle
        self.powered = powered

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int | None = None,
    ) -> Mixed:
        """The mixture of the members' joints of each table's rows."""
        fitted = Powered.fit(context, observed, columns) if self.powered else None
        joints = []
        for member in range(self.members):
            powered = fitted is not None and member % 2 == 1
            seen = context
            if powered:
                maps = Powered(None, *fitted)
                seen = torch.where(observed, maps.map(context)[0], context)
            if not self.shuffle:
                joint = self.model(seen, observed, columns, views)
            else:
                keys = torch.rand(columns.shape, device=columns.device)
                order = keys.masked_fill(~columns, math.inf).argsort(1)
                joint = self.model(
                    take(seen, order, 2), take(observed, order, 2),
                    take(columns, order, 1), views,
                ).reorder(order.argsort(1))  # fmt: skip
            joints.append(Powered(joint, *fitted) if powered else joint)
        return Mixed(joints)


def _identity_warp(last: nn.Linear) -> None:
    """Start a column MLP's last layer at the identity warp.

    Its first BINS + 4 outputs become standard normal bin masses and unit tail
    slopes; its weights start small.
    """
    nn.init.normal_(last.weight, std=0.01)
    edges = torch.linspace(-EDGE, EDGE, BINS + 1)
    normal = torch.distributions.Normal(0.0, 1.0)
    bins = normal.cdf(edges[1:]) - normal.cdf(edges[:-1])
    tails = normal.cdf(torch.tensor([-EDGE, -EDGE]))
    with torch.no_grad():
        last.bias.zero_()
        last.bias[: BINS + 2] = torch.cat([tails[:1], bins, tails[1:]]).log()
        last.bias[BINS + 2 : BINS + 4] = math.log(math.expm1(1.0))


def _warp_parameters(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bin masses (with their floor) and tail slopes from a column MLP's output."""
    mass = torch.softmax(out[..., : BINS + 2], -1)
    mass = FLOOR + (1 - (BINS + 2) * FLOOR) * mass
    return mass, nn.functional.softplus(out[..., BINS + 2 : BINS + 4]) + 0.05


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
        _identity_warp(last)
        # Spread-out means and small random loadings, so components differ.
        k = components
        with torch.no_grad():
            start = BINS + 4
            last.bias[start : start + k] = torch.randn(k) * 0.5
            last.bias[start + k : start + k + k * rank] = torch.randn(k * rank) * 0.1
            last.bias[start + k + k * rank :] = math.log(math.expm1(1.0))

    def forward(
        self,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from column tokens (b, c, d) and the context's moments (b, c).

        The context rows' representations and values are not used here; the
        signature matches AnchoredHead's.
        """
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.weight[-1].weight.dtype
            tokens = tokens.to(dtype)
            b, c, _ = tokens.shape
            k, r = self.components, self.rank
            out = self.column(tokens)
            mass, slope = _warp_parameters(out)
            rest = out[..., BINS + 4 :]
            mu = rest[..., :k].mT
            loading = rest[..., k : k + k * r].view(b, c, k, r).transpose(1, 2)
            noise = nn.functional.softplus(rest[..., k + k * r :]).mT + NOISE
            exists = columns[..., None].to(tokens.dtype)
            pooled = (tokens * exists).sum(1) / exists.sum(1)
            return Joint(
                Spline(mean.to(dtype), std.to(dtype), columns, mass, slope),
                self.weight(pooled), mu * columns[:, None],
                loading * columns[:, None, :, None], noise,
            )  # fmt: skip


JITTER = 1e-6  # the anchored head's diagonal on top of its covariances


def _posterior(
    weight: torch.Tensor,
    z: torch.Tensor,
    kappa: torch.Tensor,
    tau: torch.Tensor,
    prior: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normal-inverse-Wishart posterior means of K centres and covariances.

    Rows z (b, n, c) count towards each component with ``weight`` (b, n, K).
    The prior centre is zero with strength ``kappa`` (b, 1); the prior
    covariance is ``prior`` (b, K or 1, c, c) with strength ``tau`` (b, 1).
    Returns counts (b, K), centres (b, K, c) and covariances (b, K, c, c).
    """
    count = weight.sum(1)
    centre = torch.einsum("bnk,bnc->bkc", weight, z) / (count + kappa)[..., None]
    gap = z[:, :, None] - centre[:, None]  # (b, n, K, c)
    scatter = torch.einsum("bnk,bnkc,bnkd->bkcd", weight, gap, gap)
    scatter = (
        scatter + kappa[..., None, None] * centre[..., None] * centre[..., None, :]
    )
    cov = (scatter + tau[..., None, None] * prior) / (count + tau)[..., None, None]
    return count, centre, cov


def _gamma(shape: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Gamma(shape, 1) draws for shape >= 1 (Marsaglia and Tsang 2000)."""
    d = shape - 1 / 3
    c = 1 / torch.sqrt(9 * d)
    out = torch.full_like(shape, math.nan)
    while bool(out.isnan().any()):
        x = torch.randn(
            shape.shape, generator=g, dtype=shape.dtype, device=shape.device
        )
        u = torch.rand(shape.shape, generator=g, dtype=shape.dtype, device=shape.device)
        v = (1 + c * x) ** 3
        keep = (v > 0) & (
            torch.log(u) < 0.5 * x**2 + d - d * v + d * torch.log(v.clamp_min(1e-30))
        )
        out = torch.where(out.isnan() & keep, d * v, out)
    return out


def _condition(
    z: torch.Tensor, seen: torch.Tensor, centre: torch.Tensor, cov: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unseen scores at their conditional means under N(centre, cov), and spreads.

    Rows z (b, n, c) come back filled, with the fills' conditional covariances
    (b, n, c, c); seen scores keep their values and get zero rows and columns.
    """
    o = seen.to(z.dtype)
    known = cov[:, None] * (o[..., :, None] * o[..., None, :])
    chol = torch.linalg.cholesky(known + torch.diag_embed(1 - o))
    gap = ((z - centre[:, None]) * o)[..., None]
    white = torch.linalg.solve_triangular(chol, gap, upper=False)
    # Sigma_OO^-1 (z_O - mu_O); two triangular solves, as Kaggle's T4 build has
    # no cholesky_solve kernel
    solved = torch.linalg.solve_triangular(chol.mT, white, upper=True)[..., 0]
    filled = centre[:, None] + (cov[:, None] @ solved[..., None])[..., 0]
    across = cov[:, None] * o[..., None, :]  # Sigma_{., O}
    white = torch.linalg.solve_triangular(chol, across.mT, upper=False)
    rest = cov[:, None] - white.mT @ white
    unseen = 1 - o
    return filled, rest * (unseen[..., :, None] * unseen[..., None, :])


def _masked_gaussian(
    z: torch.Tensor, seen: torch.Tensor, centre: torch.Tensor, cov: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each row's log density under each of K Gaussians, over its seen cells.

    Rows z (b, n, c) with ``seen`` (b, n, c) against components N(centre (b, K,
    c), cov (b, K, c, c)). Returns the log densities (b, n, K), the rows with
    unseen cells at their conditional means under each component (b, n, K, c),
    and those fills' conditional covariances (b, n, K, c, c), zero on seen
    cells: the E-step of EM with missing data (ESL 8.5, 9.6).
    """
    o = seen.to(z.dtype)[:, :, None]  # (b, n, 1, c)
    known = cov[:, None] * (o[..., :, None] * o[..., None, :])
    chol = torch.linalg.cholesky(known + torch.diag_embed(1 - o))
    gap = (z[:, :, None] - centre[:, None]) * o  # (b, n, K, c)
    white = torch.linalg.solve_triangular(chol, gap[..., None], upper=False)
    logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    log = -0.5 * (o.sum(-1) * LOG2PI + logdet + (white[..., 0] ** 2).sum(-1))
    solved = torch.linalg.solve_triangular(chol.mT, white, upper=True)
    filled = centre[:, None] + (cov[:, None] @ solved)[..., 0]
    filled = torch.where(o > 0, z[:, :, None], filled)
    across = torch.linalg.solve_triangular(
        chol, (cov[:, None] * o[..., None, :]).mT, upper=False
    )  # L^-1 Sigma_{O, .}
    unseen = 1 - o
    spread = (cov[:, None] - across.mT @ across) * (
        unseen[..., :, None] * unseen[..., None, :]
    )
    return log, filled, spread


def _diagonal_log(
    z: torch.Tensor, seen: torch.Tensor, centre: torch.Tensor, logvar: torch.Tensor
) -> torch.Tensor:
    """Each row's log density (b, n, K) under K diagonal Gaussians, seen cells only."""
    gap = z[:, :, None] - centre[:, None]  # (b, n, K, c)
    cell = -0.5 * (LOG2PI + logvar[:, None] + gap**2 / logvar.exp()[:, None])
    return (cell * seen[:, :, None]).sum(-1)


def _rescaled(
    cov: torch.Tensor, stretch: torch.Tensor, on: torch.Tensor, floor: float
) -> torch.Tensor:
    """Covariances (b, K, c, c) with column j's variance times exp(stretch_j).

    Correlations are kept; padded columns (``on`` (b, c) zero) become unit and
    independent, and every diagonal gets ``floor``.
    """
    scale = (stretch / 2).exp() * on[:, None] + (1 - on[:, None])
    square = on[:, None, :, None] * on[:, None, None, :]
    eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
    outside = torch.diag_embed(1 - on)[:, None]
    return (
        cov * scale[..., :, None] * scale[..., None, :] * square + outside + floor * eye
    )


def _tilted_moments(
    share: torch.Tensor,
    filled: torch.Tensor,
    spread: torch.Tensor,
    kappa: torch.Tensor,
    tau: torch.Tensor,
    width: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centres (b, K, c) and covariances (b, K, c, c) from completed rows.

    The M-step of EM with missing data: rows filled under each component, with
    their fills' covariances ``spread``, weighted by ``share`` (b, n, K); centres
    shrunk towards zero with strength ``kappa`` and covariances towards
    ``width`` times the identity with strength ``tau``, as a normal-inverse-
    Wishart prior would (each (b, 1, 1)).
    """
    count = share.sum(1)[..., None]  # (b, K, 1)
    centre = torch.einsum("bnk,bnkc->bkc", share, filled) / (count + kappa)
    gap = filled - centre[:, None]
    scatter = torch.einsum("bnk,bnkc,bnkd->bkcd", share, gap, gap)
    scatter = scatter + torch.einsum("bnk,bnkcd->bkcd", share, spread)
    eye = torch.eye(filled.shape[-1], dtype=filled.dtype, device=filled.device)
    prior = kappa[..., None] * centre[..., :, None] * centre[..., None, :]
    cov = (scatter + prior + (tau * width)[..., None] * eye) / (count + tau)[..., None]
    return centre, cov


def _gaussian_em(
    z: torch.Tensor,
    seen: torch.Tensor,
    weight: torch.Tensor,
    kappa: torch.Tensor,
    tau: torch.Tensor,
    steps: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One NIW-regularised Gaussian of rows with unseen scores, by EM.

    Rows z (b, n, c), ``seen`` where observed, count with ``weight`` (b, n).
    The prior centre is zero with strength ``kappa`` (b, 1), the prior
    covariance the identity with strength ``tau`` (b, 1). Returns the centre
    (b, c), covariance (b, c, c), the rows filled at their conditional means
    and those fills' conditional covariances (b, n, c, c). With every score
    seen, the first step is the exact posterior and the rest change nothing.
    """
    b, _, c = z.shape
    w = weight[..., None]
    o = seen.to(z.dtype)
    eye = torch.eye(c, dtype=z.dtype, device=z.device)
    count = weight.sum(1, keepdim=True)  # (b, 1)
    centre = (w * o * z).sum(1) / ((w * o).sum(1) + kappa)
    cov = eye.expand(b, c, c)
    for _ in range(steps):
        filled, extra = _condition(z, seen, centre, cov)
        centre = (w * filled).sum(1) / (count + kappa)
        gap = filled - centre[:, None]
        scatter = torch.einsum("bn,bnc,bnd->bcd", weight, gap, gap)
        scatter = scatter + (weight[..., None, None] * extra).sum(1)
        scatter = scatter + kappa[..., None] * centre[:, :, None] * centre[:, None]
        cov = (scatter + tau[..., None] * eye) / (count + tau)[..., None]
    filled, extra = _condition(z, seen, centre, cov)
    return centre, cov, filled, extra


def _responsibility(
    z: torch.Tensor, logit: torch.Tensor, centre: torch.Tensor, cov: torch.Tensor
) -> torch.Tensor:
    """Each row's posterior split (b, n, K) across the components."""
    chol = torch.linalg.cholesky(cov)
    gap = (z[:, None] - centre[:, :, None]).mT  # (b, K, c, n)
    white = torch.linalg.solve_triangular(chol, gap, upper=False)
    logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    log = logit[..., None] - 0.5 * ((white**2).sum(-2) + logdet[..., None])
    return torch.softmax(log, 1).mT


class AnchoredHead(nn.Module):
    """Components from a soft split of the context rows, then regularised EM.

    Column tokens give each column's warp. Fixed orthogonal slots, shifted by
    a summary of the table and mapped to queries, attend over the context
    rows' representations, so each row is split across the K components
    once, for every column. Each component is then the normal-inverse-Wishart
    posterior mean given its rows' warped values: a weighted mean and
    covariance, shrunk towards zero and towards the context's overall
    covariance by strengths read from the tokens. ``steps`` exact EM iterations
    refine the split. Rows with a missing cell stay out of the moments.
    """

    def __init__(
        self, d: int, components: int = 4, steps: int = 2, warps: bool = True
    ) -> None:
        super().__init__()
        self.components, self.steps = components, steps
        if warps:
            self.column = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Linear(2 * d, BINS + 4),
            )
            _identity_warp(self.column[-1])
        # Fixed orthogonal slots, at the scale of a token: they only need to differ,
        # and the learned query map can send them to any K questions.
        basis, _ = torch.linalg.qr(torch.randn(d, components))
        self.register_buffer("slots", basis.T * math.sqrt(d))
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.sharpness = nn.Parameter(torch.tensor(math.log(5.0)))
        # Strengths: kappa (centres), tau (component covariances), tau0 (the
        # overall covariance) and alpha (weights), starting at 1, 4, 1 and 1.
        self.prior = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        with torch.no_grad():
            self.prior[-1].weight.mul_(0.01)
            start = torch.tensor([1.0, 4.0, 1.0, 1.0])
            self.prior[-1].bias.copy_(start.expm1().log())

    def forward(
        self,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from the context's column tokens and rows.

        ``tokens`` (b, c, d) are the summary row's, ``rows`` (b, n, c, d) the
        context rows' representations; ``context`` (b, n, c) holds the values,
        ``observed`` marks them, and ``mean``, ``std`` (b, c) are their moments.
        Each column's token gives its warp.
        """
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            mass, slope = _warp_parameters(self.column(tokens.to(dtype)))
            marginal = Spline(mean.to(dtype), std.to(dtype), columns, mass, slope)
            return self.fit(marginal, tokens, rows, context, observed)

    def fit(
        self,
        marginal: Spline | Bars,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
    ) -> Joint:
        """The Joint of the given marginals and a mixture over their scores."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            tokens, rows = tokens.to(dtype), rows.to(dtype)
            columns = marginal.columns
            b, _, c = context.shape
            z = marginal(context)[0].to(dtype)
            on = columns.to(dtype)
            pooled = (tokens * on[..., None]).sum(1) / on.sum(1, keepdim=True)
            kappa, tau, tau0, alpha = (
                nn.functional.softplus(self.prior(pooled)) + 0.01
            ).split(1, -1)
            held = (observed & columns[:, None]).to(dtype)
            complete = ((observed | ~columns[:, None]).all(-1) & observed.any(-1)).to(
                dtype
            )[..., None]
            row = (rows * held[..., None]).sum(2) / held.sum(2).clamp_min(1)[..., None]
            queries = self.query(self.slots + pooled[:, None])  # (b, K, d)
            logits = torch.einsum("bkd,bnd->bnk", queries, self.key(row))
            weight = complete * torch.softmax(
                logits * self.sharpness.exp() / math.sqrt(rows.shape[-1]), -1
            )
            square = on[:, None, :, None] * on[:, None, None, :]
            outside = torch.diag_embed(1 - on)[:, None]
            eye = torch.eye(c, dtype=dtype, device=z.device)
            _, _, overall = _posterior(complete, z, kappa, tau0, eye.expand(b, 1, c, c))
            overall = overall * square + outside
            k = self.components
            for step in range(self.steps + 1):
                count, centre, cov = _posterior(weight, z, kappa, tau, overall)
                cov = cov * square + outside + NOISE * eye
                logit = (
                    (count + alpha) / (count.sum(-1, keepdim=True) + k * alpha)
                ).log()
                if step < self.steps:
                    weight = complete * _responsibility(z, logit, centre, cov)
            loading = torch.linalg.cholesky(cov) * on[:, None, :, None]
            noise = torch.full_like(centre, JITTER)
            return Joint(marginal, logit, centre * on[:, None], loading, noise)


def _restrict(
    cov: torch.Tensor, rank: int, on: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Covariances (b, K, c, c) cut to ``rank`` directions plus a diagonal.

    Returns loadings (b, K, c, rank) and diagonal variances (b, K, c). Rank 0
    keeps the diagonal alone, so each component's cells are independent. The
    directions are each covariance's top eigenvectors, taken without gradient;
    the variance along them and the diagonal left over keep theirs. Padded
    columns, where ``on`` (b, c) is zero, get no loading and variance 1.
    """
    square = on[:, None, :, None] * on[:, None, None, :]
    real = cov * square
    b, k, c, _ = cov.shape
    if rank == 0:
        loading = real.new_zeros(b, k, c, 0)
    else:
        with torch.no_grad():
            vectors = torch.linalg.eigh(real)[1][..., -rank:]
        inner = vectors.mT @ real @ vectors
        eye = torch.eye(rank, dtype=cov.dtype, device=cov.device)
        loading = vectors @ torch.linalg.cholesky(inner + NOISE * eye)
    diagonal = torch.diagonal(real, dim1=-2, dim2=-1)
    noise = (diagonal - (loading**2).sum(-1)).clamp_min(NOISE)
    noise = torch.where(on[:, None] > 0, noise, 1.0)
    return loading * on[:, None, :, None], noise


class PopulationHead(nn.Module):
    """A table's joint as M atoms, each (nearly) a product over its cells.

    The anchored head's recipe with any number of atoms. M slots, drawn afresh
    for each table from a learned Gaussian, become queries that split every
    context row across the atoms by a softmax over atoms: the E-step of a latent
    class model. Each atom is the normal-inverse-Wishart posterior mean of its
    rows' warped values (the M-step), with its covariance cut to a diagonal, or
    a diagonal plus its top ``rank`` directions (a mixture of factor analysers).
    ``steps`` exact EM iterations refine the split. Because the slots are
    random, the number of atoms is free at inference, and redrawing them draws
    another population.
    """

    def __init__(self, d: int, atoms: int = 64, rank: int = 0, steps: int = 2) -> None:
        super().__init__()
        self.atoms, self.rank, self.steps = atoms, rank, steps
        self.column = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, BINS + 4)
        )
        _identity_warp(self.column[-1])
        self.slot_mean = nn.Parameter(torch.zeros(d))
        self.slot_scale = nn.Parameter(torch.ones(d))
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.sharpness = nn.Parameter(torch.tensor(math.log(5.0)))
        # kappa (centres), tau (atom covariances), tau0 (the overall covariance)
        # and alpha (weights), starting at 1, 4, 1 and 1 as in the anchored head.
        self.prior = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        with torch.no_grad():
            self.prior[-1].weight.mul_(0.01)
            start = torch.tensor([1.0, 4.0, 1.0, 1.0])
            self.prior[-1].bias.copy_(start.expm1().log())

    def forward(
        self,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from the context's column tokens and rows, as AnchoredHead's."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            mass, slope = _warp_parameters(self.column(tokens.to(dtype)))
            marginal = Spline(mean.to(dtype), std.to(dtype), columns, mass, slope)
            return self.fit(marginal, tokens, rows, context, observed)

    def fit(
        self,
        marginal: Spline | Bars,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
    ) -> Joint:
        """The Joint of the given marginals and M atoms over their scores."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            tokens, rows = tokens.to(dtype), rows.to(dtype)
            columns = marginal.columns
            b, _, c = context.shape
            d = tokens.shape[-1]
            z = marginal(context)[0].to(dtype)
            on = columns.to(dtype)
            pooled = (tokens * on[..., None]).sum(1) / on.sum(1, keepdim=True)
            kappa, tau, tau0, alpha = (
                nn.functional.softplus(self.prior(pooled)) + 0.01
            ).split(1, -1)
            held = (observed & columns[:, None]).to(dtype)
            complete = ((observed | ~columns[:, None]).all(-1) & observed.any(-1)).to(
                dtype
            )[..., None]
            row = (rows * held[..., None]).sum(2) / held.sum(2).clamp_min(1)[..., None]
            noise = torch.randn(b, self.atoms, d, dtype=dtype, device=z.device)
            slots = self.slot_mean + self.slot_scale * noise
            queries = self.query(slots + pooled[:, None])  # (b, M, d)
            logits = torch.einsum("bkd,bnd->bnk", queries, self.key(row))
            weight = complete * torch.softmax(
                logits * self.sharpness.exp() / math.sqrt(d), -1
            )
            square = on[:, None, :, None] * on[:, None, None, :]
            outside = torch.diag_embed(1 - on)[:, None]
            eye = torch.eye(c, dtype=dtype, device=z.device)
            _, _, overall = _posterior(complete, z, kappa, tau0, eye.expand(b, 1, c, c))
            overall = overall * square + outside
            for step in range(self.steps + 1):
                count, centre, cov = _posterior(weight, z, kappa, tau, overall)
                loading, spread = _restrict(cov, self.rank, on)
                logit = (
                    (count + alpha) / (count.sum(-1, keepdim=True) + self.atoms * alpha)
                ).log()
                if step < self.steps:
                    shaped = loading @ loading.mT + torch.diag_embed(spread)
                    weight = complete * _responsibility(z, logit, centre, shaped)
            return Joint(marginal, logit, centre * on[:, None], loading, spread)


class _AtomMix(nn.Module):
    """Atom-cell tokens (b, M, c, d) attend to the other atoms' in their column."""

    def __init__(self, d: int, heads: int = 4) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.attend = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        with torch.no_grad():  # each layer starts as the identity
            self.attend.out_proj.weight.zero_()
            self.attend.out_proj.bias.zero_()
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, m, c, d = x.shape
        h = self.norms[0](x).transpose(1, 2).reshape(b * c, m, d)
        h = self.attend(h, h, h, need_weights=False)[0]
        x = x + h.view(b, c, m, d).transpose(1, 2)
        return x + self.mlp(self.norms[1](x))


class AtomHead(nn.Module):
    """A table's joint as M atoms the network writes, each a product over cells.

    M learned slots enter the body as rows whose cells are all unknown: each
    cell's token is the body's masked token plus the slot and the column's
    identity, and through every layer it attends across its own atom's cells
    and to the context rows of its column, as a held-out row's cells do (see
    :meth:`JointPFN.forward`). Each final atom-cell token gives a mean and a
    variance on the column's warped scale, so atoms' cells are independent
    given the atom; the atom tokens' average gives its weight. Column tokens
    give the warps, as in the other heads. Each atom is written blind to the
    others, and nothing makes them compete for rows: trained, they collapse
    onto one product, the independence model (see CensusHead).
    """

    def __init__(self, d: int, atoms: int = 64) -> None:
        super().__init__()
        self.atoms = atoms
        self.column = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, BINS + 4)
        )
        _identity_warp(self.column[-1])
        self.slots = nn.Parameter(torch.randn(atoms, d) * 0.5)
        self.cell = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2)
        )
        self.share = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        with torch.no_grad():  # atoms start as N(0, 1): the warped marginals alone
            self.cell[-1].weight.mul_(0.1)
            self.cell[-1].bias.copy_(torch.tensor([0.0, math.log(math.expm1(1.0))]))

    def forward(
        self,
        tokens: torch.Tensor,
        atoms: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from column tokens (b, c, d) and atom-cell tokens (b, M, c, d)."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.share[-1].weight.dtype
            tokens, atoms = tokens.to(dtype), atoms.to(dtype)
            mass, slope = _warp_parameters(self.column(tokens))
            marginal = Spline(mean.to(dtype), std.to(dtype), columns, mass, slope)
            out = self.cell(atoms)  # (b, M, c, 2)
            on = columns[:, None].to(dtype)
            mu = out[..., 0] * on
            noise = torch.where(
                on > 0, nn.functional.softplus(out[..., 1]) + NOISE, 1.0
            )
            pooled = (atoms * on[..., None]).sum(2) / on.sum(2, keepdim=True)
            b, k, c = mu.shape
            return Joint(
                marginal, self.share(pooled)[..., 0], mu, mu.new_zeros(b, k, c, 0),
                noise,
            )  # fmt: skip


class CensusHead(nn.Module):
    """A table's census: M atoms, each a product over cells, by neural EM.

    The latent class model fitted by EM, with the network inside the M-step
    (neural EM, Greff, van Steenkiste and Schmidhuber 2017), amortised across
    tables. The atoms start at M context rows drawn at random, EM's classic
    starting values (ESL 14.3.6), each cell a normal of a bandwidth read from
    the table. Each E-step splits every context row across the atoms by its
    exact likelihood under each, over its observed cells only, so atoms
    compete for rows and missing cells are exact. Each M-step takes each
    atom's weighted moments, cell by cell, shrunk towards the bandwidth as a
    conjugate prior would, then lets the network correct its centre, spread
    and weight: the atom's token gathers the tokens of the rows it owns, and
    after every step the atoms attend to one another within each column. The
    corrections start at zero, so the untrained head is plain EM from a
    random start. Column tokens give the warps, as in the other heads.

    With ``tilt`` each atom is a full-covariance Gaussian, a tilted cluster:
    the E-step scores each row's seen cells under the atom's marginal on
    them, and the M-step completes each row's unseen cells by their
    conditional means and covariances under the atom, as EM with missing data
    does, so the weighted scatter stays positive definite. Its shrinkage is
    the normal-inverse-Wishart one towards the bandwidth times the identity,
    and the network's stretch rescales each column of an atom while keeping
    its correlations.

    Without ``warps`` the marginals come from outside, as TabPFN's bar
    distributions in TabJoint, through ``fit``. With ``tails`` every atom is a
    multivariate t with the same scale matrix and one tail weight per table,
    read from the column tokens and starting near the Gaussian, so a near-exact
    relation's outlying rows keep some probability (the t-kernel head's
    finding); EM still fits Gaussian moments, and the network's corrections
    absorb the difference. ``floor`` is the least variance a tilted atom gives
    any column, in normal scores: the default NOISE, a standard deviation of
    0.01, costs near-exact relations dearly (results/tabjoint_longer); JITTER
    lets them be as thin as the rows show.
    """

    def __init__(
        self,
        d: int,
        atoms: int = 64,
        steps: int = 2,
        tilt: bool = False,
        warps: bool = True,
        tails: bool = False,
        floor: float = NOISE,
    ) -> None:
        super().__init__()
        self.atoms, self.steps, self.tilt, self.floor = atoms, steps, tilt, floor
        if warps:
            self.column = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Linear(2 * d, BINS + 4),
            )
            _identity_warp(self.column[-1])
        self.tails = None
        if tails:
            self.tails = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            with torch.no_grad():
                self.tails[-1].weight.mul_(0.01)
                self.tails[-1].bias.fill_(math.log(26.0))
        # kappa (centres towards 0), tau and the bandwidth h^2 (spreads), and
        # alpha (weights), starting at 0.5, 1, 0.25 and 1.
        self.prior = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        with torch.no_grad():
            self.prior[-1].weight.mul_(0.01)
            start = torch.tensor([0.5, 1.0, 0.25, 1.0])
            self.prior[-1].bias.copy_(start.expm1().log())
        self.seed = nn.Parameter(torch.randn(atoms, d) * 0.02)
        self.value = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.update = nn.Sequential(
            nn.Linear(2 * d + 3, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.norm = nn.LayerNorm(d)
        self.meet = nn.ModuleList(_AtomMix(d) for _ in range(steps + 1))
        self.cell = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.share = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        with torch.no_grad():  # corrections start at zero: plain EM
            for last in (self.update[-1], self.cell[-1], self.share[-1]):
                last.weight.zero_()
                last.bias.zero_()

    def forward(
        self,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from the context's column tokens and rows, as AnchoredHead's."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            mass, slope = _warp_parameters(self.column(tokens.to(dtype)))
            marginal = Spline(mean.to(dtype), std.to(dtype), columns, mass, slope)
            return self.fit(marginal, tokens, rows, context, observed)

    def fit(
        self,
        marginal: Spline | Bars,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
    ) -> Joint:
        """The Joint of the given marginals and the census EM fits to the context."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            tokens, rows = tokens.to(dtype), rows.to(dtype)
            columns = marginal.columns
            z = marginal(context)[0].to(dtype)
            on = columns.to(dtype)
            held = (observed & columns[:, None]).to(dtype)  # (b, n, c)
            z = z * held
            valid = held.amax(-1)  # (b, n)
            pooled = (tokens * on[..., None]).sum(1) / on.sum(1, keepdim=True)
            kappa, tau, width, alpha = (
                nn.functional.softplus(self.prior(pooled)) + 0.01
            )[:, None].split(1, -1)  # each (b, 1, 1)
            b, _, c = z.shape
            atoms, mu = self._start(z, rows, valid)
            logvar = width.log().expand(b, self.atoms, c)
            cov = torch.diag_embed(width.expand(b, self.atoms, c))
            logit = torch.zeros(b, self.atoms, dtype=dtype, device=z.device)
            values = self.value(rows)  # (b, n, c, d)
            for meet in self.meet:
                if self.tilt:
                    log, filled, spread = _masked_gaussian(z, held, mu, cov)
                else:
                    log = _diagonal_log(z, held, mu, logvar)
                share = torch.softmax(logit[:, None] + log, -1) * valid[..., None]
                owned = share[..., None] * held[:, :, None]  # (b, n, M, c)
                weight = owned.sum(1)  # (b, M, c)
                if self.tilt:
                    centre, cov = _tilted_moments(
                        share, filled, spread, kappa, tau, width
                    )
                    var = torch.diagonal(cov, dim1=-2, dim2=-1)
                else:
                    centre = (owned * z[:, :, None]).sum(1) / (weight + kappa)
                    scatter = (owned * (z[:, :, None] - centre[:, None]) ** 2).sum(1)
                    var = (scatter + kappa * centre**2 + tau * width) / (weight + tau)
                gathered = torch.einsum("bnmc,bncd->bmcd", owned, values)
                gathered = gathered / weight.clamp_min(1e-6)[..., None]
                stats = torch.stack([centre, var.log(), weight.log1p()], -1)
                atoms = atoms + self.update(
                    torch.cat([self.norm(atoms), gathered, stats], -1)
                )
                atoms = meet(atoms)
                shift, stretch = self.cell(atoms).unbind(-1)
                mu = (centre + shift) * on[:, None]
                logvar = torch.where(
                    on[:, None] > 0, (var + NOISE).log() + stretch, 0.0
                )
                if self.tilt:
                    cov = _rescaled(cov, stretch, on, self.floor)
                logit = self._weights(atoms, on, share.sum(1), alpha)
            if self.tilt:
                loading = torch.linalg.cholesky(cov) * on[:, None, :, None]
                dof = None if self.tails is None else 2 + self.tails(pooled).exp()
                noise = torch.full_like(mu, JITTER)
                return Joint(marginal, logit, mu, loading, noise, dof=dof)
            empty = mu.new_zeros(b, self.atoms, c, 0)
            return Joint(marginal, logit, mu, empty, logvar.exp() + NOISE)

    def _weights(
        self,
        atoms: torch.Tensor,
        on: torch.Tensor,
        mass: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Atom log weights (b, M): each atom's rows plus alpha, corrected."""
        pooled = (atoms * on[:, None, :, None]).sum(2) / on.sum(1)[:, None, None]
        logit = (mass + alpha[..., 0]).log() + self.share(pooled)[..., 0]
        return logit - logit.logsumexp(-1, keepdim=True)

    def _start(
        self, z: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Atom tokens (b, M, c, d) and centres (b, M, c) at M random context rows.

        Drawn without repeats while the table has enough rows, cycling after.
        """
        b, n, c = z.shape
        keys = torch.rand(b, n, dtype=z.dtype, device=z.device) + 2 * (1 - valid)
        order = keys.argsort(1)
        count = valid.sum(1, keepdim=True).long()
        index = order.gather(1, torch.arange(self.atoms, device=z.device) % count)
        atoms = rows.gather(1, index[..., None, None].expand(-1, -1, c, rows.shape[-1]))
        mu = z.gather(1, index[..., None].expand(-1, -1, c))
        return atoms + self.seed[None, :, None], mu


class KernelHead(nn.Module):
    """One Gaussian per context row: manifold Parzen windows on normal scores.

    Row i's kernel sits at its warped values, pulled towards the context's
    overall centre by a shrinkage a in (0, 1); its covariance is the scatter
    of row i's soft neighbourhood about it, shrunk towards the overall
    covariance and scaled by a bandwidth for the row and one for each column,
    as a product kernel would (Vincent and Bengio 2003, with the
    neighbourhoods, shrinkage and bandwidths read from the context, as in
    Bengio, Larochelle and Vincent 2006). a = 0 with the overall covariance
    is one Gaussian, the copula; a near 1 with small kernels is a kernel
    density estimate. Neighbourhoods weigh distance on the scores against
    learned attention between the rows' representations, and leave each row
    out of its own. Every row with an observed cell is a kernel; row
    weights are learned. A row's missing scores sit at their conditional
    means under the overall Gaussian, fitted by EM (Dempster, Laird and Rubin
    1977), and their conditional covariance widens its kernel and its
    neighbours' scatter. The conditional of this joint given some cells is a
    softmax over the context rows: attention whose denominator is the
    marginal.

    With ``select_steps`` set, each column's bandwidth is instead chosen at
    fit time from the context alone: the widths that maximise the context
    rows' leave-one-out likelihood (Habbema, Hermans and van den Broek 1974;
    Duin 1976), each row scored under the other rows' kernels rebuilt without
    it in their neighbourhoods, and its exact duplicates left out, where the
    criterion has no maximum. The learned widths are the starting point.

    The table-level settings are power laws in the number of rows n: each is
    read at RATE_ROWS and moves with log n at a slope read from the context,
    and the bandwidth also falls at the kernel estimator's own rate,
    n^(-2/(c+4)) in variance for c columns (Silverman 1986), so a head trained
    on small contexts keeps narrowing its kernels on larger ones.

    ``simple=True`` is the head the ablation leaves (results/ablation): kernels
    sit at the rows' own scores with no pull to the centre, rows weigh
    equally, the settings have no slope in n beyond the estimator's own rate,
    and each kernel is a multivariate t whose degrees of freedom are read from
    the pooled columns. The t keeps every marginal and conditional exact (its
    conditional is again a t) and gives near-exact relations the heavy tails
    the headroom test found they need. ``centre=True`` puts the pull towards
    the centre back: without it, kernels can't merge into one Gaussian on a
    table that is one (results/tabjoint_simple).
    """

    def __init__(
        self, d: int, warps: bool = True, simple: bool = False, centre: bool = False
    ) -> None:
        super().__init__()
        self.simple, self.centre = simple, centre
        if warps:
            self.column = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Linear(2 * d, BINS + 4),
            )
            _identity_warp(self.column[-1])
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.row = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))  # weight, bandwidth
        self.shape = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))  # per column
        self.select_steps = 0  # fit-time bandwidth selection, off unless set
        if simple:  # t kernels' degrees of freedom less two, by table: 26 to start
            self.tails = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        # Per table: kappa (centre), tau0 (overall covariance) and tau (local
        # covariance) strengths, the centre shrinkage a, the bandwidth and the
        # reach of a neighbourhood in mean squared score per column.
        self.prior = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6))
        self.rate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6))  # slopes in log n
        with torch.no_grad():
            heads = (self.query, self.key, self.row, self.prior, self.rate)
            for layer in (head[-1] for head in heads):
                layer.weight.mul_(0.01)
            self.row[-1].bias.zero_()
            self.rate[-1].bias.zero_()
            self.shape[-1].weight.zero_()  # every column's bandwidth starts at one
            self.shape[-1].bias.zero_()
            if simple:
                self.tails[-1].weight.mul_(0.01)
                self.tails[-1].bias.fill_(math.log(26.0))
            positive = torch.tensor([1.0, 1.0, 4.0]).expm1().log()
            shrink, bandwidth, reach = math.log(0.9 / 0.1), math.log(0.5), math.log(0.1)
            self.prior[-1].bias.copy_(
                torch.cat([positive, torch.tensor([shrink, bandwidth, reach])])
            )
        if simple:  # read at the reference size only; kept to load checkpoints
            self.rate.requires_grad_(False)

    def forward(
        self,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        columns: torch.Tensor,
    ) -> Joint:
        """A Joint from the context's column tokens and rows, as AnchoredHead's."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            mass, slope = _warp_parameters(self.column(tokens.to(dtype)))
            marginal = Spline(mean.to(dtype), std.to(dtype), columns, mass, slope)
            return self.fit(marginal, tokens, rows, context, observed)

    def fit(
        self,
        marginal: Spline | Bars,
        tokens: torch.Tensor,
        rows: torch.Tensor,
        context: torch.Tensor,
        observed: torch.Tensor,
    ) -> Joint:
        """The Joint of the given marginals and one kernel per complete row."""
        with torch.autocast(tokens.device.type, enabled=False):
            dtype = self.prior[-1].weight.dtype
            tokens, rows = tokens.to(dtype), rows.to(dtype)
            columns = marginal.columns
            b, n, c = context.shape
            z = marginal(context)[0].to(dtype)
            on = columns.to(dtype)
            pooled = (tokens * on[..., None]).sum(1) / on.sum(1, keepdim=True)
            held = (observed & columns[:, None]).to(dtype)
            alive = held.any(-1)  # rows with any observed cell get a kernel
            size = torch.log(alive.sum(1, keepdim=True).to(dtype) / RATE_ROWS)
            raw = self.prior(pooled)
            if not self.simple:
                raw = raw + self.rate(pooled) * size
            kappa, tau0, tau = (nn.functional.softplus(raw[:, :3]) + 0.01).split(1, -1)
            shrink = torch.sigmoid(raw[:, 3:4])[..., None]  # (b, 1, 1)
            bandwidth, reach = raw[:, 4:].exp().split(1, -1)
            bandwidth = bandwidth * torch.exp(-2 * size / (on.sum(1, keepdim=True) + 4))
            row = (rows * held[..., None]).sum(2) / held.sum(2).clamp_min(1)[..., None]
            square = on[:, None, :, None] * on[:, None, None, :]
            outside = torch.diag_embed(1 - on)[:, None]
            eye = torch.eye(c, dtype=dtype, device=z.device)
            seen = observed | ~columns[:, None]
            centre, overall, z, extra = _gaussian_em(
                z, seen, alive.to(dtype), kappa, tau0
            )
            centre, overall = centre[:, None], overall[:, None] * square + outside

            apart = z[:, None] - z[:, :, None]  # (b, i, j, c): row j's less row i's
            gap = (apart**2).sum(-1) / on.sum(1)[:, None, None]
            attend = torch.einsum("bid,bjd->bij", self.query(row), self.key(row))
            logits = attend / math.sqrt(rows.shape[-1]) - gap / (2 * reach[..., None])
            alone = torch.eye(n, dtype=torch.bool, device=z.device)
            near = torch.softmax(
                logits.masked_fill(alone | ~alive[:, None], -math.inf), -1
            )
            # Spread of the neighbours about row i, as a weighted sum of outer
            # products: positive semidefinite in floating point, where expanding it
            # into second moments cancels and goes indefinite along sharp relations.
            scatter = torch.einsum("bij,bijc,bijd->bicd", near, apart, apart)
            scatter = scatter + (near @ extra.flatten(2)).view(b, n, c, c)
            weight_logit, spread = self.row(row).unbind(-1)
            if self.simple:
                weight_logit = torch.zeros_like(weight_logit)
            kernels = _Kernels(
                on, overall, tau[..., None, None], NOISE * eye,
                (bandwidth * spread.exp())[..., None, None],
            )  # fmt: skip
            pulled = not self.simple or self.centre
            middle = centre + shrink * (z - centre) if pulled else z
            logit = weight_logit.masked_fill(~alive, -math.inf)
            width = self.shape(tokens)[..., 0]
            if self.select_steps:
                complete = (observed | ~columns[:, None]).all(-1).all(0)
                width = _select_widths(
                    kernels, width, z, near, apart, scatter, extra, middle, logit,
                    alive, complete, self.select_steps,
                )  # fmt: skip
            cov = kernels.covariance(width, scatter, (near**2).sum(-1), extra)
            loading = torch.linalg.cholesky(cov) * on[:, None, :, None]
            noise = torch.full_like(middle, JITTER)
            dof = 2 + self.tails(pooled).exp() if self.simple else None
            return Joint(marginal, logit, middle * on[:, None], loading, noise, dof=dof)


@dataclass
class _Kernels:
    """The kernel head's per-table settings, for building kernel covariances."""

    on: torch.Tensor  # (b, c) existing columns
    overall: torch.Tensor  # (b, 1, c, c)
    tau: torch.Tensor  # (b, 1, 1, 1) the local scatter's shrinkage strength
    floor: torch.Tensor  # (c, c) the variance floor
    scale: torch.Tensor  # (b, n, 1, 1) each row's bandwidth

    def covariance(
        self,
        width: torch.Tensor,
        scatter: torch.Tensor,
        squares: torch.Tensor,
        extra: torch.Tensor,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Kernel covariances (b, m, c, c) from each kernel's neighbourhood.

        ``width`` (b, c) is each column's log bandwidth, ``scatter`` (b, m, c, c)
        each neighbourhood's spread, ``squares`` (b, m) its sum of squared
        weights and ``extra`` the imputed cells' covariance.
        """
        count = 1 / squares[..., None, None]  # effective neighbours
        local = (count * scatter + self.tau * self.overall) / (count + self.tau)
        stretch = torch.exp(width / 2) * self.on + (1 - self.on)
        local = local * stretch[:, None, :, None] * stretch[:, None, None, :]
        square = self.on[:, None, :, None] * self.on[:, None, None, :]
        outside = torch.diag_embed(1 - self.on)[:, None]
        scale = self.scale if scale is None else scale
        return scale * local * square + outside + self.floor + extra


SELECT_PICKS, SELECT_RATE = 64, 0.05  # rows scored per step, Adam's rate


def _select_widths(
    kernels: _Kernels,
    width: torch.Tensor,
    z: torch.Tensor,
    near: torch.Tensor,
    apart: torch.Tensor,
    scatter: torch.Tensor,
    extra: torch.Tensor,
    middle: torch.Tensor,
    logit: torch.Tensor,
    alive: torch.Tensor,
    complete: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Each column's log bandwidth (b, c) maximising leave-one-out likelihood.

    Each step scores up to SELECT_PICKS context rows complete in every task,
    each under the other rows' kernels with it removed from their
    neighbourhoods (weights renormalised) and its exact duplicates left out.
    A kernel whose whole neighbourhood is the left-out row has none left, so
    it is left out too. The subtraction runs in float64, where it stays
    positive semidefinite.
    """
    dtype = width.dtype
    kernels = _Kernels(*(x.double() for x in vars(kernels).values()))
    z, near, apart, extra, middle, logit = (
        x.double() for x in (z, near, apart, extra, middle, logit)
    )
    b, n, c = z.shape
    on = kernels.on
    rows = torch.nonzero(complete)[:, 0].cpu()
    g = torch.Generator().manual_seed(0)
    found = width.detach().double().requires_grad_(True)
    optimiser = torch.optim.Adam([found], lr=SELECT_RATE)
    full = scatter.detach().double()
    with torch.enable_grad():
        for _ in range(steps):
            picks = rows[torch.randperm(len(rows), generator=g)[:SELECT_PICKS]]
            picks = picks.to(z.device)
            k = picks.shape[0]
            index = picks[None].expand(b, -1)
            w = near.gather(2, index[:, None].expand(-1, n, -1)).transpose(1, 2)
            lonely = w > 1 - 1e-6  # (b, k, j): row k is all of j's neighbourhood
            w = w.masked_fill(lonely, 0)
            a = apart.gather(2, index[:, None, :, None].expand(-1, n, -1, c))
            a = a.transpose(1, 2)  # (b, k, j, c): row k's scores less row j's
            own = a[..., :, None] * a[..., None, :] + _rows(extra, index)[:, :, None]
            without = (full[:, None] - w[..., None, None] * own) / (1 - w)[
                ..., None, None
            ]
            squares = ((near**2).sum(-1)[:, None] - w**2) / (1 - w) ** 2
            cov = kernels.covariance(
                found, without.flatten(1, 2), squares.flatten(1, 2),
                extra.repeat(1, k, 1, 1), kernels.scale.repeat(1, k, 1, 1),
            ).view(b, k, n, c, c)  # fmt: skip
            scores = _rows(z, index)
            diff = (scores[:, :, None] - middle[:, None]) * on[:, None, None]
            chol = torch.linalg.cholesky(cov)
            white = torch.linalg.solve_triangular(chol, diff[..., None], upper=False)
            log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
            log_k = -0.5 * (white[..., 0] ** 2).sum(-1) - log_det
            gap = (scores[:, :, None] - z[:, None]) * on[:, None, None]
            itself = picks[:, None] == torch.arange(n, device=z.device)
            same = (gap.abs() < 1e-9).all(-1) | itself | ~alive[:, None] | lonely
            weight = logit[:, None].expand(-1, k, -1).masked_fill(same, -math.inf)
            left = torch.logsumexp(log_k + weight, -1) - torch.logsumexp(weight, -1)
            optimiser.zero_grad()
            (-left.mean(1).sum()).backward()
            optimiser.step()
    return found.detach().to(dtype)


def _rows(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Rows ``index`` (b, k) of x (b, n, ...)."""
    shape = (*index.shape, *([1] * (x.dim() - 2)))
    return x.gather(1, index.view(shape).expand(-1, -1, *x.shape[2:]))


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
        head: str = "columns",
        steps: int = 2,
    ) -> None:
        super().__init__()
        self.body = CCAPFN(d, layers, heads)
        if warm_from is not None:
            warm_start(self.body, warm_from)
        self.body.score = self.body.spectrum = self.body.members = None
        heads = {
            "columns": lambda: JointHead(d, components, rank),
            "anchored": lambda: AnchoredHead(d, components, steps),
            "kernel": lambda: KernelHead(d),
            "simple": lambda: KernelHead(d, simple=True),
            "tails": lambda: KernelHead(d, simple=True, centre=True),
            "population": lambda: PopulationHead(d, components, rank, steps),
            "atoms": lambda: AtomHead(d, components),
            "census": lambda: CensusHead(d, components, steps),
            "tilted": lambda: CensusHead(d, components, steps, tilt=True),
        }
        self.head = heads[head]()

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> Joint:
        """The joint of each task's rows, from its context alone."""
        h, mean, std, ids, rows, keys = self.body.encode(
            context, observed, columns, views
        )
        if isinstance(self.head, AtomHead):
            slots = self.head.slots[None, :, None] + ids[:, None]  # (b, M, c, d)
            x = self.body.masked + slots
            for layer, kv in zip(self.body.layers, keys, strict=True):
                x = layer.held_out(x, 1, columns, rows, kv)
            norm = self.body.norm
            return self.head(norm(h[:, -1]), norm(x), mean, std, columns)
        h = self.body.norm(h)
        return self.head(h[:, -1], h[:, :-1], context, observed, mean, std, columns)

    def fresh_parameters(self) -> list[nn.Parameter]:
        """The head's parameters, which a warm start leaves untrained."""
        return list(self.head.parameters())


def warm_from_joint(model: JointPFN, checkpoint: Path) -> None:
    """Load a joint checkpoint's body and warp into ``model``.

    A checkpoint with the same head loads whole; parameters the head has
    gained since keep their initialisation, and a cluster head with more
    clusters than the checkpoint repeats its cluster seeds to fill them.
    Otherwise both heads' column MLPs give the warp in their first BINS + 4
    outputs, so a column head's warp carries over to an anchored head; the
    rest of the head keeps its initialisation.
    """
    state = torch.load(checkpoint, map_location="cpu")["model"]
    own = model.state_dict()
    if "head.seed" in state and "head.seed" in own:
        seeds, wanted = state["head.seed"], own["head.seed"].shape[0]
        assert wanted % seeds.shape[0] == 0, (seeds.shape, wanted)
        state["head.seed"] = seeds.repeat(wanted // seeds.shape[0], 1)
    if state.keys() <= own.keys():
        model.load_state_dict(state, strict=False)
        return
    if not hasattr(model, "body"):  # TabJoint: TabPFN gives the marginals
        kept = {k: v for k, v in state.items() if not k.startswith("head.")}
        missing, unexpected = model.load_state_dict(kept, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith("head.") for k in missing), missing
        return
    model.body.load_state_dict(
        {k.removeprefix("body."): v for k, v in state.items() if k.startswith("body.")}
    )
    column = model.head.column
    with torch.no_grad():
        for i in (0, 1):
            column[i].weight.copy_(state[f"head.column.{i}.weight"])
            column[i].bias.copy_(state[f"head.column.{i}.bias"])
        column[3].weight.copy_(state["head.column.3.weight"][: BINS + 4])
        column[3].bias.copy_(state["head.column.3.bias"][: BINS + 4])
