"""Structural causal model tables with exact densities.

A table's columns are the nodes of a random sparse directed acyclic graph,
generated in a random topological order. Each node is

    x_j = f_j(parents) + sigma_j * (o_jc + h_j(parents) * e_j)

then standardised with reference rows, where

* ``f_j`` mixes, with random weights, a linear map of the parents, a sum of a
  random sinusoid and quadratic of each parent (non-monotone relations) and a
  random tanh network of all the parents (interactions);
* ``h_j = exp(kappa_j tanh(.))`` of the parents makes the noise heteroscedastic
  in some nodes;
* ``e_j`` is sinh-arcsinh noise, which sets skew and tail weight and includes
  the Gaussian, or a two-component Gaussian mixture, which is bimodal;
* ``sigma_j`` is the noise's size relative to the spread of ``f_j``: from
  mostly noise down to near-deterministic in some nodes;
* ``c`` is an unobserved cluster per row and ``o_jc`` shifts some nodes per
  cluster, so some tables hold distinct subpopulations; most have one cluster.

In some tables every column then passes through its own random monotone warp,
a post-nonlinear model, and every column gets a random scale and shift. Nodes
are placed in the two views at random, or, for an exact density of the first
view, with the first view a prefix of the topological order, which makes it an
ancestral set.

The density is exact: undo the scale, shift and warp, read off each node's
noise from its parents, and sum over clusters. Sampling and density share one
parameter set and one function for each node's mechanism, so they agree by
construction. Every constant that depends on the data (noise sizes and
standardising moments) is fixed by reference rows drawn with their own
generator, so each table's density is a fixed function of its parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from warps import invert_warp, monotone_warp

HIDDEN = 16  # units in each node's random network
CLUSTERS = 4  # most clusters a table has
MOST_PARENTS = 5
SOFT = 4.0  # quadratic terms see parents softly clipped to +-SOFT
NEAR = 0.3  # chance a node with parents is near-deterministic
LOG2PI = math.log(2 * math.pi)


@dataclass
class SCM:
    """A batch of structural causal models, nodes in topological order.

    Shapes use b tables and D = views * width node slots; nodes at or beyond a
    table's count are padding.
    """

    count: torch.Tensor  # (b,) nodes in the table
    first: torch.Tensor  # (b,) nodes in the first view
    ancestral: bool  # the first view is a topological prefix
    slot: torch.Tensor  # (b, D) the column each node lands in, a permutation
    parents: torch.Tensor  # (b, D, D) parents[:, j, k]: k is a parent of j
    linear: torch.Tensor  # (b, D, D) linear weights
    amplitude: torch.Tensor  # (b, D, D) per-parent sinusoid
    frequency: torch.Tensor  # (b, D, D)
    phase: torch.Tensor  # (b, D, D)
    quadratic: torch.Tensor  # (b, D, D) per-parent quadratic
    w_in: torch.Tensor  # (b, D, D, HIDDEN) network input weights
    b_in: torch.Tensor  # (b, D, HIDDEN)
    w_out: torch.Tensor  # (b, D, HIDDEN)
    mix: torch.Tensor  # (b, D, 3) weights of linear, additive and network parts
    kappa: torch.Tensor  # (b, D) heteroscedasticity, 0 for none
    w_scale: torch.Tensor  # (b, D, D) its direction in the parents
    b_scale: torch.Tensor  # (b, D)
    sigma: torch.Tensor  # (b, D) noise scale
    bimodal: torch.Tensor  # (b, D) noise is a two-component mixture
    skew: torch.Tensor  # (b, D) sinh-arcsinh skew
    tail: torch.Tensor  # (b, D) sinh-arcsinh tail weight, below 1 is heavier
    split: torch.Tensor  # (b, D) mixture components at +-split
    weight: torch.Tensor  # (b, D) mixture weight of +split
    log_pi: torch.Tensor  # (b, CLUSTERS) cluster log-weights, -inf if unused
    offset: torch.Tensor  # (b, D, CLUSTERS) per-cluster shifts, in noise units
    mean: torch.Tensor  # (b, D) standardising moments of each node
    std: torch.Tensor  # (b, D)
    warped: torch.Tensor  # (b, D) node passes through a monotone warp
    knots: torch.Tensor  # (b, D, knots) the warps on their grid
    centre: torch.Tensor  # (b, 1, D)
    width: torch.Tensor  # (b, 1, D)
    scale: torch.Tensor  # (b, 1, D) observed = warped * scale + shift
    shift: torch.Tensor  # (b, 1, D)

    def to(self, device: torch.device | torch.dtype) -> SCM:
        """The same models on ``device``, or with floating tensors as ``dtype``."""
        return SCM(*(_move(getattr(self, f.name), device) for f in fields(self)))

    def __getitem__(self, index: slice) -> SCM:
        """The models ``index`` picks."""
        return SCM(*(_pick(getattr(self, f.name), index) for f in fields(self)))

    @property
    def valid(self) -> torch.Tensor:
        """(b, D) the node exists."""
        return torch.arange(self.slot.shape[1], device=self.slot.device) < self.count[
            :, None
        ].to(self.slot.device)

    def signal(self, z: torch.Tensor, j: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Node j's location f_j and log noise scale log h_j (b, m), from nodes z.

        Only node j's parents in z (b, m, D) are read.
        """
        parents = self.parents[:, j, None].to(z.dtype)  # (b, 1, D)
        seen = z * parents
        linear = (seen * self.linear[:, j, None]).sum(-1)
        bounded = SOFT * torch.tanh(z / SOFT)  # heavy tails stay out of z**2
        additive = (
            parents
            * (
                self.amplitude[:, j, None]
                * torch.sin(self.frequency[:, j, None] * z + self.phase[:, j, None])
                + self.quadratic[:, j, None] * bounded**2
            )
        ).sum(-1)
        hidden = torch.tanh(seen @ self.w_in[:, j] + self.b_in[:, j, None])
        network = (hidden * self.w_out[:, j, None]).sum(-1)
        mix = self.mix[:, j, None]
        f = mix[..., 0] * linear + mix[..., 1] * additive + mix[..., 2] * network
        log_h = self.kappa[:, j, None] * torch.tanh(
            (seen * self.w_scale[:, j, None]).sum(-1) + self.b_scale[:, j, None]
        )
        return f, log_h

    def noise_log_prob(self, e: torch.Tensor, j: int) -> torch.Tensor:
        """The log density of node j's standard noise at e (b, m, ...), per table."""
        shape = (-1,) + (1,) * (e.dim() - 1)
        skew, tail = self.skew[:, j].view(shape), self.tail[:, j].view(shape)
        inner = tail * torch.asinh(e) - skew
        sas = (
            -0.5 * torch.sinh(inner) ** 2
            - 0.5 * LOG2PI
            + tail.log()
            + torch.log(torch.cosh(inner))
            - 0.5 * torch.log1p(e**2)
        )
        split, weight = self.split[:, j].view(shape), self.weight[:, j].view(shape)
        mixture = (
            torch.logaddexp(
                weight.log() - 0.5 * (e - split) ** 2,
                torch.log1p(-weight) - 0.5 * (e + split) ** 2,
            )
            - 0.5 * LOG2PI
        )
        return torch.where(self.bimodal[:, j].view(shape), mixture, sas)

    def noise(self, z: torch.Tensor, j: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Node j's standard noise under each cluster (b, m, CLUSTERS), from nodes z.

        Also returns log |d noise / d node| (b, m), the same in every cluster.
        """
        f, log_h = self.signal(z, j)
        raw = z[..., j] * self.std[:, j, None] + self.mean[:, j, None]
        residual = (raw - f) / self.sigma[:, j, None]
        e = (residual[..., None] - self.offset[:, j, None]) / log_h.exp()[..., None]
        return e, self.std[:, j, None].log() - self.sigma[:, j, None].log() - log_h

    def nodes(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardised node values (b, m, D) from observed rows in column order.

        Also returns log |d nodes / d observed| per node (b, m, D).
        """
        d = self.slot.shape[1]
        y = x.gather(-1, self.slot[:, None, :].expand(-1, x.shape[1], d))
        y = (y - self.shift) / self.scale
        logdet = -self.scale.log().expand_as(y)
        unwarped, unwarp_logdet = invert_warp(y, self.knots, self.centre, self.width)
        warped = self.warped[:, None]
        z = torch.where(warped, unwarped, y)
        return z, logdet + torch.where(warped, unwarp_logdet, torch.zeros_like(y))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Log p of whole rows x (b, m, views * width) in column order; (b, m)."""
        return _density(self, x, self.valid)

    def log_prob_view(self, x: torch.Tensor, v: int) -> torch.Tensor:
        """Log p of the first view alone, exact when it is ancestral; (b, m)."""
        assert self.ancestral and v == 0, "only an ancestral first view has a density"
        d = self.slot.shape[1]
        first = torch.arange(d, device=self.slot.device) < self.first[:, None].to(
            self.slot.device
        )
        return _density(self, x, first & self.valid)


def _density(model: SCM, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Log density (b, m) of the nodes ``keep`` (b, D) marks, an ancestral set."""
    model = model.to(torch.float64)
    z, logdet = model.nodes(x.double())
    keep = keep.to(z.device)
    total = torch.where(keep[:, None], logdet, 0).sum(-1)[..., None]
    total = total + model.log_pi[:, None]
    for j in range(z.shape[-1]):
        if not keep[:, j].any():
            continue
        e, log_jacobian = model.noise(z, j)
        node = model.noise_log_prob(e, j) + log_jacobian[..., None]
        total = total + torch.where(keep[:, j, None, None], node, 0)
    return torch.logsumexp(total, -1)


def _move(value: object, device: torch.device | torch.dtype) -> object:
    """Tensors to ``device`` or, for floating tensors, ``dtype``."""
    if not isinstance(value, torch.Tensor):
        return value
    if isinstance(device, torch.dtype):
        return value.to(device) if value.is_floating_point() else value
    return value.to(device)


def _pick(value: object, index: slice) -> object:
    """Tensors indexed by table, other values as they are."""
    return value[index] if isinstance(value, torch.Tensor) else value


def draw(
    widths: torch.Tensor,
    width: int,
    total: int,
    g: torch.Generator,
    *,
    ancestral: bool,
    reference: int = 512,
) -> tuple[torch.Tensor, SCM]:
    """Tables (b, total, views * width) and their models, for view widths (b, views).

    Columns beyond a view's width are zero. With ``ancestral`` the first view
    holds the first nodes in topological order.
    """
    b, views = widths.shape
    d = views * width
    count, first = widths.sum(1), widths[:, 0]
    valid = torch.arange(d) < count[:, None]

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        return torch.empty(*shape).uniform_(low, high, generator=g)

    def chance(p: float, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=g) < p

    candidate = torch.ones(d, d).tril(-1).bool() & valid[:, :, None] & valid[:, None]
    u = torch.where(candidate, torch.rand(b, d, d, generator=g), torch.inf)
    rank = u.argsort(-1).argsort(-1)
    parents = (u < uniform(0.3, 1.0, b, 1, 1)) & (rank < MOST_PARENTS)
    spread = parents.sum(-1, keepdim=True).clamp_min(1).float().rsqrt()  # (b, d, 1)
    on = parents.float() * spread
    gamma = torch.rand(b, d, 3, generator=g).log().neg() ** 3 * torch.tensor(
        [3.0, 1, 1]
    )
    log_ratio = torch.where(
        chance(NEAR, b, d),
        uniform(-3, -1.5, b, d),
        uniform(-1.0, 0.3, b, d) + uniform(-1.2, 1.0, b, 1),
    )
    clusters = torch.where(
        chance(0.7, b), 1, torch.randint(2, CLUSTERS + 1, (b,), generator=g)
    )
    share = torch.rand(b, CLUSTERS, generator=g).log().neg()
    share = torch.where(torch.arange(CLUSTERS) < clusters[:, None], share, 0)
    separation = uniform(1, 4, b, 1, 1) * chance(0.5, b, d, 1)
    model = SCM(
        count=count,
        first=first,
        ancestral=ancestral,
        slot=_slots(widths, width, ancestral, g),
        parents=parents,
        linear=torch.randn(b, d, d, generator=g) * on,
        amplitude=torch.randn(b, d, d, generator=g) * on,
        frequency=uniform(math.log(0.5), math.log(3), b, d, d).exp(),
        phase=uniform(0, 2 * math.pi, b, d, d),
        quadratic=0.5 * torch.randn(b, d, d, generator=g) * on,
        w_in=1.5 * torch.randn(b, d, d, HIDDEN, generator=g) * spread[..., None],
        b_in=torch.randn(b, d, HIDDEN, generator=g),
        w_out=torch.randn(b, d, HIDDEN, generator=g) / math.sqrt(HIDDEN),
        mix=gamma / gamma.sum(-1, keepdim=True),
        kappa=uniform(0, 1.5, b, d) * chance(0.4, b, d),
        w_scale=torch.randn(b, d, d, generator=g) * on,
        b_scale=0.5 * torch.randn(b, d, generator=g),
        sigma=torch.ones(b, d),
        bimodal=chance(0.15, b, d),
        skew=uniform(-0.6, 1.4, b, d) * chance(0.6, b, d),
        tail=torch.where(
            chance(0.5, b, d), 1.0, uniform(math.log(0.5), math.log(3), b, d).exp()
        ),
        split=uniform(1, 2.5, b, d),
        weight=uniform(0.2, 0.8, b, d),
        log_pi=(share / share.sum(-1, keepdim=True)).log(),
        offset=torch.randn(b, d, CLUSTERS, generator=g) * separation,
        mean=torch.zeros(b, d),
        std=torch.ones(b, d),
        warped=chance(0.5, b, 1) & valid,
        knots=torch.zeros(0),
        centre=torch.zeros(0),
        width=torch.zeros(0),
        scale=torch.exp(uniform(-1, 1, b, 1, d)),
        shift=3 * torch.randn(b, 1, d, generator=g),
    )
    held = torch.Generator().manual_seed(1)  # reference rows: fixed constants
    cluster = torch.cat(
        [
            torch.multinomial(model.log_pi.exp(), total, True, generator=g),
            torch.multinomial(model.log_pi.exp(), reference, True, generator=held),
        ],
        1,
    )
    z = torch.zeros(b, total + reference, d)
    for j in range(d):
        f, log_h = model.signal(z, j)
        spread_f = f[:, -reference:].std(1)
        model.sigma[:, j] = torch.where(
            spread_f > 0.05, 10 ** log_ratio[:, j] * spread_f, 1.0
        )
        e = torch.cat(
            [_noise(model, j, total, g), _noise(model, j, reference, held)], 1
        )
        shift = model.offset[:, j].gather(1, cluster)
        x = f + model.sigma[:, j, None] * (shift + log_h.exp() * e)
        model.mean[:, j] = x[:, -reference:].mean(1)
        model.std[:, j] = x[:, -reference:].std(1)
        z[..., j] = (
            (x - model.mean[:, j, None]) / model.std[:, j, None] * valid[:, j, None]
        )
    tilt = uniform(-0.1, 0.5, b, d)
    warped, model.knots, model.centre, model.width = monotone_warp(
        z, g, reference, tilt=tilt
    )
    z = torch.where(model.warped[:, None], warped, z)
    observed = (z * model.scale + model.shift)[:, :total]
    out = torch.zeros_like(observed).scatter(
        2, model.slot[:, None].expand_as(observed), observed
    )
    columns = (torch.arange(width) < widths[..., None]).reshape(b, d)
    return out * columns[:, None], model


def _noise(model: SCM, j: int, rows: int, g: torch.Generator) -> torch.Tensor:
    """Node j's standard noise for ``rows`` rows of every table (b, rows)."""
    b = model.count.shape[0]
    u = torch.randn(b, rows, generator=g)
    sas = torch.sinh((torch.asinh(u) + model.skew[:, j, None]) / model.tail[:, j, None])
    upper = torch.rand(b, rows, generator=g) < model.weight[:, j, None]
    split = model.split[:, j, None]
    mixture = torch.where(upper, split, -split) + torch.randn(b, rows, generator=g)
    return torch.where(model.bimodal[:, j, None], mixture, sas)


def _slots(
    widths: torch.Tensor, width: int, ancestral: bool, g: torch.Generator
) -> torch.Tensor:
    """(b, D) the column of each node: existing nodes fill existing columns.

    With ``ancestral`` the first view's columns take the first nodes.
    """
    b, views = widths.shape
    slots = []
    for t in range(b):
        own = [v * width + torch.arange(int(widths[t, v])) for v in range(views)]
        if ancestral:
            used = torch.cat([o[torch.randperm(len(o), generator=g)] for o in own])
        else:
            used = torch.cat(own)
            used = used[torch.randperm(len(used), generator=g)]
        rest = torch.ones(views * width, dtype=torch.bool)
        rest[used] = False
        slots.append(torch.cat([used, rest.nonzero()[:, 0]]))
    return torch.stack(slots)
