"""How much a richer kernel head could gain, measured without retraining.

TabJoint runs once per task. Its kernel head's inputs are kept, and each
head variant refits a few settings per task to the log-likelihood of spare
rows of the same table, outside both the task's context and its held-out rows.
Those are the best settings the variant could have for that table: what a
network reading the context could at most learn to choose. Each variant's gain
over the trained head bounds what building it into the head would buy, and
what is left to chained TabPFN after the richest variant is beyond the family.

Variants, each adding to the one before:

- ``base``: the trained head as it is (checks the reproduction);
- ``tuned``: the trained head's table-level settings rescaled per task:
  bandwidth, reach, both shrinkage strengths, the centre shrinkage and the
  variance floor;
- ``shapes``: a bandwidth per column, so a kernel can be thin along some
  columns and wide along others;
- ``select``: not an upper bound but a candidate for the head itself. The
  bandwidth per column is chosen from the context alone, as the widths that
  make each context row most probable under the kernels of the other rows
  (leave-one-out likelihood cross-validation; Habbema, Hermans and van den
  Broek 1974; Duin 1976). The other kernels are rebuilt without the scored
  row, since each kernel's shape is the scatter of its neighbours, and exact
  duplicates of the scored row are left out, where the criterion has no
  maximum. No spare rows are used;
- ``tails`` and ``both``: ``tuned`` and ``shapes`` with every kernel a
  multivariate Student t instead of a Gaussian, its degrees of freedom tuned
  per task. The t is closed under marginalising and conditioning as the
  Gaussian is, so the joint stays exact, and it tends to the Gaussian as the
  degrees of freedom grow; heavier tails can only help where rows fall far
  from every kernel. Discrete cells keep the Gaussian's interval mass;
- ``product`` and ``product_tails``: ``shapes`` and ``both`` with every
  kernel's covariance cut to its diagonal, so each kernel is a product over
  columns (a mixture of independence models over the context rows). This is
  the test for a head whose kernels are per-cell histograms from TabPFN's own
  decoder: all dependence then comes from the mixture, none from within a
  kernel. ``product_tails`` uses a diagonal multivariate t, the nearest such
  kernel the t family offers;
- ``rank1`` to ``rank8``: ``both`` with every kernel's covariance cut to
  rank r plus a diagonal, a mixture of factor analysers (Ghahramani and Hinton
  1996) whose components are the context rows, as manifold Parzen windows were
  first written (Vincent and Bengio 2003). The r directions are the top
  eigenvectors of the kernel's covariance and the diagonal keeps each column's
  variance, so r = 0 would be ``product_tails`` and r = c is ``both``. Exact
  marginals and conditionals survive, and a head built this way costs c r^2 per
  kernel instead of c^3, so it is the candidate for wide tables;
- ``dial``: ``both`` with the centre pull set per column instead of per table,
  as nearest shrunken centroids shrink each class centre column by column
  (Tibshirani et al. 2002, ESL 18.2): columns that matter locally keep their
  kernels on the rows, the rest revert to the table's centre;
- ``factor``: ``both`` with the table's covariance, which the kernels' shapes
  are shrunk towards, cut to rank FACTOR plus a diagonal (a factor copula);
- ``combo``: ``rank4``, ``dial`` and ``factor`` together;
- ``levels`` (discrete benchmark only): discrete columns scored by a
  mixed-data kernel instead of the Gaussian's mass over each level's interval.
  Within row i's kernel, level l of column j has probability
  (1 - e) (1 - s)/(1 + s) s^|l - x_ij| / step + e p_j(l): a two-sided
  geometric kernel over the lattice (Aitchison and Aitken 1976; Wang and van
  Ryzin 1981) mixed with the column's marginal mass p_j, both summing to one
  over the lattice, with s and e per column.

Run: python headroom.py CHECKPOINT OUT --tables a,b --discrete --widths 4,8
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import evaluate_real
import numpy as np
import pandas as pd
import torch
from evaluate_joint import load, queries, scores
from joint import JITTER, Joint, _gaussian_em, log_box, with_lattice
from torch import nn

SPARE = 256  # rows of the table each task's settings are fitted to
STEPS, RATE = 80, 0.05  # Adam steps and rate for each task's settings
VARIANTS = ("base", "tuned", "shapes", "levels")
PICKS = 64  # context rows each leave-one-out step scores
# Components of the trained head that can be switched off, each replaced by
# the simplest thing in its place: "" keeps everything.
KNOCKOUTS = {
    "": "the trained head",
    "attention": "neighbourhoods by distance alone, no learned attention",
    "distance": "neighbourhoods by learned attention alone, no distance",
    "local": "every kernel shaped like the whole table, no neighbourhood scatter",
    "pooling": "neighbourhood scatter not shrunk towards the whole table's",
    "centre": "kernels at their rows, not pulled towards the table's centre",
    "weights": "every row weighted equally",
    "spread": "one bandwidth for every row of a table",
    "rate": "table settings read at 128 rows, not moved with the row count",
}
WIDTHS, ROWS, TASKS, HELD = (4, 8), (64, 256), 16, 64
FACTOR = 4  # rank of the table covariance's factor part, in "factor" and "combo"
EXTENDED = ("rank1", "rank2", "rank4", "rank8", "dial", "factor", "combo")


def low_rank(cov: torch.Tensor, r: int) -> torch.Tensor:
    """The covariance (..., c, c) on its top r eigenvectors, plus the diagonal rest.

    The directions are held fixed under differentiation (eigenvector gradients
    blow up at repeated eigenvalues); the result is linear in cov given them.
    """
    with torch.no_grad():
        vectors = torch.linalg.eigh(cov)[1][..., -r:]
    project = vectors @ vectors.transpose(-1, -2)
    kept = project @ cov @ project
    rest = torch.diagonal(cov - kept, dim1=-2, dim2=-1).clamp_min(0)
    return kept + torch.diag_embed(rest)


@dataclass
class Levels(Joint):
    """A Joint scoring discrete cells by a geometric kernel around each row's level."""

    level: torch.Tensor | None = None  # (b, K, c) each kernel's raw value
    known: torch.Tensor | None = None  # (b, K, c) that value was observed
    sharp: torch.Tensor | None = None  # (b, c) s in (0, 1)
    smooth: torch.Tensor | None = None  # (b, c) e in (0, 1)

    def __getitem__(self, index: slice) -> Levels:
        """The joints of the tasks ``index`` picks."""
        base = super().__getitem__(index)
        parts = (self.level, self.known, self.sharp, self.smooth)
        return Levels(*vars(base).values(), *(p[index] for p in parts))

    def double(self) -> Levels:
        """The same joint in float64."""
        base = super().double()
        parts = (self.level.double(), self.known, self.sharp.double(),
                 self.smooth.double())  # fmt: skip
        return Levels(*vars(base).values(), *parts)

    def _interval(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The raw values (b, m, c), passed on to :meth:`_cells` as they are."""
        return x, x

    def _cells(
        self, x: torch.Tensor, _: torch.Tensor, counted: torch.Tensor
    ) -> torch.Tensor:
        """Log P (b, m, K) under each kernel of the ``counted`` discrete cells."""
        step = torch.where(self.lattice.discrete, self.lattice.step, 1.0)
        half = (step / 2)[:, None]
        low = self.warp(x - half)[0].to(self.mu.dtype)
        high = self.warp(x + half)[0].to(self.mu.dtype)
        marginal = log_box(low, high)[:, :, None]  # (b, m, 1, c)
        apart = ((x[:, :, None] - self.level[:, None]) / step[:, None, None]).abs()
        s, e = self.sharp[:, None, None], self.smooth[:, None, None]
        kernel = torch.log((1 - s) / (1 + s)) + apart.round() * torch.log(s)
        mixed = torch.logaddexp(torch.log1p(-e) + kernel, torch.log(e) + marginal)
        mixed = torch.where(self.known[:, None], mixed, marginal)
        return torch.where(counted[:, :, None], mixed, 0.0).sum(-1)


class Knobs(nn.Module):
    """Per-task adjustments to the trained head's settings, zero meaning none.

    ``knockout`` names one of the head's components to switch off (see
    KNOCKOUTS), for ablation without retraining.

    ``table`` shifts the head's six raw table settings and the log variance
    floor; ``column`` is each column's log bandwidth; ``levels`` the logits of
    each discrete column's sharpness s and smoothing e; ``dof`` the log of
    the t kernels' degrees of freedom less two.
    """

    def __init__(self, b: int, c: int, variant: str, knockout: str = "") -> None:
        super().__init__()
        assert knockout in KNOCKOUTS, knockout
        self.knockout = knockout
        extended = variant in EXTENDED
        rank = {
            "select": 2, "tails": 1, "both": 2, "product": 2, "product_tails": 2
        }.get("both" if extended else variant) or VARIANTS.index(variant)  # fmt: skip
        self.diagonal = variant.startswith("product")
        self.rank = (
            int(variant[4:]) if variant.startswith("rank")
            else 4 if variant == "combo" else None
        )  # fmt: skip
        self.factor = FACTOR if variant in ("factor", "combo") else None
        dial = variant in ("dial", "combo")
        self.pull = nn.Parameter(torch.zeros(b, c)) if dial else None
        table = rank >= 1 and variant != "select"
        self.table = nn.Parameter(torch.zeros(b, 7)) if table else None
        self.column = nn.Parameter(torch.zeros(b, c)) if rank >= 2 else None
        start = torch.stack([torch.full((b, c), 2.0), torch.full((b, c), -3.0)])
        self.levels = nn.Parameter(start) if rank >= 3 else None
        tails = extended or variant in ("tails", "both", "product_tails")
        self.dof = nn.Parameter(torch.full((b, 1), math.log(28.0))) if tails else None


def neighbours(
    head: nn.Module,
    row: torch.Tensor,
    z: torch.Tensor,
    alive: torch.Tensor,
    on: torch.Tensor,
    reach: torch.Tensor,
    knockout: str = "",
) -> torch.Tensor:
    """Each row's soft neighbourhood (b, n, n), as the head reads it."""
    apart = z[:, None] - z[:, :, None]
    gap = (apart**2).sum(-1) / on.sum(1)[:, None, None]
    attend = torch.einsum("bid,bjd->bij", head.query(row), head.key(row))
    attend = attend / math.sqrt(row.shape[-1]) * (knockout != "attention")
    logits = attend - gap / (2 * reach[..., None]) * (knockout != "distance")
    alone = torch.eye(z.shape[1], dtype=torch.bool)
    return torch.softmax(logits.masked_fill(alone | ~alive[:, None], -math.inf), -1)


@dataclass
class Pieces:
    """What KernelHead.fit builds before the kernels' covariances."""

    z: torch.Tensor  # (b, n, c) the context's scores, missing ones imputed
    alive: torch.Tensor  # (b, n) rows that are kernels
    on: torch.Tensor  # (b, c) existing columns
    near: torch.Tensor  # (b, n, n) each row's neighbourhood
    apart: torch.Tensor  # (b, n, n, c) row j's scores less row i's
    extra: torch.Tensor  # (b, n, c, c) imputed cells' conditional covariance
    overall: torch.Tensor  # (b, 1, c, c)
    tau: torch.Tensor  # (b, 1, 1, 1) the local scatter's shrinkage strength
    stretch: torch.Tensor  # (b, c) each column's bandwidth, as a scale
    scale: torch.Tensor  # (b, n, 1, 1) each row's bandwidth
    floor: torch.Tensor  # (b, 1, c, c) the variance floor
    middle: torch.Tensor  # (b, n, c) the kernels' centres
    logit: torch.Tensor  # (b, n) the kernels' log weights
    rank: int | None = None  # the kernels' covariances cut to this rank


def pieces(
    head: nn.Module, inputs: tuple, knobs: Knobs, observed: torch.Tensor
) -> Pieces:
    """KernelHead.fit's settings and neighbourhoods, with the knobs applied."""
    marginal, tokens, rows, context, _ = inputs
    dtype = torch.float64
    columns, c = marginal.columns, context.shape[2]
    z, on = marginal(context)[0].to(dtype), columns.to(dtype)
    pooled = (tokens * on[..., None]).sum(1) / on.sum(1, keepdim=True)
    rows, held = rows.to(dtype), (observed & columns[:, None]).to(dtype)
    alive = held.any(-1)
    size = torch.log(alive.sum(1, keepdim=True).to(dtype) / 128)
    slope = 0 if knobs.knockout == "rate" else head.rate(pooled)
    raw = head.prior(pooled) + slope * size
    floor = torch.full((z.shape[0], 1), math.log(1e-4), dtype=dtype)
    if knobs.table is not None:
        raw = raw + knobs.table[:, :6]
        floor = floor + knobs.table[:, 6:]
    kappa, tau0, tau = (nn.functional.softplus(raw[:, :3]) + 0.01).split(1, -1)
    pull = 0 if knobs.pull is None else knobs.pull
    shrink = torch.sigmoid(raw[:, 3:4] + pull)[:, None]
    bandwidth, reach = raw[:, 4:].exp().split(1, -1)
    bandwidth = bandwidth * torch.exp(-2 * size / (on.sum(1, keepdim=True) + 4))
    row = (rows * held[..., None]).sum(2) / held.sum(2).clamp_min(1)[..., None]
    square = on[:, None, :, None] * on[:, None, None, :]
    outside = torch.diag_embed(1 - on)[:, None]
    seen = observed | ~columns[:, None]
    centre, overall, z, extra = _gaussian_em(z, seen, alive.to(dtype), kappa, tau0)
    overall = overall[:, None] * square
    if knobs.factor is not None:
        overall = low_rank(overall, knobs.factor)
    centre, overall = centre[:, None], overall + outside
    column = head.shape(tokens.to(dtype))[..., 0] + (
        0 if knobs.column is None else knobs.column
    )
    weight_logit, spread = head.row(row).unbind(-1)
    k = knobs.knockout
    if k == "weights":
        weight_logit = torch.zeros_like(weight_logit)
    if k == "spread":  # every row at the table's geometric mean bandwidth
        mean = (spread * alive).sum(1, keepdim=True) / alive.sum(1, keepdim=True)
        spread = mean.expand_as(spread)
    if k == "local":
        tau = torch.full_like(tau, 1e12)
    if k == "pooling":
        tau = torch.zeros_like(tau)
    if k == "centre":
        shrink = torch.ones_like(shrink)
    return Pieces(
        z, alive, on, neighbours(head, row, z, alive, on, reach, k),
        z[:, None] - z[:, :, None], extra, overall, tau[..., None, None],
        torch.exp(column / 2) * on + (1 - on),
        (bandwidth * spread.exp())[..., None, None],
        floor.exp()[..., None, None] * torch.eye(c, dtype=dtype),
        centre + shrink * (z - centre), weight_logit.masked_fill(~alive, -math.inf),
        knobs.rank,
    )  # fmt: skip


def covariance(
    p: Pieces,
    scatter: torch.Tensor,
    squares: torch.Tensor,
    extra: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Kernel covariances (b, m, c, c) from each kernel's neighbourhood scatter.

    ``squares`` (b, m) is each neighbourhood's sum of squared weights, ``scale``
    (b, m, 1, 1) each kernel's bandwidth.
    """
    count = 1 / squares[..., None, None]
    local = (count * scatter + p.tau * p.overall) / (count + p.tau)
    local = local * p.stretch[:, None, :, None] * p.stretch[:, None, None, :]
    square = p.on[:, None, :, None] * p.on[:, None, None, :]
    outside = torch.diag_embed(1 - p.on)[:, None]
    local = local * square
    if p.rank is not None:
        local = low_rank(local, p.rank)
    return scale * local + outside + p.floor + extra


def rows_at(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Rows ``index`` (b, k) of x (b, n, ...)."""
    shape = (*index.shape, *([1] * (x.dim() - 2)))
    return x.gather(1, index.view(shape).expand(-1, -1, *x.shape[2:]))


def fit(
    head: nn.Module,
    inputs: tuple,
    knobs: Knobs,
    discrete: bool,
    kernels: torch.Tensor | None = None,
) -> Joint:
    """KernelHead.fit with the knobs applied: the trained head when they are zero.

    With ``discrete``, the context's lattice columns are scored as levels.
    Only the context rows ``kernels`` (n,) marks, if given, become kernels.
    """
    marginal, _, _, context, everything = inputs
    observed = everything if kernels is None else everything & kernels[:, None]
    b, n, c = context.shape
    p = pieces(head, inputs, knobs, observed)
    scatter = torch.einsum("bij,bijc,bijd->bicd", p.near, p.apart, p.apart)
    extra = (p.near @ p.extra.flatten(2)).view(b, n, c, c)
    cov = covariance(p, scatter + extra, (p.near**2).sum(-1), p.extra, p.scale)
    if knobs.diagonal:
        cov = torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
    loading = torch.linalg.cholesky(cov) * p.on[:, None, :, None]
    noise = torch.full_like(p.middle, JITTER)
    joint = Joint(marginal, p.logit, p.middle * p.on[:, None], loading, noise)
    if discrete:
        joint = with_lattice(joint, context, everything, marginal.columns)
    if knobs.dof is not None:
        return replace(joint, dof=2 + knobs.dof.exp())
    if knobs.levels is None:
        return joint
    sharp, smooth = torch.sigmoid(knobs.levels)
    return Levels(*vars(joint).values(), context.to(torch.float64),
                  observed & marginal.columns[:, None], sharp, smooth)  # fmt: skip


def left_out(
    head: nn.Module, inputs: tuple, knobs: Knobs, picks: torch.Tensor
) -> torch.Tensor:
    """Leave-one-out log density (b, k) of the complete context rows ``picks``.

    Row k is scored, in normal scores, under every other row's kernel rebuilt
    without row k in its neighbourhood, and with the weights renormalised.
    Rows identical to row k are left out of its mixture.
    """
    _, _, _, context, everything = inputs
    p = pieces(head, inputs, knobs, everything)
    b, n, c = context.shape
    k = picks.shape[0]
    index = picks[None].expand(b, -1)
    # Neighbourhood of row j without row k: w_jk removed, the rest renormalised.
    w = p.near.gather(2, index[:, None].expand(-1, n, -1)).transpose(1, 2)  # (b, k, j)
    a = p.apart.gather(2, index[:, None, :, None].expand(-1, n, -1, c)).transpose(1, 2)
    full = torch.einsum("bij,bijc,bijd->bicd", p.near, p.apart, p.apart)
    full = full + (p.near @ p.extra.flatten(2)).view(b, n, c, c)
    own = a[..., :, None] * a[..., None, :] + rows_at(p.extra, index)[:, :, None]
    without = (full[:, None] - w[..., None, None] * own) / (1 - w)[..., None, None]
    squares = ((p.near**2).sum(-1)[:, None] - w**2) / (1 - w) ** 2
    cov = covariance(
        p, without.flatten(1, 2), squares.flatten(1, 2),
        p.extra.repeat(1, k, 1, 1), p.scale.repeat(1, k, 1, 1),
    ).view(b, k, n, c, c)  # fmt: skip
    diff = (rows_at(p.z, index)[:, :, None] - p.middle[:, None]) * p.on[:, None, None]
    chol = torch.linalg.cholesky(cov)
    solved = torch.linalg.solve_triangular(chol, diff[..., None], upper=False)[..., 0]
    log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    columns = p.on.sum(1)[:, None, None]
    log_k = -0.5 * (solved**2).sum(-1) - log_det - 0.5 * columns * math.log(2 * math.pi)
    gap = (rows_at(p.z, index)[:, :, None] - p.z[:, None]) * p.on[:, None, None]
    itself = picks[:, None] == torch.arange(n)
    same = (gap.abs() < 1e-9).all(-1) | itself | ~p.alive[:, None]
    logit = p.logit[:, None].expand(-1, k, -1).masked_fill(same, -math.inf)
    return torch.logsumexp(log_k + logit, -1) - torch.logsumexp(logit, -1)


def validation(
    data: np.ndarray, width: int, rows: int, seed: list[int], count: int
) -> torch.Tensor:
    """Up to ``count`` rows (b, ., 2 width) of each task's columns it never uses.

    Replays evaluate_real.tasks' draws to find each task's columns and rows,
    then takes rows of the table outside both its context and held-out rows:
    as many as ``count``, or as the table has left.
    """
    g = np.random.default_rng(seed)
    taken = rows + max(HELD, evaluate_real.HELD_OUT)
    count = min(count, data.shape[0] - taken)
    used = min(2 * width, data.shape[1])
    first = (used + 1) // 2
    slots = np.r_[np.arange(first), width + np.arange(used - first)]
    out = np.zeros((TASKS, count, 2 * width))
    for i in range(TASKS):
        picked = g.permutation(data.shape[1])[:used]
        order = g.permutation(data.shape[0])
        rest = np.setdiff1d(np.arange(data.shape[0]), order[:taken])
        spare = np.random.default_rng([*seed, i]).permutation(rest)[:count]
        out[i][:, slots] = data[np.ix_(spare, picked)]
    return torch.from_numpy(out).float()


def capture(model: nn.Module, part: evaluate_real.Table, seed: list[int]) -> tuple:
    """The kernel head's inputs for a batch of tasks, as the model makes them."""
    kept = {}
    original = model.head.fit

    def keep(*args: object) -> Joint:
        kept["inputs"] = tuple(
            a.detach() if isinstance(a, torch.Tensor) else a for a in args
        )
        return original(*args)

    model.head.fit = keep
    torch.manual_seed(int(np.random.default_rng(seed).integers(2**31)))
    with torch.no_grad():
        model(part.context, part.observed, part.columns, 2)
    model.head.fit = original
    return kept["inputs"]


def tune(
    head: nn.Module, inputs: tuple, variant: str, discrete: bool, spare: torch.Tensor
) -> Joint:
    """The variant's joint, its knobs fitted to the task's ``spare`` rows."""
    context, columns = inputs[3], inputs[0].columns
    knobs = Knobs(context.shape[0], context.shape[2], variant).double()
    trained = list(knobs.parameters())
    complete = (inputs[4] | ~columns[:, None]).all(-1).all(0).nonzero()[:, 0]
    g = torch.Generator().manual_seed(0)
    if trained:
        optimiser = torch.optim.Adam(trained, lr=RATE)
        for _ in range(STEPS):
            if variant == "select":
                picks = complete[torch.randperm(len(complete), generator=g)[:PICKS]]
                score = left_out(head, inputs, knobs, picks)
                loss = -(score.mean(1) / columns.sum(1)).sum()
            else:
                joint = fit(head, inputs, knobs, discrete)
                loss = -(joint.log_prob(spare).mean(1) / columns.sum(1)).sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        return fit(head, inputs, knobs, discrete)


def main() -> None:
    """Score every variant on the named tables, paired with the benchmarks' tasks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--tables", required=True, help="comma-separated names")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--discrete", action="store_true")
    parser.add_argument("--variants", help="comma-separated, default every one")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--widths", default="4,8", help="columns per view")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load(Path(args.checkpoint))
    model.head.double().requires_grad_(False)
    names = args.tables.split(",")
    found = evaluate_real.fetch(Path(args.cache))
    variants = VARIANTS if args.discrete else VARIANTS[:3]
    if args.variants:
        variants = tuple(args.variants.split(","))
    results = {}
    for name in names:
        path, ignored = found[name]
        data = evaluate_real.continuous(pd.read_parquet(path), ignored, args.discrete)
        for width in map(int, args.widths.split(",")):
            if data.shape[1] < 2 * evaluate_real.LOW[width]:
                continue
            for rows in ROWS:
                seed = [sum(map(ord, name)), width, rows]
                rng = np.random.default_rng(seed)
                t = evaluate_real.tasks(data, width, rows, TASKS, rng, HELD)
                hidden = queries(t, width)
                spare = validation(data, width, rows, seed, SPARE)
                label = "tabjoint_control_single"
                inputs = capture(model, t, [*seed, 0, sum(map(ord, label))])
                cell = {}
                for variant in variants:
                    joint = tune(model.head, inputs, variant, args.discrete, spare)
                    found_scores = scores(joint, t, hidden)
                    cell[variant] = {
                        q: [round(float(x), 5) for x in v]
                        for q, v in found_scores.items()
                    }
                key = f"{name}/{width}/{rows}"
                results[key] = {**cell, "spare": spare.shape[1]}
                means = {
                    v: round(float(np.mean(s["joint"])), 4) for v, s in cell.items()
                }
                print(key, means, "spare", spare.shape[1], flush=True)
                Path(args.out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
