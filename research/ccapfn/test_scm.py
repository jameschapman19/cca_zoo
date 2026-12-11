"""Checks that the SCM prior's densities are exact and agree with its sampling.

Each node's density is checked as a conditional: varying one column of a
sampled row along a grid, the density must integrate to one, and the mass
below the sampled value must be uniform across rows (the probability integral
transform). The grid is x + a sinh(t) for even steps in t, once around the
sample and once around the column's median, so it resolves spreads from 1e-6
to 1e3 standard deviations: near-deterministic nodes, heavy tails and outlying
samples alike.

A warped column's density jumps at every knot of its piecewise-linear warp, so
the trapezoid rule converges only linearly there: about 5e-3 on this grid, and
4x less on a grid 4x finer. Mass is held to 1e-2, which a wrong Jacobian or a
missing term misses by far; the uniformity of the mass below each sample is the
sharper check.

Run: python -m pytest test_scm.py
"""

from __future__ import annotations

import math

import pytest
import torch
from scm import CLUSTERS, draw

GRID = torch.linspace(-22.0, 22.0, 4001, dtype=torch.float64)
MASS = 1e-2


def _draw(widths: list[int], tables: int, rows: int, seed: int) -> tuple:
    """``tables`` tables of ``rows`` rows with the given view widths, ancestral."""
    g = torch.Generator().manual_seed(seed)
    w = torch.tensor([widths] * tables)
    x, model = draw(w, max(widths), rows, g, ancestral=True)
    return x.double(), model


def _along(
    x: torch.Tensor, model: object, column: torch.Tensor, log_density: object
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mass and mass below the sample (b, m) of a density along one column.

    ``column`` (b,) is the varied column; ``log_density(model, rows)`` gives the
    log density (b, n) of rows (b, n, D). The grid joins one sinh grid centred
    at the sample and one at the column's median, so an outlying sample's
    neighbourhood and the bulk of the density are both resolved.
    """
    masses, below = [], []
    for t in range(x.shape[0]):
        rows, model_t = x[t : t + 1], model[t : t + 1]
        c = int(column[t])
        values = rows[0, :, c]
        scale = 1e-6 * values.std()
        spread = scale * torch.sinh(GRID)
        varied = (
            torch.cat(
                [
                    values[:, None] + spread,
                    values.median() + spread.expand(len(values), -1),
                ],
                1,
            )
            .sort(1)
            .values
        )  # (m, 2G)
        grid_rows = rows[0, :, None, :].expand(-1, varied.shape[1], -1).clone()
        grid_rows[..., c] = varied
        flat = grid_rows.reshape(1, -1, rows.shape[-1])
        log_p = log_density(model_t, flat).reshape(varied.shape)
        cumulative = torch.cumulative_trapezoid(log_p.exp().nan_to_num(0), varied)
        at = (varied < values[:, None]).sum(1)  # the sample's own grid point
        masses.append(cumulative[:, -1])
        below.append(cumulative.gather(1, (at - 1).clamp_min(0)[:, None])[:, 0])
    return torch.stack(masses), torch.stack(below)


def _ks(u: torch.Tensor) -> float:
    """Kolmogorov-Smirnov distance of samples from the uniform on [0, 1]."""
    u = u.flatten().sort().values
    n = len(u)
    top = torch.arange(1, n + 1, dtype=u.dtype) / n
    return float(torch.maximum(top - u, u - (top - 1 / n)).max())


@pytest.mark.parametrize("first", [1, 2, 4, 7])
def test_last_node_conditional(first: int) -> None:
    """p(last node | the rest) integrates to one and matches the samples."""
    x, model = _draw([first, 1], tables=24, rows=60, seed=first)
    last = model.slot.gather(1, (model.count - 1)[:, None])[:, 0]

    def conditional(m: object, rows: torch.Tensor) -> torch.Tensor:
        return m.log_prob(rows) - m.log_prob_view(rows, 0)

    mass, below = _along(x, model, last, conditional)
    assert (mass - 1).abs().max() < MASS, (mass - 1).abs().max()
    assert _ks(below / mass) < 1.63 / math.sqrt(below.numel()) * 2


def test_first_node_marginal() -> None:
    """p(first node), the first view's density, integrates to one and fits."""
    x, model = _draw([1, 6], tables=24, rows=60, seed=11)
    first = model.slot[:, 0]
    mass, below = _along(x, model, first, lambda m, rows: m.log_prob_view(rows, 0))
    assert (mass - 1).abs().max() < MASS, (mass - 1).abs().max()
    assert _ks(below / mass) < 1.63 / math.sqrt(below.numel()) * 2


def test_noise_densities_integrate() -> None:
    """Both noise families integrate to one, heavy tails included."""
    _, model = _draw([8, 8], tables=8, rows=10, seed=3)
    model = model.to(torch.float64)
    t = torch.linspace(-15, 15, 60001, dtype=torch.float64)
    e = torch.sinh(t).expand(model.count.shape[0], -1)
    for j in range(model.slot.shape[1]):
        density = model.noise_log_prob(e, j).exp() * torch.cosh(t)
        mass = torch.trapezoid(density, t)
        assert (mass - 1).abs().max() < 1e-6, (j, mass)


def test_layout() -> None:
    """Existing nodes fill existing columns; the first view takes the first nodes."""
    g = torch.Generator().manual_seed(5)
    widths = torch.tensor([[3, 2], [4, 4], [2, 1]])
    x, model = draw(widths, 4, 50, g, ancestral=True)
    columns = (torch.arange(4) < widths[..., None]).reshape(3, 8)
    assert (x[~columns[:, None].expand_as(x)] == 0).all()
    assert (x.std(1)[columns] > 0).all()
    for t in range(3):
        own = model.slot[t, : int(widths[t, 0])]
        assert (own < 4).all() and len(set(own.tolist())) == len(own)
        assert sorted(model.slot[t].tolist()) == list(range(8))
    assert model.log_pi.shape[1] == CLUSTERS
