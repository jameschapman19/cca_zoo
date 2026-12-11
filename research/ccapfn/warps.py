"""Random smooth monotone warps with exact inverses, shared by the task priors.

A warp maps a standardised column through a random increasing function stored
on a fixed grid of knots, then standardises it again with reference rows. The
inverse undoes both and returns the log-Jacobian, so any prior that warps its
columns keeps an exact density.
"""

from __future__ import annotations

import math

import torch

GRID = (-6.0, 6.0, 257)  # the monotone warp's knots


def monotone_warp(
    z: torch.Tensor,
    g: torch.Generator,
    reference: int,
    features: int = 8,
    tilt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random smooth increasing map per column, with no named family.

    The map's log-slope is a random smooth function, a sum of random Fourier
    features with a random length scale in [0.5, 4] and a random amplitude in
    [0, 3] (0 is linear), so its shape can be convex, concave, sigmoidal or
    stepped. The log-slope is squashed into [-3, 3], so slopes differ by at most
    a factor of e^6 and the map stays invertible in float32. It is integrated on
    a grid over [-6, 6], interpolated, extended linearly beyond the grid, and
    standardised with the moments of the last ``reference`` rows. A ``tilt``
    (b, P) adds tilt * z to each column's log-slope before squashing: above 0
    the map is convex on average and skews the column right, as positive
    quantities such as amounts and durations are.

    Returns the warped rows, the map on its grid (b, P, knots), and the centre
    and width it was standardised with (b, 1, P).
    """
    b, _, width = z.shape
    start, stop, knots = GRID
    grid = torch.linspace(start, stop, knots)
    step = grid[1] - grid[0]
    shape = (b, width, 1, features)
    scale = torch.empty(shape).uniform_(math.log(0.5), math.log(4), generator=g)
    frequency = torch.randn(shape, generator=g) / scale.exp()
    phase = 2 * math.pi * torch.rand(shape, generator=g)
    amplitude = 3 * torch.rand(b, width, 1, 1, generator=g)
    weight = amplitude * torch.randn(shape, generator=g) * math.sqrt(2 / features)
    log_slope = (weight * torch.cos(frequency * grid[:, None] + phase)).sum(-1)
    if tilt is not None:
        log_slope = log_slope + tilt[..., None] * grid
    slope = torch.exp(3 * torch.tanh(log_slope / 3))
    area = torch.cumsum((slope[..., 1:] + slope[..., :-1]) / 2 * step, -1)
    on_grid = torch.cat([torch.zeros(b, width, 1), area], -1)  # (b, P, knots)
    position = (z.mT - grid[0]) / step
    left = position.floor().clamp(0, knots - 2).long()
    low, high = on_grid.gather(2, left), on_grid.gather(2, left + 1)
    out = (low + (position - left) * (high - low)).mT
    centre = out[:, -reference:].mean(1, keepdim=True)
    spread = out[:, -reference:].std(1, keepdim=True)
    return (out - centre) / spread, on_grid, centre, spread


def invert_warp(
    y: torch.Tensor, knots: torch.Tensor, centre: torch.Tensor, width: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The inverse of ``monotone_warp`` at warped rows y (b, m, P).

    Returns the unwarped rows and log |d unwarped / d y| (b, m, P).
    """
    out = y * width + centre
    start, stop, count = GRID
    step = (stop - start) / (count - 1)
    left = torch.searchsorted(knots.contiguous(), out.mT.contiguous()) - 1
    left = left.clamp(0, count - 2)
    low, high = knots.gather(2, left), knots.gather(2, left + 1)
    slope = (high - low) / step
    unwarped = (start + left * step + (out.mT - low) / slope).mT
    return unwarped, width.log() - slope.mT.log()
