"""Tests for the curved mechanisms and their Monte Carlo oracle."""

from dataclasses import replace

import torch
from prior import (
    CURVED,
    PriorConfig,
    _mixture_oracle,
    do_moments,
    fixed_queries,
    observational_covariance,
    observe,
    sample_tasks,
    simulate,
)

PLAIN = replace(CURVED, queries=2, samples=1, max_mask=0.0)


def test_mixture_oracle_matches_the_linear_closed_form() -> None:
    """On linear SCMs the simulated do-density agrees with the exact one."""
    generator = torch.Generator().manual_seed(0)
    config = replace(PriorConfig(), queries=4, samples=8)
    task = sample_tasks(config, 64, generator, rows=20)
    scm = task.scm
    cause = scm.perm.gather(-1, task.query_intervened.int().argmax(-1))
    outcome = scm.perm.gather(-1, task.query_target)
    value = torch.linspace(-2, 2, 4).expand(64, -1)
    mean, sd = do_moments(scm, cause, value, outcome)
    samples = mean[..., None] + sd[..., None] * torch.linspace(-2, 2, 8)
    exact = torch.distributions.Normal(mean[..., None], sd[..., None])
    got = _mixture_oracle(scm, cause, value, outcome, samples, 16384, generator)
    assert torch.allclose(got[0] / sd, mean / sd, atol=0.05)
    assert torch.allclose(got[1] / sd, torch.ones_like(sd), atol=0.05)
    gap = got[2] - exact.log_prob(samples)
    assert float(gap.abs().mean()) < 0.02 and float(gap.mean().abs()) < 0.005


def test_curved_oracle_is_the_samples_density() -> None:
    """Curved do-densities integrate to one and match held-out samples' CDF."""
    generator = torch.Generator().manual_seed(1)
    task = sample_tasks(PLAIN, 24, generator, rows=20)
    unit = torch.tensor([-0.8, 0.5])
    task = fixed_queries(task, unit, 20_000, 3.0, generator)
    scm = task.scm
    cause_slot = task.query_intervened[:, 0].int().argmax(-1)
    cause = scm.perm.gather(-1, cause_slot[:, None]).expand(-1, 2)
    outcome = scm.perm.gather(-1, task.query_target)
    value = scm.centre.gather(-1, cause) + unit * 3.0 * scm.spread.gather(-1, cause)
    centre = task.centre.gather(-1, task.query_target)[..., None]
    scale = task.scale.gather(-1, task.query_target)[..., None]
    raw = task.query_samples * scale + centre
    low, high = raw.amin(-1, keepdim=True), raw.amax(-1, keepdim=True)
    grid = low + (high - low) * torch.linspace(-0.1, 1.1, 1201)
    log_prob = _mixture_oracle(scm, cause, value, outcome, grid, 8192, generator)[2]
    step = (high - low)[..., 0] * 1.2 / 1200
    cdf = log_prob.exp().cumsum(-1) * step[..., None]
    assert torch.allclose(cdf[..., -1], torch.ones(24, 2), atol=0.02)
    empirical = (raw[..., None, :] <= grid[..., ::50, None]).float().mean(-1)
    assert float((cdf[..., ::50] - empirical).abs().max()) < 0.04


def test_curved_rows_have_the_pilot_moments() -> None:
    """Fresh observational rows have the SCM's stored means and sds."""
    generator = torch.Generator().manual_seed(2)
    task = sample_tasks(PLAIN, 32, generator, rows=20)
    rows = torch.cat([observe(task, generator)[0] for _ in range(4000)], 1)
    raw = rows * task.scale[:, None] + task.centre[:, None]
    centre = task.scm.centre.gather(-1, task.scm.perm)
    spread = task.scm.spread.gather(-1, task.scm.perm)
    shift = ((raw.mean(1) - centre) / spread)[task.present]
    ratio = (raw.std(1) / spread)[task.present]
    assert float(shift.abs().max()) < 0.2
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=0.2)


def test_straightened_scms_are_linear() -> None:
    """A curved SCM's linear twin simulates the linear mechanisms."""
    generator = torch.Generator().manual_seed(3)
    scm = sample_tasks(PLAIN, 64, generator, rows=20).scm.straightened()
    nothing = torch.zeros(64, 4000, 5, dtype=torch.bool)
    x = simulate(scm, nothing, nothing.float(), generator)
    expected = observational_covariance(scm).diagonal(dim1=-2, dim2=-1)
    ratio = (x.var(1) / expected)[scm.present]
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=0.15, rtol=0)
