"""Tests for Exp 2's policies."""

from dataclasses import replace

import pytest
import torch
from experiments.exp2 import Exp2Config, choose
from model import InterventionalPFN, ModelConfig, prior_borders
from prior import PriorConfig, observational_covariance, observe, sample_tasks


@pytest.mark.parametrize("policy", ["active", "true_gain", "random"])
def test_ban_keeps_policies_off_the_cause(policy: str) -> None:
    """With the ban, no policy picks the cause or an absent variable."""
    prior = replace(PriorConfig(), queries=1, samples=2, query_reveal=0.0)
    task = sample_tasks(prior, 32, torch.Generator().manual_seed(0), rows=20)
    small = ModelConfig(d_model=32, layers=1, heads=2, ff=64, bins=20)
    torch.manual_seed(0)
    model = InterventionalPFN(small, prior_borders(task.query_samples, 20)).eval()
    config = replace(Exp2Config(), imagined=2, ban_cause=True)
    generator = torch.Generator().manual_seed(1)
    slot, value = choose(policy, model, task, 0, config, generator)
    cause = task.query_intervened[:, 0].int().argmax(-1)
    assert bool((slot != cause).all())
    assert bool(task.present.gather(-1, slot[:, None]).all())
    assert bool(torch.isin(value, torch.tensor(config.grid)).all())


def test_observed_rows_match_the_scm() -> None:
    """Observational rows have the SCM's analytic variances and no do-cell."""
    prior = replace(PriorConfig(), queries=1, samples=1)
    task = sample_tasks(prior, 4, torch.Generator().manual_seed(0), rows=20)
    generator = torch.Generator().manual_seed(1)
    rows = [observe(task, generator) for _ in range(4000)]
    values = torch.cat([r[0] for r in rows], 1)
    assert not bool(rows[0][1].any()) and torch.equal(rows[0][2][:, 0], task.present)
    variance = observational_covariance(task.scm).diagonal(dim1=-2, dim2=-1)
    expected = variance.gather(-1, task.scm.perm).float() / task.scale**2
    ratio = (values.var(1) / expected)[task.present]
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=0.12)
