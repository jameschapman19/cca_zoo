"""Milestone 1: the prior simulates what the oracle says it should."""

from dataclasses import replace

import torch
from eval import kolmogorov_pvalue, ks_statistic, oracle_nll, uniformity_pvalue
from prior import (
    PriorConfig,
    Task,
    _random_present,
    do_joint,
    do_moments,
    observational_covariance,
    sample_scms,
    sample_tasks,
    simulate,
)
from torch.nn.functional import one_hot

CONFIG = PriorConfig()


def _ks_pvalues(task: Task) -> torch.Tensor:
    b, q, s = task.query_samples.shape
    samples = task.query_samples.reshape(b * q, s)
    mean, sd = task.oracle_mean.reshape(-1), task.oracle_sd.reshape(-1)
    return kolmogorov_pvalue(ks_statistic(samples, mean, sd), s)


def test_task_flags_are_consistent() -> None:
    """Intervened cells are observed, padding never is, one intervention per row."""
    task = sample_tasks(CONFIG, 64, torch.Generator().manual_seed(0))
    b, n, D = task.values.shape
    assert task.intervened.shape == task.observed.shape == (b, n, D)
    assert bool((task.intervened <= task.observed).all())
    assert bool((task.observed <= task.present[:, None]).all())
    assert bool((task.values[~task.observed] == 0).all())
    assert bool((task.intervened.sum(-1) <= 1).all())
    assert bool((task.intervened.any(-1).sum(-1) == task.interventional_rows).all())
    assert bool((task.query_intervened.sum(-1) == 1).all())
    cause = task.query_intervened.float().argmax(-1)
    assert bool((cause != task.query_target).all())
    assert bool(task.present.gather(-1, task.query_target).all())
    d = task.present.sum(-1)
    assert bool((task.present == (torch.arange(D) < d[:, None])).all())


def test_masking_stays_within_budget() -> None:
    """At most about 30% of non-intervened cells are masked in any task."""
    task = sample_tasks(CONFIG, 256, torch.Generator().manual_seed(1))
    free = task.present[:, None] & ~task.intervened
    rate = (free & ~task.observed).sum((1, 2)) / free.sum((1, 2))
    assert float(rate.max()) < CONFIG.max_mask + 0.1


def test_observational_rows_are_standardised() -> None:
    """The observed cells of observational rows have mean 0 and sd 1 per variable."""
    task = sample_tasks(CONFIG, 64, torch.Generator().manual_seed(2))
    weight = (task.observed & ~task.intervened.any(-1, keepdim=True)).float()
    count = weight.sum(1)
    mean = (task.values * weight).sum(1) / count
    var = ((task.values - mean[:, None]) ** 2 * weight).sum(1) / (count - 1)
    present = task.present
    assert torch.allclose(mean[present], torch.zeros_like(mean[present]), atol=1e-4)
    assert torch.allclose(var[present], torch.ones_like(var[present]), atol=1e-3)


def test_intervention_cuts_incoming_edges() -> None:
    """do(X_2) leaves its non-descendants alone and pins X_2 to the do-value."""
    generator = torch.Generator().manual_seed(3)
    b, D = 256, CONFIG.max_vars
    scm = sample_scms(CONFIG, b, generator)
    cause = torch.full((b, 1), 2)  # canonical variable 2 always exists
    value = torch.full((b, 1), 1.5)
    observational_sd = observational_covariance(scm).diagonal(dim1=-2, dim2=-1).sqrt()
    for outcome in range(3):
        mean, sd = do_moments(scm, cause, value, torch.full((b, 1), outcome))
        if outcome < 2:  # canonical order is topological: not descendants of 2
            assert torch.allclose(mean[:, 0], torch.zeros(b), atol=1e-6)
            assert torch.allclose(sd[:, 0], observational_sd[:, outcome].float())
        else:
            assert torch.allclose(mean, value)
            assert bool((sd == 0).all())
    hot = one_hot(cause, D).bool().expand(b, 100, D)
    x = simulate(scm, hot, torch.full((b, 100, D), 1.5), generator)
    assert bool((x[..., 2] == 1.5).all())


def test_interventional_samples_match_the_analytic_do_distribution() -> None:
    """KS p-values of simulated do-samples against the oracle are uniform."""
    config = replace(CONFIG, queries=2, samples=1000)
    task = sample_tasks(config, 300, torch.Generator().manual_seed(4), rows=16)
    p = _ks_pvalues(task)
    assert float((p < 0.01).float().mean()) < 0.03
    assert uniformity_pvalue(p) > 1e-3
    assert int(task.scm.confounded.sum()) > 50


def test_observational_samples_match_the_analytic_marginals() -> None:
    """KS p-values of observational samples against the analytic marginals are flat."""
    generator = torch.Generator().manual_seed(5)
    b, n, D = 300, 1000, CONFIG.max_vars
    scm = sample_scms(CONFIG, b, generator)
    nothing = torch.zeros(b, n, D, dtype=torch.bool)
    x = simulate(scm, nothing, torch.zeros(b, n, D), generator)
    no_cause = torch.full((b, 1), -1)
    for k in range(3):
        mean, sd = do_moments(scm, no_cause, torch.zeros(b, 1), torch.full((b, 1), k))
        p = kolmogorov_pvalue(ks_statistic(x[..., k], mean[:, 0], sd[:, 0]), n)
        assert uniformity_pvalue(p) > 1e-3


def test_oracle_nll_is_the_gaussian_entropy_on_average() -> None:
    """With many samples, the oracle's NLL approaches the do-distribution's entropy."""
    config = replace(CONFIG, queries=4, samples=4000)
    task = sample_tasks(config, 64, torch.Generator().manual_seed(6), rows=16)
    entropy = 0.5 * (1 + torch.log(2 * torch.pi * task.oracle_sd**2))
    assert torch.allclose(oracle_nll(task), entropy, atol=0.06)


def test_do_joint_matches_do_moments() -> None:
    """The joint's outcome marginal is the separately derived do-distribution."""
    config = replace(CONFIG, confounded_prob=0.5)
    scm = sample_scms(config, 128, torch.Generator().manual_seed(7))
    generator = torch.Generator().manual_seed(8)
    cause = _random_present(scm, (128, 6), generator)
    outcome = _random_present(scm, (128, 6), generator, avoid=cause)
    value = torch.randn(128, 6, generator=generator)
    mean, cov = do_joint(scm, cause, value)
    expected_mean, expected_sd = do_moments(scm, cause, value, outcome)
    got_mean = mean.gather(-1, outcome[..., None])[..., 0]
    got_var = cov.diagonal(dim1=-2, dim2=-1).gather(-1, outcome[..., None])[..., 0]
    assert torch.allclose(got_mean.float(), expected_mean, atol=1e-4)
    assert torch.allclose(got_var.sqrt().float(), expected_sd, atol=1e-4)


def test_revealed_queries_have_exact_conditional_oracle() -> None:
    """Outcomes standardised by the conditional oracle are N(0, 1)."""
    config = replace(CONFIG, query_reveal=1.0, queries=64, confounded_prob=0.5)
    task = sample_tasks(config, 512, torch.Generator().manual_seed(9), rows=40)
    revealed = task.query_observed & ~task.query_intervened
    assert bool(revealed.any()) and not bool(revealed.all(-1).any())
    target = torch.nn.functional.one_hot(task.query_target, CONFIG.max_vars).bool()
    assert not bool((revealed & target).any())
    assert not bool((revealed & ~task.present[:, None]).any())
    z = (task.query_samples[..., 0] - task.oracle_mean) / task.oracle_sd
    shown = revealed.any(-1)
    for group in (z[shown], z[~shown]):
        assert abs(float(group.mean())) < 0.02, float(group.mean())
        assert abs(float(group.std()) - 1) < 0.02, float(group.std())
    # Revealing cells narrows the oracle on average.
    unrevealed = sample_tasks(
        replace(config, query_reveal=0.0),
        512,
        torch.Generator().manual_seed(9),
        rows=40,
    )
    assert float(task.oracle_sd[shown].mean()) < float(unrevealed.oracle_sd.mean())
