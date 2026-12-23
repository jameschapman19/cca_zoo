"""Milestone 3: the conjugate regression, local IDA and the known-graph baseline."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from causallearn.search.ConstraintBased.PC import pc
from eval import (
    NIGPrior,
    descendants,
    ida_parent_sets,
    known_graph_nll,
    nig_predictive,
    oracle_nll,
    student_t_logpdf,
)
from prior import PriorConfig, sample_tasks
from scipy import stats


def test_nig_predictive_recovers_least_squares() -> None:
    """With many rows the posterior predictive centres on the true line."""
    rng = np.random.default_rng(0)
    n = 20_000
    x = rng.normal(size=n)
    y = 0.3 - 1.2 * x + 0.5 * rng.normal(size=n)
    design = np.c_[np.ones(n), x]
    loc, scale, dof = nig_predictive(design, y, np.array([[1.0, 2.0]]), NIGPrior())
    assert abs(loc[0] - (0.3 - 2.4)) < 0.02
    assert abs(scale[0] - 0.5) < 0.01
    assert dof > 1000


def test_student_t_logpdf_matches_scipy() -> None:
    """Our Student-t log density is scipy's."""
    y = np.array([-1.0, 0.2, 3.0])
    loc, scale = np.array([0.0, 0.5, 1.0]), np.array([1.0, 0.3, 2.0])
    ours = student_t_logpdf(y, loc, scale, 5.0)
    theirs = stats.t.logpdf(y, 5.0, loc=loc, scale=scale)
    assert np.allclose(ours, theirs)


def test_descendants_follow_directed_paths() -> None:
    """Reachability follows directed edges only."""
    parents = np.zeros((4, 4), dtype=bool)
    parents[0, 1] = parents[1, 2] = True  # 0 -> 1 -> 2, 3 isolated
    reach = descendants(parents)
    assert reach[0, 2] and reach[1, 2] and not reach[2, 0] and not reach[0, 3]
    assert reach.diagonal().all()


def test_ida_parent_sets_on_an_undirected_chain() -> None:
    """Chain a - b - c: b's parents are {}, {a} or {c}, never both."""
    graph = np.zeros((3, 3), dtype=int)
    for i, j in ((0, 1), (1, 2)):
        graph[i, j] = graph[j, i] = -1
    assert sorted(map(sorted, ida_parent_sets(graph, 1))) == [[], [0], [2]]


def test_ida_parent_sets_keep_certain_parents() -> None:
    """Collider a -> b <- c (as PC oriented): b's only parent set is {a, c}."""
    graph = np.zeros((3, 3), dtype=int)
    for parent in (0, 2):
        graph[parent, 1], graph[1, parent] = -1, 1
    assert ida_parent_sets(graph, 1) == [[0, 2]]


def test_known_graph_approaches_the_oracle() -> None:
    """Without a confounder, the true graph and 200 rows land near the oracle."""
    config = replace(PriorConfig(), queries=16, samples=4)
    task = sample_tasks(
        config, 48, torch.Generator().manual_seed(3), rows=200,
        interventional=torch.full((48,), 100),
    )  # fmt: skip
    excess = known_graph_nll(task) - oracle_nll(task)
    unconfounded = ~task.scm.confounded
    assert float(excess[unconfounded].mean()) < 0.05


def test_pc_keeps_edges_it_cannot_test() -> None:
    """Two variables seen together in only three rows stay adjacent."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(12, 3))
    data[3:, 1] = np.nan  # 0 and 1 are observed together in three rows only
    graph = pc(data, 0.05, "sparse_fisherz", show_progress=False, verbose=False)
    assert graph.G.graph[0, 1] != 0
    assert graph.G.graph[0, 2] == 0  # independent and testable: removed


def test_bar_moments_match_the_density() -> None:
    """Mean, sd and entropy from the bins equal numerical integrals of the density."""
    from model import BarDistribution

    borders = torch.tensor([-2.0, -1.0, -0.2, 0.5, 1.5, 3.0])
    bar = BarDistribution(borders)
    logits = torch.randn(
        3, borders.numel() - 1, generator=torch.Generator().manual_seed(0)
    )
    grid = torch.linspace(-40, 40, 400_001)
    log_density = bar.log_prob(
        logits[:, None].expand(3, grid.numel(), -1), grid.expand(3, -1)
    )
    density = log_density.exp()
    mean = torch.trapezoid(density * grid, grid)
    sd = torch.trapezoid(density * (grid - mean[:, None]) ** 2, grid).sqrt()
    got_mean, got_sd = bar.moments(logits)
    assert torch.allclose(got_mean, mean, atol=1e-3), (got_mean, mean)
    assert torch.allclose(got_sd, sd, atol=1e-3), (got_sd, sd)
    entropy = -torch.trapezoid(density * log_density, grid)
    got = bar.entropy(logits)
    assert torch.allclose(got, entropy, atol=1e-3), (got, entropy)


def test_drift_statistics_separate_noise_from_drift() -> None:
    """Coherent updates leave only Monte Carlo noise; biased ones leave their KL."""
    from eval import bar_kl, drift_statistics

    generator = torch.Generator().manual_seed(1)
    k, n, m = 20, 4000, 8
    base = torch.distributions.Dirichlet(torch.full((k,), 5.0)).sample((1,))[0]
    concentration = 200.0

    def updates(centre: torch.Tensor) -> torch.Tensor:
        torch.manual_seed(int(torch.randint(0, 10**6, (), generator=generator)))
        return torch.distributions.Dirichlet(centre * concentration).sample((n, m))

    zeros, ones = torch.zeros(n), torch.ones(n)
    coherent = drift_statistics(
        base.expand(n, k), updates(base), zeros, ones, torch.zeros(n, m)
    )
    excess = coherent["kl"] - coherent["noise"]
    assert abs(float(excess.mean())) < 0.1 * float(coherent["noise"].mean())
    shifted = torch.roll(base, 1) * 0.3 + base * 0.7
    biased = drift_statistics(
        base.expand(n, k), updates(shifted), zeros, ones, torch.zeros(n, m)
    )
    truth = float(bar_kl(shifted, base))
    got = float((biased["kl"] - biased["noise"]).mean())
    assert abs(got - truth) < 0.1 * truth, (got, truth)


def test_imagined_rows_and_information_gain() -> None:
    """Imagined rows are complete with the do-cell set; EIG is finite and >= 0."""
    from eval import expected_information_gain, imagine_rows
    from model import InterventionalPFN, ModelConfig, prior_borders

    config = replace(PriorConfig(), queries=3, samples=2, max_mask=0.0)
    generator = torch.Generator().manual_seed(2)
    task = sample_tasks(config, 4, generator, rows=30)
    small = ModelConfig(d_model=32, layers=1, heads=2, ff=64, bins=20)
    torch.manual_seed(0)
    model = InterventionalPFN(
        small, prior_borders(task.query_samples, small.bins)
    ).eval()
    slot = task.query_intervened[:, 0].int().argmax(-1)
    value = torch.full((4,), 1.5)
    cells = imagine_rows(model, task, slot[:, None], value[:, None], generator)
    values, intervened, observed = (x[:, 0] for x in cells)
    assert torch.equal(observed, task.present)
    assert torch.equal(values[intervened], value)
    slots = torch.stack([slot, task.query_target[:, 0]], -1)
    gain = expected_information_gain(model, task, slots, torch.ones(4, 2), 3, generator)
    assert gain.shape == (4, 2)
    assert bool(torch.isfinite(gain).all()) and bool((gain >= 0).all())
    gain = expected_information_gain(
        model, task, slots, torch.ones(4, 2), 3, generator, form="entropy"
    )
    assert gain.shape == (4, 2) and bool(torch.isfinite(gain).all())


@pytest.mark.parametrize("rows", ["target", "full"])
def test_drift_loss_matches_drift(rows: str) -> None:
    """The trainable drift equals the measured one on the same imagined rows."""
    from eval import drift, drift_loss
    from model import InterventionalPFN, ModelConfig, prior_borders
    from prior import first_plain_query

    config = replace(PriorConfig(), queries=4, samples=1, query_reveal=0.5)
    task = sample_tasks(config, 6, torch.Generator().manual_seed(3), rows=40)
    small = ModelConfig(d_model=32, layers=1, heads=2, ff=64, bins=20)
    torch.manual_seed(0)
    model = InterventionalPFN(small, prior_borders(task.query_samples, small.bins))
    loss = drift_loss(model, task, 5, rows, torch.Generator().manual_seed(4))
    assert loss.shape == (6,) and loss.requires_grad
    single = first_plain_query(task)
    assert bool((single.query_observed == single.query_intervened).all())
    stats = drift(model, single, 5, torch.Generator().manual_seed(4), rows)
    assert torch.allclose(loss.detach(), stats["kl"] - stats["noise"], atol=1e-6)
    loss.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_exact_nll_and_true_rows() -> None:
    """The exact NLL matches a large sample, and the true-row scores are finite."""
    from eval import exact_nll, expected_information_gain
    from model import InterventionalPFN, ModelConfig, prior_borders

    config = replace(PriorConfig(), queries=3, samples=20_000, max_mask=0.0,
                     query_reveal=0.0)  # fmt: skip
    generator = torch.Generator().manual_seed(5)
    task = sample_tasks(config, 4, generator, rows=30)
    small = ModelConfig(d_model=32, layers=1, heads=2, ff=64, bins=20)
    torch.manual_seed(0)
    borders = prior_borders(task.query_samples, small.bins)
    model = InterventionalPFN(small, borders).eval()
    with torch.no_grad():
        exact = exact_nll(model, model(task), task, points=512)
        sampled = -model.log_prob(task).mean(-1)
    assert torch.allclose(exact, sampled, atol=0.03)
    slot = task.query_intervened[:, 0].int().argmax(-1)
    slots = torch.stack([slot, task.query_target[:, 0]], -1)
    for form in ("kl", "truth"):
        gain = expected_information_gain(
            model, task, slots, torch.ones(4, 2), 3, generator, form, "true"
        )
        assert gain.shape == (4, 2) and bool(torch.isfinite(gain).all())


@torch.no_grad()
def test_predict_in_slices_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slicing the batch gives the outputs of one forward pass, for both networks."""
    import eval as evaluation
    from model import ModelConfig, build_model, prior_borders

    monkeypatch.setattr(evaluation, "SLICE", 400)
    task = sample_tasks(PriorConfig(), 7, torch.Generator().manual_seed(5), rows=30)
    for tokens in ("rows", "cells"):
        torch.manual_seed(0)
        small = ModelConfig(tokens=tokens, d_model=32, layers=1, heads=2, ff=64)
        model = build_model(small, prior_borders(task.query_samples, small.bins))
        assert torch.allclose(evaluation.predict(model, task), model(task), atol=1e-5)
