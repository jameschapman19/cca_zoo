"""Milestone 3: the conjugate regression, local IDA and the known-graph baseline."""

from dataclasses import replace

import numpy as np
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
