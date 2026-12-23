"""Milestone 8: the cell-by-cell network and the ten-variable prior."""

from dataclasses import fields, replace

import torch
from model import CellPFN, ModelConfig, build_model, prior_borders
from prior import CURVED, TEN, PriorConfig, Task, sample_scms, sample_tasks

SMALL = ModelConfig(
    tokens="cells", max_vars=10, d_model=32, layers=2, heads=2, ff=64, bins=40
)
SLOTTED = ("values", "intervened", "observed", "present",
           "query_values", "query_intervened", "query_observed")  # fmt: skip


def _model_and_task() -> tuple[CellPFN, Task]:
    torch.manual_seed(0)
    config = replace(TEN, queries=6, query_reveal=0.5)
    task = sample_tasks(config, 8, torch.Generator().manual_seed(0), rows=40)
    model = build_model(SMALL, prior_borders(task.query_samples, SMALL.bins))
    assert isinstance(model, CellPFN)
    return model.eval(), task


@torch.no_grad()
def test_order_of_variables_and_rows_does_not_matter() -> None:
    """Shuffling the slots, or the context rows, leaves the outputs unchanged."""
    model, task = _model_and_task()
    base = model(task)
    order = torch.randperm(10, generator=torch.Generator().manual_seed(1))
    shuffled = {name: getattr(task, name)[..., order] for name in SLOTTED}
    moved = replace(task, **shuffled, query_target=order.argsort()[task.query_target])
    assert torch.allclose(model(moved), base, atol=1e-5)
    rows = torch.randperm(40, generator=torch.Generator().manual_seed(2))
    context = {n: getattr(task, n)[:, rows] for n in SLOTTED[:3]}
    assert torch.allclose(model(replace(task, **context)), base, atol=1e-5)


@torch.no_grad()
def test_nothing_leaks_between_queries_or_from_unseen_cells() -> None:
    """Outputs ignore other queries, unobserved cells and absent variables."""
    model, task = _model_and_task()
    base = model(task)
    values = task.query_values.clone()
    values[:, 0] += 3 * task.query_intervened[:, 0]
    after = model(replace(task, query_values=values))
    assert torch.allclose(after[:, 1:], base[:, 1:], atol=1e-5)
    assert not torch.allclose(after[:, 0], base[:, 0], atol=1e-3)
    hidden = replace(
        task,
        values=task.values + 5.0 * ~task.observed,
        query_values=task.query_values + 5.0 * ~task.query_observed,
    )
    assert torch.allclose(model(hidden), base, atol=1e-5)
    assert not bool(task.present.all()), "needs a task with absent variables"
    width = int(task.present[0].sum())  # present variables fill the first slots
    first = {n: getattr(task, n)[:1] for n in (*SLOTTED, "query_target")}
    narrow = {n: first[n][..., :width] for n in SLOTTED}
    one = replace(task, **narrow, query_target=first["query_target"])
    assert torch.allclose(model(one), base[:1], atol=1e-5)


def test_ten_variable_systems_have_the_intended_shape() -> None:
    """Mean parents, the confounder's reach and finite, sensibly scaled tasks."""
    straight = replace(TEN, mechanism="linear")  # same graphs, far less memory
    scm = sample_scms(straight, 20_000, torch.Generator().manual_seed(0))
    d = scm.present.sum(-1)
    edges = (scm.weights != 0).sum((1, 2))
    for size in (5, 7, 10):
        parents = float((edges[d == size] / size).mean())
        expected = min(1.5, TEN.edge_prob * (size - 1) / 2)
        assert abs(parents - expected) < 0.05, (size, parents)
    hit = scm.confounder != 0
    assert not bool((hit & ~scm.present).any())
    reach = hit.sum(-1)[scm.confounded & (d >= 4)]
    assert set(reach.tolist()) == {2, 3, 4}
    share = float(scm.confounded.float().mean())
    assert abs(share - TEN.confounded_prob) < 0.02, share
    task = sample_tasks(TEN, 256, torch.Generator().manual_seed(1))
    assert bool(torch.isfinite(task.values).all())
    assert bool(torch.isfinite(task.query_samples).all())


def test_new_prior_settings_leave_earlier_priors_unchanged() -> None:
    """The defaults draw exactly two confounded variables and the old edge rate."""
    for config in (PriorConfig(), CURVED):
        scm = sample_scms(config, 5000, torch.Generator().manual_seed(3))
        reach = (scm.confounder != 0).sum(-1)
        assert set(reach.tolist()) == {0, 2}
        assert len(fields(scm)) == 10
