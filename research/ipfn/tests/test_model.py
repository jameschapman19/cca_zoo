"""Milestone 2: the model's symmetries, the bar distribution and resumable training."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from model import BarDistribution, InterventionalPFN, ModelConfig, prior_borders
from prior import PriorConfig, Task, sample_tasks
from train import TrainConfig, train

SMALL = ModelConfig(d_model=64, layers=2, heads=4, ff=128, bins=40)


def _model_and_task(seed: int) -> tuple[InterventionalPFN, Task]:
    torch.manual_seed(seed)
    config = replace(PriorConfig(), queries=6, samples=3)
    task = sample_tasks(config, 4, torch.Generator().manual_seed(seed), rows=40)
    borders = prior_borders(task.query_samples, SMALL.bins)
    return InterventionalPFN(SMALL, borders).eval(), task


def test_outputs_are_invariant_to_context_order() -> None:
    """Shuffling the context rows leaves every query's distribution unchanged."""
    model, task = _model_and_task(0)
    order = torch.randperm(
        task.values.shape[1], generator=torch.Generator().manual_seed(1)
    )
    shuffled = replace(
        task,
        values=task.values[:, order],
        intervened=task.intervened[:, order],
        observed=task.observed[:, order],
    )
    with torch.no_grad():
        assert torch.allclose(model(task), model(shuffled), atol=1e-5)


def test_queries_do_not_see_each_other() -> None:
    """Changing one query row changes only that query's output."""
    model, task = _model_and_task(2)
    values = task.query_values.clone()
    values[:, 0] = values[:, 0] + 3 * task.query_intervened[:, 0]
    changed = replace(task, query_values=values)
    with torch.no_grad():
        before, after = model(task), model(changed)
    assert torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)
    assert not torch.allclose(before[:, 0], after[:, 0], atol=1e-3)


def test_bar_distribution_is_a_density() -> None:
    """The density integrates to one, tails included."""
    borders = torch.tensor([-2.0, -1.0, -0.2, 0.5, 1.5, 3.0])
    bar = BarDistribution(borders)
    logits = torch.randn(3, borders.numel() - 1)
    grid = torch.linspace(-40, 40, 400_001)
    density = bar.log_prob(
        logits[:, None].expand(3, grid.numel(), -1), grid.expand(3, -1)
    )
    mass = torch.trapezoid(density.exp(), grid)
    assert torch.allclose(mass, torch.ones(3), atol=1e-3), mass
    assert bool(torch.isfinite(density).all())


def test_training_resumes_exactly(tmp_path: Path) -> None:
    """Four steps in one go equal two steps, a checkpoint, and two more."""
    config = TrainConfig(steps=4, batch=4, validate_every=10_000, log_every=1, warmup=2)
    device = torch.device("cpu")
    whole = train(SMALL, config, tmp_path / "whole", device)
    train(SMALL, replace(config, steps=2), tmp_path / "split", device)
    split = train(SMALL, config, tmp_path / "split", device)
    for a, b in zip(whole.parameters(), split.parameters(), strict=True):
        assert torch.equal(a, b)
    log = tmp_path / "split" / "log.jsonl"
    records = [json.loads(line) for line in log.open()]
    assert [r["step"] for r in records if "loss" in r] == [1, 2, 3, 4]
    assert records[-1]["step"] == 4 and "validation" in records[-1]
