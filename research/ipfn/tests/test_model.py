"""Milestone 2: the model's symmetries, the bar distribution and resumable training."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from model import BarDistribution, InterventionalPFN, ModelConfig, prior_borders
from prior import PriorConfig, Task, append_rows, repeat_tasks, sample_tasks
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


@pytest.mark.parametrize("drift_weight, rows", [(0.0, "target"), (1.0, "full")])
def test_training_resumes_exactly(
    tmp_path: Path, drift_weight: float, rows: str
) -> None:
    """Four steps in one go equal two steps, a checkpoint, and two more."""
    config = TrainConfig(
        steps=4,
        batch=4,
        validate_every=10_000,
        log_every=1,
        warmup=2,
        drift_weight=drift_weight,
        drift_rows=rows,
        drift_tasks=2,
        drift_imagined=3,
    )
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
    assert all(("drift" in r) == (drift_weight > 0) for r in records if "loss" in r)


def test_bar_cdf_integrates_the_density() -> None:
    """The CDF runs from 0 to 1, integrates the density, and gives uniform PITs."""
    borders = torch.tensor([-2.0, -1.0, -0.2, 0.5, 1.5, 3.0])
    bar = BarDistribution(borders)
    logits = torch.tensor([0.5, -0.3, 0.2, 0.0, 0.8])
    grid = torch.linspace(-30, 30, 120_001)
    cdf = bar.cdf(logits.expand(grid.numel(), -1), grid)
    assert float(cdf[0]) < 1e-6 and float(cdf[-1]) > 1 - 1e-6
    assert bool((cdf.diff() >= -1e-7).all())
    density = bar.log_prob(logits.expand(grid.numel(), -1), grid).exp().double()
    integral = torch.cumulative_trapezoid(density, grid.double())
    assert torch.allclose(cdf[1:].double(), integral, atol=1e-4)
    y = bar.sample(logits.expand(100_000, -1), torch.Generator().manual_seed(1))
    pit = bar.cdf(logits.expand(100_000, -1), y)
    counts = torch.histc(pit, bins=10, min=0, max=1) / 100_000
    assert torch.allclose(counts, torch.full((10,), 0.1), atol=0.006)


def test_bar_samples_follow_the_density() -> None:
    """Sampled bin frequencies and tail spreads match the bar distribution."""
    borders = torch.tensor([-2.0, -1.0, -0.2, 0.5, 1.5, 3.0])
    bar = BarDistribution(borders)
    logits = torch.tensor([0.5, -0.3, 0.2, 0.0, 0.8])
    n = 200_000
    y = bar.sample(logits.expand(n, -1), torch.Generator().manual_seed(0))
    index = (torch.searchsorted(borders, y, right=True) - 1).clamp(0, 4)
    frequency = torch.bincount(index, minlength=5).float() / n
    assert torch.allclose(frequency, torch.softmax(logits, -1), atol=0.005)
    # A half-normal's mean distance is scale * sqrt(2 / pi); its median is the width.
    left = (borders[1] - y[index == 0]).median()
    right = (y[index == 4] - borders[-2]).median()
    assert abs(float(left) - 1.0) < 0.03 and abs(float(right) - 1.5) < 0.04


def test_revealed_cells_condition_the_query() -> None:
    """A revealed cell changes its own query's output; a masked one does not."""
    model, task = _model_and_task(3)
    task = replace(task, query_observed=task.query_intervened.clone())
    other = task.present[:, None] & ~task.query_intervened
    other = other & ~torch.nn.functional.one_hot(task.query_target, 5).bool()
    values = task.query_values + 2.0 * other
    hidden = replace(task, query_values=values)
    shown = replace(hidden, query_observed=task.query_observed | other)
    with torch.no_grad():
        assert torch.allclose(model(task), model(hidden), atol=1e-6)
        assert not torch.allclose(model(task), model(shown), atol=1e-3)


def test_repeated_and_appended_tasks() -> None:
    """Repeats give identical outputs; appended rows enter the context."""
    model, task = _model_and_task(4)
    repeated = repeat_tasks(task, 3)
    with torch.no_grad():
        base, copies = model(task), model(repeated)
    assert torch.allclose(copies[::3], base, atol=1e-5)
    assert torch.allclose(copies[2::3], base, atol=1e-5)
    b, _, D = task.values.shape
    row = torch.zeros(b, 1, D, dtype=torch.bool)
    row[:, 0, 0] = True
    longer = append_rows(task, 3.0 * row.float(), row, row)
    assert longer.values.shape[1] == task.values.shape[1] + 1
    assert torch.equal(longer.interventional_rows, task.interventional_rows + 1)
    with torch.no_grad():
        assert not torch.allclose(model(longer), base, atol=1e-4)


def test_warm_start_with_reveals(tmp_path: Path) -> None:
    """--init copies weights into a fresh run that trains on revealed queries."""
    config = TrainConfig(steps=2, batch=4, validate_every=2, log_every=1, warmup=1)
    device = torch.device("cpu")
    first = train(SMALL, config, tmp_path / "first", device)
    init = str(tmp_path / "first" / "checkpoint.pt")
    warm = replace(config, steps=1, lr=0.0, init=init, query_reveal=0.5)
    second = train(SMALL, warm, tmp_path / "second", device)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(a, b)
    records = [json.loads(line) for line in (tmp_path / "second" / "log.jsonl").open()]
    assert "revealed/64" in records[-1]["validation"]
    settings = json.loads((tmp_path / "second" / "config.json").read_text())
    assert settings["prior"]["query_reveal"] == 0.5
