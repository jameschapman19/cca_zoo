"""Two-view CCA tasks from random structural causal models.

Uses the Apache-2.0 ``sdm.prior`` components NVIDIA ships with Kumo Tabular. A
sampled table's columns are split into two views, so the views are dependent
through the SCM's shared ancestors, in whatever nonlinear way its random
functions make them. Observation noise, nuisance columns and independent
("null") task pairs make the tasks hard and teach a model to find no signal.
"""

from __future__ import annotations

import torch
from sdm import Task
from sdm.prior import (
    NormalRootSampler,
    RandomCauchyDAGSampler,
    UniformInt,
)
from sdm.prior import converters as C
from sdm.prior import functions as F
from sdm.prior.tabular import SchemaSampler, SCMPrior


def _scm_prior() -> SCMPrior:
    return SCMPrior(
        schema_sampler=SchemaSampler(
            Task.regression,
            num_columns=UniformInt(6, 20),
            cat_ratio=0.0,
            max_cardinality=2,
        ),
        dag_sampler=RandomCauchyDAGSampler(num_nodes=UniformInt(12, 30)),
        latent_channels=2,
        root_sampler=NormalRootSampler(),
        random_fn=F.MixtureFunction([F.RandomTree(3, 4), F.RandomTree(2, 3)]),
        parent_merger=F.ConcatParentMerger(),
        numerical_converter=C.IdentityConverter(),
        categorical_converter=C.SoftmaxCategoricalConverter("index"),
    )


class CCATaskSampler:
    """Draws ``(X, Y)`` pairs of views.

    Args:
        rows: Inclusive range of rows per task.
        noise: Range of the per-task observation-noise standard deviation, as a
            multiple of each (standardised) column's, sampled log-uniformly.
        null_probability: Share of tasks whose views come from independent SCM
            samples, so the true canonical correlations are zero.
        nuisance: Inclusive range of extra independent Gaussian columns per view.
    """

    def __init__(
        self,
        rows: tuple[int, int] = (192, 384),
        noise: tuple[float, float] = (0.1, 3.0),
        null_probability: float = 0.15,
        nuisance: tuple[int, int] = (0, 12),
    ) -> None:
        self.rows, self.noise = rows, noise
        self.null_probability, self.nuisance = null_probability, nuisance
        self._prior = _scm_prior()

    def _table(self, n: int, g: torch.Generator) -> torch.Tensor:
        """Standardised columns of one SCM sample, at least four."""
        while True:
            sample = self._prior.sample(n, generator=g)
            if sample is None:
                continue
            table = torch.cat([sample[0].numerical, sample[1].numerical], dim=1).float()
            std = table.std(dim=0)
            table = table[:, std > 1e-6]
            if table.shape[1] >= 4 and torch.isfinite(table).all():
                return (table - table.mean(0)) / table.std(0)

    def _int(self, low: int, high: int, g: torch.Generator) -> int:
        return int(torch.randint(low, high + 1, (1,), generator=g))

    def sample(self, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """One task: views ``X`` (n, p) and ``Y`` (n, q), noisy and standardised."""
        n = self._int(*self.rows, g)
        first = self._table(n, g)
        if float(torch.rand(1, generator=g)) < self.null_probability:
            second = self._table(n, g)
            x = first[
                :, torch.randperm(first.shape[1], generator=g)[: first.shape[1] // 2]
            ]
            y = second[
                :, torch.randperm(second.shape[1], generator=g)[: second.shape[1] // 2]
            ]
        else:
            order = torch.randperm(first.shape[1], generator=g)
            cut = max(2, first.shape[1] // 2)
            x, y = first[:, order[:cut]], first[:, order[cut:]]
        views = []
        low, high = self.noise
        scale = low * (high / low) ** float(torch.rand(1, generator=g))
        for view in (x, y):
            jitter = torch.exp(0.3 * torch.randn(1, view.shape[1], generator=g))
            noisy = view + scale * jitter * torch.randn(view.shape, generator=g)
            extra = torch.randn(n, self._int(*self.nuisance, g), generator=g)
            full = torch.cat([noisy, extra], dim=1)
            views.append((full - full.mean(0)) / full.std(0))
        return views[0], views[1]
