"""Stronger baselines for real tables: a Gaussian mixture by BIC, and TabPFN v2.

Both are scored per task on the three queries of the synthetic evaluation: the
whole row, the second view given the first, and the second view's first column
(slot ``width``) given all the others, each as a mean log-likelihood per cell.

The mixture is the classical density estimator a careful analyst would try next
after a copula: full-covariance Gaussian mixtures of 1 to 4 components fitted by
EM to the context, keeping the one with the lowest BIC, conditioned in closed
form by marginalising the mixture.

TabPFN v2's regressor gives a proper density for one column given the others (a
bar distribution in the column's own units), so chaining its regressions in an
order gives a joint density: log p(x) = sum_j log p(x_{o_j} | x_{o_<j}). The
first column in the order has nothing to condition on and TabPFN needs a feature
that varies, so it conditions on one standard normal column drawn independently
of everything, which leaves its true conditional unchanged. The order puts the
first view first and slot ``width`` last, so one chain gives all three queries.
This is the masked approach at full scale: a network trained on far more tables
than ours, made consistent for one order at a time.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture

if TYPE_CHECKING:
    from evaluate_real import Table
    from tabpfn import TabPFNRegressor

COMPONENTS = range(1, 5)
RIDGE = 1e-3  # added to each component's covariance diagonal, in standard units


def _per_cell(
    terms: dict[str, np.ndarray], first: int, second: int
) -> dict[str, float]:
    """Mean log-likelihood per cell of each query from per-row log-densities."""
    return {
        "joint": terms["joint"].mean() / (first + second),
        "given": terms["given"].mean() / second,
        "single": terms["single"].mean(),
    }


def _stack(rows: list[dict[str, float]]) -> dict[str, torch.Tensor]:
    """Per-task scores as (b,) float64 tensors, keyed by query."""
    return {q: torch.tensor([r[q] for r in rows], dtype=torch.float64) for q in rows[0]}


def _views(columns: torch.Tensor, width: int) -> tuple[np.ndarray, np.ndarray]:
    """The present slots of the first view, and of the second with ``width`` last."""
    present = columns.nonzero()[:, 0].numpy()
    second = present[present > width]
    return present[present < width], np.r_[second, width]


def _mixture_log_density(
    model: GaussianMixture, x: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    """Log-density of the columns ``keep`` of ``x`` under the mixture's marginal."""
    parts = [
        np.log(w)
        + multivariate_normal(m[keep], c[np.ix_(keep, keep)]).logpdf(x[:, keep])
        for w, m, c in zip(model.weights_, model.means_, model.covariances_)
    ]
    return logsumexp(np.stack(parts), axis=0)


def mixture(t: Table, width: int, g: np.random.Generator) -> dict[str, torch.Tensor]:
    """Gaussian-mixture scores (b,) per query, the number of components by BIC."""
    rows = []
    for i in range(len(t.columns)):
        first, second = _views(t.columns[i], width)
        order = np.r_[first, second]
        context = t.context[i].double().numpy()[:, order]
        held = t.queries[i].double().numpy()[:, order]
        fits = [
            GaussianMixture(
                k, reg_covar=RIDGE, n_init=3, random_state=int(g.integers(2**31))
            ).fit(context)
            for k in COMPONENTS
            if k < len(context)
        ]
        model = min(fits, key=lambda f: f.bic(context))
        everything = np.arange(len(order))
        joint = _mixture_log_density(model, held, everything)
        terms = {
            "joint": joint,
            "given": joint
            - _mixture_log_density(model, held, everything[: len(first)]),
            "single": joint - _mixture_log_density(model, held, everything[:-1]),
        }
        rows.append(_per_cell(terms, len(first), len(second)))
    return _stack(rows)


@cache
def _regressor() -> TabPFNRegressor:
    """One TabPFN v2 regressor, refitted for every factor."""
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device="auto", random_state=0
    )


def _tabpfn_log_density(
    x: np.ndarray, y: np.ndarray, x_held: np.ndarray, y_held: np.ndarray
) -> np.ndarray:
    """Log-density of y_held given x_held per row, from TabPFN fitted on (x, y)."""
    regressor = _regressor().fit(x, y)
    out = regressor.predict(x_held, output_type="full")
    target = torch.as_tensor(y_held, dtype=out["logits"].dtype)
    return -out["criterion"](out["logits"], target).double().cpu().numpy()


def tabpfn(t: Table, width: int, g: np.random.Generator) -> dict[str, torch.Tensor]:
    """Chained TabPFN v2 scores (b,) per query, one random order per task."""
    rows = []
    for i in range(len(t.columns)):
        first, second = _views(t.columns[i], width)
        order = np.r_[g.permutation(first), g.permutation(second[:-1]), width]
        context = t.context[i].double().numpy()
        held = t.queries[i].double().numpy()
        noise = g.standard_normal((len(context) + len(held), 1))
        factors = []
        for k, column in enumerate(order):
            x = context[:, order[:k]] if k else noise[: len(context)]
            x_held = held[:, order[:k]] if k else noise[len(context) :]
            factors.append(
                _tabpfn_log_density(x, context[:, column], x_held, held[:, column])
            )
        factors = np.stack(factors)
        terms = {
            "joint": factors.sum(0),
            "given": factors[len(first) :].sum(0),
            "single": factors[-1],
        }
        rows.append(_per_cell(terms, len(first), len(second)))
    return _stack(rows)
