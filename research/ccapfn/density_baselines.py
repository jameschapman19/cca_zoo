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

The TabPFN copula keeps TabPFN's per-column densities and nothing else: each
column's marginal is TabPFN's bar distribution for it given only an independent
noise column (predicted at noise 0, so one fixed density per column), its CDF
maps the column to normal scores, and a Gaussian copula on those scores, shrunk
towards independence by cross-validation as in copula.py, carries the
dependence. It is consistent by construction and differs from the copula
baseline only in its marginals, so it splits chained TabPFN's lead into what
better marginals buy and what modelling the dependence beyond a Gaussian buys.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

import copula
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
BANDWIDTHS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)  # kernel scales tried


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


def _tabpfn_scores(
    context: np.ndarray, held: np.ndarray, g: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TabPFN v2's marginal for each column, as normal scores and log densities.

    Returns the normal scores of the context (n, c) and held-out rows (m, c),
    and each held-out cell's log marginal density (m, c).
    """
    scores, marginal = [], []
    for j in range(context.shape[1]):
        noise = g.standard_normal((len(context), 1))
        out = (
            _regressor()
            .fit(noise, context[:, j])
            .predict(np.zeros((1, 1)), output_type="full")
        )
        logits, criterion = out["logits"], out["criterion"]
        values = torch.as_tensor(np.r_[context[:, j], held[:, j]], dtype=logits.dtype)
        u = criterion.cdf(logits, values)[0].double().clamp(1e-12, 1 - 1e-12)
        scores.append(torch.special.ndtri(u))
        target = torch.as_tensor(held[:, j], dtype=logits.dtype)
        marginal.append(-criterion(logits.expand(len(target), -1), target).double())
    z = torch.stack(scores, 1)
    return z[: len(context)], z[len(context) :], torch.stack(marginal, 1)


def _shrunk_correlation(z: torch.Tensor) -> torch.Tensor:
    """Correlation (c, c) of normal scores z (n, c), shrunk as in copula.fit."""
    everything = torch.ones(1, z.shape[1], dtype=torch.bool)
    rows = torch.ones(1, len(z), dtype=torch.bool)
    fold = torch.arange(len(z)) % copula.FOLDS
    shrinkage = copula.SHRINKAGE.double()
    fits = torch.zeros(len(shrinkage), dtype=torch.float64)
    for k in range(copula.FOLDS):
        train, test = rows & (fold != k), rows & (fold == k)
        cov = copula._shrink(
            copula._correlation(z[None], train, everything)[:, None], shrinkage
        )
        logp = copula._gaussian(z[None, None], cov, everything[:, None, None])
        fits += torch.where(test[:, None], logp, 0.0).sum(-1)[0]
    correlation = copula._correlation(z[None], rows, everything)[0]
    return copula._shrink(correlation, shrinkage[fits.argmax()])


def _kernels(z: torch.Tensor, centres: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Log of the mean of N(z; centre, cov) over centres (n, s), for rows z (m, s)."""
    chol = torch.linalg.cholesky(cov)
    white = torch.linalg.solve_triangular(
        chol, (z[:, None] - centres[None]).unsqueeze(-1), upper=False
    )[..., 0]
    logdet = 2 * torch.diagonal(chol).log().sum()
    log_n = -0.5 * ((white**2).sum(-1) + logdet + z.shape[1] * copula.LOG2PI)
    return torch.logsumexp(log_n, 1) - np.log(len(centres))


def _scored(
    log_z: Callable[[torch.Tensor], torch.Tensor],
    z_held: torch.Tensor,
    log_marginal: torch.Tensor,
    first: int,
    second: int,
) -> dict[str, float]:
    """The three queries from a log-density of normal scores over column subsets."""
    standard = -0.5 * (z_held**2 + copula.LOG2PI)
    columns = torch.arange(first + second)

    def log_prob(shown: torch.Tensor) -> np.ndarray:
        jacobian = ((log_marginal - standard) * shown).sum(-1)
        return (log_z(shown) + jacobian).numpy()

    joint = log_prob(columns >= 0)
    terms = {
        "joint": joint,
        "given": joint - log_prob(columns < first),
        "single": joint - log_prob(columns < first + second - 1),
    }
    return _per_cell(terms, first, second)


def tabpfn_copula(
    t: Table, width: int, g: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Gaussian-copula scores (b,) per query with TabPFN v2's marginals."""
    rows = []
    for i in range(len(t.columns)):
        first, second = _views(t.columns[i], width)
        order = np.r_[first, second]
        context = t.context[i].double().numpy()[:, order]
        held = t.queries[i].double().numpy()[:, order]
        z_context, z_held, log_marginal = _tabpfn_scores(context, held, g)
        correlation = _shrunk_correlation(z_context)

        def log_z(shown: torch.Tensor) -> torch.Tensor:
            return copula._gaussian(z_held, correlation, shown[None])

        rows.append(_scored(log_z, z_held, log_marginal, len(first), len(second)))
    return _stack(rows)


def tabpfn_kernel(
    t: Table, width: int, g: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Kernel-density scores (b,) per query on TabPFN v2's normal scores.

    One Gaussian per context row, all with covariance h^2 R (R the shrunk
    correlation of the scores, h chosen by FOLDS-fold cross-validation from
    BANDWIDTHS): the simplest consistent density whose conditionals are
    nonlinear, a locally weighted mixture of the rows near the known cells.
    """
    rows = []
    for i in range(len(t.columns)):
        first, second = _views(t.columns[i], width)
        order = np.r_[first, second]
        context = t.context[i].double().numpy()[:, order]
        held = t.queries[i].double().numpy()[:, order]
        z_context, z_held, log_marginal = _tabpfn_scores(context, held, g)
        correlation = _shrunk_correlation(z_context)
        fold = torch.arange(len(z_context)) % copula.FOLDS
        fits = [
            sum(
                _kernels(
                    z_context[fold == k], z_context[fold != k], h**2 * correlation
                ).sum()
                for k in range(copula.FOLDS)
            )
            for h in BANDWIDTHS
        ]
        h = BANDWIDTHS[int(np.argmax(fits))]

        def log_z(shown: torch.Tensor) -> torch.Tensor:
            keep = shown.nonzero()[:, 0]
            cov = h**2 * correlation[keep][:, keep]
            return _kernels(z_held[:, keep], z_context[:, keep], cov)

        rows.append(_scored(log_z, z_held, log_marginal, len(first), len(second)))
    return _stack(rows)
