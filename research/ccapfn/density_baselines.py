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
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import copula
import numpy as np
import torch
from joint import Bars, lattice, log_box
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


def tabpfn_log_density(
    x: np.ndarray,
    y: np.ndarray,
    x_held: np.ndarray,
    y_held: np.ndarray,
    step: float = 0.0,
) -> np.ndarray:
    """Log-density of y_held given x_held per row, from TabPFN fitted on (x, y).

    With a lattice ``step``, the log probability of y_held's level instead: the
    mass of TabPFN's full-support bar distribution half a step either side.
    """
    regressor = _regressor().fit(x, y)
    out = regressor.predict(x_held, output_type="full")
    if not step:
        target = torch.as_tensor(y_held, dtype=out["logits"].dtype)
        return -out["criterion"](out["logits"], target).double().cpu().numpy()
    logits = out["logits"].double().cpu()
    target = torch.as_tensor(y_held, dtype=torch.float64)
    m = len(target)
    bars = Bars(
        torch.zeros(m, 1, dtype=torch.float64), torch.ones(m, 1, dtype=torch.float64),
        torch.ones(m, 1, dtype=torch.bool), logits[:, None],
        out["criterion"].borders.double().cpu(),
    )  # fmt: skip
    low = bars((target - step / 2).view(m, 1, 1))[0]
    high = bars((target + step / 2).view(m, 1, 1))[0]
    return log_box(low, high).view(m).numpy()


def tabpfn(
    t: Table, width: int, g: np.random.Generator, discrete: bool = False
) -> dict[str, torch.Tensor]:
    """Chained TabPFN v2 scores (b,) per query, one random order per task.

    With ``discrete``, columns the context shows on a lattice score level
    probabilities, as the joint heads' do.
    """
    rows = []
    steps = (
        lattice(t.context.double(), t.observed, t.columns).step
        if discrete
        else torch.zeros(t.columns.shape, dtype=torch.float64)
    )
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
            step = float(steps[i, column])
            factors.append(
                tabpfn_log_density(x, context[:, column], x_held, held[:, column], step)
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


def _kernels(
    z: torch.Tensor, centres: torch.Tensor, cov: torch.Tensor, shown: torch.Tensor
) -> torch.Tensor:
    """Log of the mean of N(z; centre, cov) over centres (n, c), for rows z (m, c).

    ``shown`` (m or 1, c) marks each row's cells; the rest are marginalised out.
    """
    on = shown.to(z.dtype).expand_as(z)
    masked = cov * on[:, :, None] * on[:, None, :] + torch.diag_embed(1 - on)
    chol = torch.linalg.cholesky(masked)  # (m, c, c)
    centred = (z[:, None] - centres[None]) * on[:, None]  # (m, n, c)
    white = torch.linalg.solve_triangular(
        chol[:, None], centred.unsqueeze(-1), upper=False
    )[..., 0]
    logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    log_n = -0.5 * ((white**2).sum(-1) + (logdet + on.sum(-1) * copula.LOG2PI)[:, None])
    return torch.logsumexp(log_n, 1) - np.log(len(centres))


@dataclass
class ScoreDensity:
    """A consistent density for one task's held-out rows, on TabPFN's normal scores.

    The density of any subset of a row's cells is the density of their normal
    scores times each cell's Jacobian, the ratio of TabPFN's marginal density
    to the standard normal's at its score.
    """

    z: torch.Tensor  # (m, c) normal scores of the held-out rows
    log_marginal: torch.Tensor  # (m, c) TabPFN's log marginal density per cell
    log_z: Callable[[torch.Tensor], torch.Tensor]  # shown (m or 1, c) -> (m,)

    def log_prob(self, shown: torch.Tensor) -> torch.Tensor:
        """Log p (m,) of the cells ``shown`` (m or 1, c) marks, the rest out."""
        standard = -0.5 * (self.z**2 + copula.LOG2PI)
        return self.log_z(shown) + ((self.log_marginal - standard) * shown).sum(-1)


def tabpfn_gaussian(
    context: np.ndarray, held: np.ndarray, g: np.random.Generator
) -> ScoreDensity:
    """TabPFN's marginals joined by a shrunk Gaussian copula."""
    z_context, z_held, log_marginal = _tabpfn_scores(context, held, g)
    correlation = _shrunk_correlation(z_context)
    return ScoreDensity(
        z_held,
        log_marginal,
        lambda shown: copula._gaussian(z_held, correlation, shown),
    )


def tabpfn_kernels(
    context: np.ndarray, held: np.ndarray, g: np.random.Generator
) -> ScoreDensity:
    """TabPFN's marginals joined by one Gaussian per context row.

    All kernels share the covariance h^2 R (R the shrunk correlation of the
    scores, h chosen by FOLDS-fold cross-validation from BANDWIDTHS): the
    simplest consistent density whose conditionals are nonlinear, a locally
    weighted mixture of the rows near the known cells.
    """
    z_context, z_held, log_marginal = _tabpfn_scores(context, held, g)
    correlation = _shrunk_correlation(z_context)
    fold = torch.arange(len(z_context)) % copula.FOLDS
    everything = torch.ones(1, z_context.shape[1], dtype=torch.bool)
    fits = [
        sum(
            _kernels(
                z_context[fold == k],
                z_context[fold != k],
                h**2 * correlation,
                everything,
            ).sum()
            for k in range(copula.FOLDS)
        )
        for h in BANDWIDTHS
    ]
    cov = BANDWIDTHS[int(np.argmax(fits))] ** 2 * correlation
    return ScoreDensity(
        z_held, log_marginal, lambda shown: _kernels(z_held, z_context, cov, shown)
    )


def _scored(density: ScoreDensity, first: int, second: int) -> dict[str, float]:
    """The three queries from a consistent density over the held-out rows."""
    columns = torch.arange(first + second)

    def log_prob(shown: torch.Tensor) -> np.ndarray:
        return density.log_prob(shown[None]).numpy()

    joint = log_prob(columns >= 0)
    terms = {
        "joint": joint,
        "given": joint - log_prob(columns < first),
        "single": joint - log_prob(columns < first + second - 1),
    }
    return _per_cell(terms, first, second)


def _on_scores(
    fit: Callable[[np.ndarray, np.ndarray, np.ndarray], ScoreDensity],
    t: Table,
    width: int,
    g: np.random.Generator,
) -> dict[str, torch.Tensor]:
    """Scores (b,) per query of a density on TabPFN's scores, fitted per task."""
    rows = []
    for i in range(len(t.columns)):
        first, second = _views(t.columns[i], width)
        order = np.r_[first, second]
        context = t.context[i].double().numpy()[:, order]
        held = t.queries[i].double().numpy()[:, order]
        rows.append(_scored(fit(context, held, g), len(first), len(second)))
    return _stack(rows)


def tabpfn_copula(
    t: Table, width: int, g: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Gaussian-copula scores (b,) per query with TabPFN v2's marginals."""
    return _on_scores(tabpfn_gaussian, t, width, g)


def tabpfn_kernel(
    t: Table, width: int, g: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Kernel-density scores (b,) per query on TabPFN v2's normal scores."""
    return _on_scores(tabpfn_kernels, t, width, g)
