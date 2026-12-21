"""Oracle, statistical checks and the two classical baselines.

Both baselines predict p(outcome | do(cause = v)) by backdoor adjustment with a
conjugate Bayesian linear regression (``NIGPrior``):

- ``known_graph_nll`` adjusts for the cause's true parents. It is only
  unbiased without a hidden confounder.
- ``pc_ida_nll`` runs PC (causal-learn, Fisher-z tests with test-wise deletion
  of missing cells; a test with too few rows keeps its edge) on the
  observational rows, then local IDA: every parent
  set of the cause that the estimated equivalence class allows gives one
  adjusted predictive, and the prediction is their equal mixture.

The regression uses the observational rows and the rows where the cause itself
was intervened on; adjusting for the cause's parents keeps both valid. The
adjustment averages over the parents' observed values in the observational
rows (the empirical backdoor formula), so the predictive is a mixture of
Student-t densities.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import MV_FisherZ, register_ci_test
from prior import Task
from scipy.special import gammaln, logsumexp
from torch import Tensor

LOG_2PI = math.log(2 * math.pi)


def oracle_nll(task: Task) -> Tensor:
    """(b, q) NLL of the true query samples under the exact do-distribution.

    In the task's standardised units, averaged over each query's samples.
    """
    sd = task.oracle_sd[..., None]
    z = (task.query_samples - task.oracle_mean[..., None]) / sd
    return (0.5 * z**2 + sd.log() + 0.5 * LOG_2PI).mean(-1)


def ks_statistic(samples: Tensor, mean: Tensor, sd: Tensor) -> Tensor:
    """(m,) one-sample KS statistics of (m, s) samples against N(mean, sd)."""
    s = samples.shape[-1]
    z = ((samples - mean[:, None]) / sd[:, None]).double()
    cdf = torch.special.ndtr(z).sort(-1).values
    rank = torch.arange(1, s + 1, dtype=torch.float64, device=samples.device)
    return torch.maximum(rank / s - cdf, cdf - (rank - 1) / s).amax(-1)


def kolmogorov_pvalue(statistic: Tensor, n: int) -> Tensor:
    """Asymptotic KS p-value, with Stephens' (1970) small-sample correction."""
    root = math.sqrt(n)
    lam = (root + 0.12 + 0.11 / root) * statistic.double()
    k = torch.arange(1, 101, dtype=torch.float64, device=statistic.device)
    terms = 2 * (-1) ** (k - 1) * torch.exp(-2 * k**2 * lam[..., None] ** 2)
    return terms.sum(-1).clamp(0, 1)


def uniformity_pvalue(pvalues: Tensor) -> float:
    """KS p-value of a set of p-values against Uniform(0, 1)."""
    p = pvalues.double().flatten().sort().values
    n = p.numel()
    rank = torch.arange(1, n + 1, dtype=torch.float64)
    statistic = torch.maximum(rank / n - p, p - (rank - 1) / n).max()
    return float(kolmogorov_pvalue(statistic, n))


@dataclass(frozen=True)
class NIGPrior:
    """Conjugate prior for a regression in standardised units.

    beta ~ N(0, sigma^2 / precision I) and sigma^2 ~ InvGamma(shape, rate).
    """

    precision: float = 0.1
    shape: float = 1.0
    rate: float = 1.0


def nig_predictive(
    inputs: np.ndarray, outcome: np.ndarray, new: np.ndarray, prior: NIGPrior
) -> tuple[np.ndarray, np.ndarray, float]:
    """Student-t posterior predictive of a conjugate linear regression.

    Args:
        inputs: (n, p) design, intercept included.
        outcome: (n,) responses.
        new: (m, p) designs to predict at.
        prior: the conjugate prior.

    Returns:
        location (m,), scale (m,) and degrees of freedom.
    """
    n, p = inputs.shape
    assert outcome.shape == (n,) and new.shape[1] == p, (outcome.shape, new.shape)
    precision = prior.precision * np.eye(p) + inputs.T @ inputs
    covariance = np.linalg.inv(precision)
    mean = covariance @ (inputs.T @ outcome)
    shape = prior.shape + n / 2
    rate = prior.rate + 0.5 * (outcome @ outcome - mean @ precision @ mean)
    spread = 1 + np.einsum("mp,pq,mq->m", new, covariance, new)
    return new @ mean, np.sqrt(rate / shape * spread), 2 * shape


def student_t_logpdf(
    y: np.ndarray, loc: np.ndarray, scale: np.ndarray, dof: float
) -> np.ndarray:
    """Elementwise log density of a location-scale Student-t."""
    z = (y - loc) / scale
    norm = gammaln((dof + 1) / 2) - gammaln(dof / 2) - 0.5 * math.log(dof * math.pi)
    return norm - np.log(scale) - (dof + 1) / 2 * np.log1p(z**2 / dof)


@dataclass
class _View:
    """One task's context in slot order, as NumPy arrays."""

    values: np.ndarray  # (n, D)
    intervened: np.ndarray  # (n, D) bool
    observed: np.ndarray  # (n, D) bool
    present: np.ndarray  # (D,) bool
    parents: np.ndarray  # (D, D) bool, parents[i, j]: slot i -> slot j

    @classmethod
    def of(cls, task: Task, t: int) -> _View:
        perm = task.scm.perm[t].cpu().numpy()
        weights = task.scm.weights[t].cpu().numpy()
        return cls(
            values=task.values[t].cpu().double().numpy(),
            intervened=task.intervened[t].cpu().numpy(),
            observed=task.observed[t].cpu().numpy(),
            present=task.present[t].cpu().numpy(),
            parents=weights[np.ix_(perm, perm)] != 0,
        )

    @property
    def observational(self) -> np.ndarray:
        """(n,) bool: rows with no intervention."""
        return ~self.intervened.any(-1)


def adjusted_logpdf(
    view: _View,
    cause: int,
    outcome: int,
    parents: list[int] | None,
    value: float,
    y: np.ndarray,
    prior: NIGPrior,
) -> np.ndarray:
    """(s,) log p(y | do(cause = value)) by backdoor adjustment for ``parents``.

    ``parents=None``, or a parent set containing the outcome, means the cause
    cannot affect the outcome: the outcome's own predictive is returned.
    """
    usable = view.observational | (
        view.intervened[:, cause] & (view.intervened.sum(-1) == 1)
    )
    usable = usable & view.observed[:, outcome]
    if parents is None or outcome in parents:
        ones = np.ones((int(usable.sum()), 1))
        loc, scale, dof = nig_predictive(
            ones, view.values[usable, outcome], np.ones((1, 1)), prior
        )
        return student_t_logpdf(y, loc, scale, dof)
    columns = [cause, *parents]
    usable = usable & view.observed[:, columns].all(-1)
    design = np.c_[np.ones(int(usable.sum())), view.values[np.ix_(usable, columns)]]
    adjust = view.observational & view.observed[:, parents].all(-1)
    backdrop = view.values[np.ix_(adjust, parents)]  # (k, |parents|), k >= 1
    new = np.c_[np.ones(len(backdrop)), np.full(len(backdrop), value), backdrop]
    loc, scale, dof = nig_predictive(design, view.values[usable, outcome], new, prior)
    mixture = student_t_logpdf(y[:, None], loc, scale, dof)
    return logsumexp(mixture, axis=1) - math.log(len(backdrop))


def _queries(task: Task, t: int) -> list[tuple[int, int, float, np.ndarray]]:
    """(cause slot, outcome slot, do-value, samples) for each of a task's queries."""
    cause = task.query_intervened[t].int().argmax(-1).cpu().numpy()
    values = task.query_values[t].cpu().double().numpy()
    outcome = task.query_target[t].cpu().numpy()
    samples = task.query_samples[t].cpu().double().numpy()
    return [
        (int(c), int(o), float(values[q, c]), samples[q])
        for q, (c, o) in enumerate(zip(cause, outcome, strict=True))
    ]


def descendants(parents: np.ndarray) -> np.ndarray:
    """(D, D) bool, [i, j]: a directed path leads from i to j (or i == j)."""
    reach = parents | np.eye(len(parents), dtype=bool)
    for _ in range(len(parents)):
        reach = reach | ((reach.astype(int) @ reach.astype(int)) > 0)
    return reach


def known_graph_nll(task: Task, prior: NIGPrior = NIGPrior()) -> Tensor:
    """(b, q) NLL with the true graph: adjust for the cause's parents.

    Averaged over each query's samples, like ``oracle_nll``. Unbiased only
    without a hidden confounder.
    """
    out = np.zeros(task.query_target.shape)
    for t in range(out.shape[0]):
        view = _View.of(task, t)
        reach = descendants(view.parents)
        for q, (cause, outcome, value, y) in enumerate(_queries(task, t)):
            parents = list(np.flatnonzero(view.parents[:, cause]))
            affected = reach[cause, outcome]
            logp = adjusted_logpdf(
                view, cause, outcome, parents if affected else None, value, y, prior
            )
            out[t, q] = -logp.mean()
    return torch.from_numpy(out)


def ida_parent_sets(graph: np.ndarray, node: int) -> list[list[int]]:
    """Local IDA: the parent sets of ``node`` that an estimated CPDAG allows.

    Args:
        graph: causal-learn's endpoint matrix. ``graph[j, i] == -1`` and
            ``graph[i, j] == 1`` mean j -> i; -1 both ways is undirected; 1
            both ways (a conflict PC could not resolve) is read as undirected.
        node: the cause's index.

    Returns:
        The certain parents plus each subset of undirected neighbours that
        adds no new v-structure at ``node`` (Maathuis et al., 2009).
    """
    k = len(graph)
    others = [j for j in range(k) if j != node]
    certain = [j for j in others if graph[j, node] == -1 and graph[node, j] == 1]
    loose = [j for j in others if graph[j, node] == graph[node, j] != 0]

    def adjacent(a: int, b: int) -> bool:
        return graph[a, b] != 0

    sets = []
    for size in range(len(loose) + 1):
        for extra in itertools.combinations(loose, size):
            pairs = itertools.chain(
                itertools.combinations(extra, 2), itertools.product(certain, extra)
            )
            if all(adjacent(a, b) for a, b in pairs):
                sets.append(certain + list(extra))
    return sets


class _SparseFisherZ(MV_FisherZ):
    """Fisher-z with test-wise deletion; too few rows to test reads as dependent.

    A test of two variables given k others needs more than k + 3 rows where all
    of them are observed. With fewer, there is no evidence of independence, so
    the test reports p = 0 and PC keeps the edge.
    """

    def __call__(self, X: int, Y: int, condition_set: list[int] | None = None) -> float:
        given = list(condition_set or [])
        columns = [X, Y, *given]
        rows = int((~np.isnan(self.data[:, columns])).all(-1).sum())
        if rows <= len(given) + 3:
            return 0.0
        return super().__call__(X, Y, condition_set)


register_ci_test("sparse_fisherz", _SparseFisherZ)


def pc_cpdag(view: _View, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """PC on the observational rows: (endpoint matrix, slot of each of its nodes)."""
    slots = np.flatnonzero(view.present)
    observed = view.observed[np.ix_(view.observational, slots)]
    rows = view.values[np.ix_(view.observational, slots)].copy()
    rows[~observed] = np.nan
    found = pc(rows, alpha, "sparse_fisherz", show_progress=False, verbose=False)
    return found.G.graph, slots


def pc_ida_nll(task: Task, prior: NIGPrior = NIGPrior(), alpha: float = 0.05) -> Tensor:
    """(b, q) NLL of PC, then the equal mixture of local IDA's adjusted predictives."""
    out = np.zeros(task.query_target.shape)
    for t in range(out.shape[0]):
        view = _View.of(task, t)
        graph, slots = pc_cpdag(view, alpha)
        node = {int(s): i for i, s in enumerate(slots)}
        for q, (cause, outcome, value, y) in enumerate(_queries(task, t)):
            options = [
                [int(slots[j]) for j in found]
                for found in ida_parent_sets(graph, node[cause])
            ]
            logps = np.stack(
                [
                    adjusted_logpdf(view, cause, outcome, parents, value, y, prior)
                    for parents in options
                ]
            )
            mixture = logsumexp(logps, axis=0) - math.log(len(options))
            out[t, q] = -mixture.mean()
    return torch.from_numpy(out)
