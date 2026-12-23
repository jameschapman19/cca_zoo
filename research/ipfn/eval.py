"""Oracle, statistical checks, the two classical baselines, drift and EIG.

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

``drift`` measures how far a model's predictive moves, on average, when one of
its own predicted outcomes is added to the context: zero for a coherent
(martingale) predictive. ``drift_loss`` is the same quantity with gradients,
for training (Exp 3). ``expected_information_gain`` scores candidate
interventions by how much an imagined row, drawn from the model one variable at
a time, would change the model's predictive for a set of target queries.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import MV_FisherZ, register_ci_test
from prior import (
    Task,
    append_rows,
    first_plain_query,
    one_query_each,
    repeat_tasks,
    run_experiment,
    take,
    with_query,
)
from scipy.special import gammaln, logsumexp
from torch import Tensor
from torch.nn.functional import one_hot

LOG_2PI = math.log(2 * math.pi)
# Tokens per forward pass without gradients: scoring EIG or drift at once needs
# gigabytes.
SLICE = 2**18


def oracle_nll(task: Task) -> Tensor:
    """(b, q) NLL of the true query samples under the exact do-distribution.

    In the task's standardised units, averaged over each query's samples.
    """
    assert bool(torch.isfinite(task.oracle_log_prob).all()), "tasks have no oracle"
    return -task.oracle_log_prob.mean(-1)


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


def bar_kl(p: Tensor, q: Tensor) -> Tensor:
    """KL(p || q) between bar distributions on the same bins, from bin masses.

    Densities are proportional to mass inside every bin, tails included, so the
    KL reduces to the discrete KL of the masses.
    """
    p, q = p.clamp(min=1e-12), q.clamp(min=1e-12)
    return (p * (p.log() - q.log())).sum(-1)


@torch.no_grad()
def predict(model: torch.nn.Module, task: Task) -> Tensor:
    """``model(task)`` in slices of the batch, to bound memory."""
    b, n, D = task.values.shape
    per_row = D if model.config.tokens == "cells" else 1
    size = max(1, SLICE // ((n + task.query_target.shape[1]) * per_row))
    parts = torch.arange(b, device=task.values.device).split(size)
    return torch.cat([model(take(task, part)) for part in parts])


def drift_statistics(
    base: Tensor, imagined: Tensor, base_mean: Tensor, base_sd: Tensor, means: Tensor
) -> dict[str, Tensor]:
    """Martingale drift from a predictive and its M imagined updates.

    Args:
        base: (n, K) bin masses of p(y | D).
        imagined: (n, M, K) bin masses of p(y | D + row_m).
        base_mean: (n,) mean of p(y | D).
        base_sd: (n,) its sd.
        means: (n, M) means of p(y | D + row_m).

    Returns:
        ``kl``: KL(mean_m p_m || p0), the brief's statistic, per query.
        ``noise``: its Monte Carlo part, sum_k var_m(p_mk) / (2 M mean_m p_mk),
        the value it has for a coherent model at this M.
        ``shift``: (mean_m E_m[y] - E_0[y]) / sd_0, and ``shift_se`` its
        standard error over the M rows.
        ``update``: mean_m KL(p_m || p0), how far one imagined row moves the
        predictive; the scale to judge the drift against.
    """
    n, m, k = imagined.shape
    assert base.shape == (n, k) and means.shape == (n, m), (base.shape, means.shape)
    kl, noise = _mixture_kl(base, imagined)
    return {
        "kl": kl,
        "noise": noise,
        "shift": (means.mean(1) - base_mean) / base_sd,
        "shift_se": means.std(1) / math.sqrt(m) / base_sd,
        "update": bar_kl(imagined, base[:, None]).mean(1),
    }


def _mixture_kl(base: Tensor, imagined: Tensor) -> tuple[Tensor, Tensor]:
    """KL(mean_m p_m || p0) and its Monte Carlo part, per query.

    base: (n, K) masses of p0; imagined: (n, M, K) masses of the p_m.
    """
    m = imagined.shape[1]
    mixture = imagined.mean(1)
    noise = imagined.var(1) / (2 * m * mixture.clamp(min=1e-12))
    return bar_kl(mixture, base), noise.sum(-1)


@torch.no_grad()
def continuations(
    model: torch.nn.Module,
    single: Task,
    logits: Tensor,
    imagined: int,
    rows: str,
    generator: torch.Generator,
) -> Task:
    """Each one-query task M times, each with one imagined row of the query added.

    The query is do(X_c = v) on X_o, with predictive ``logits`` (n, K). With
    ``rows="target"`` (the brief's) the row is (do(X_c = v), X_o = y_m, every
    other cell missing), y_m ~ p(y | D). With ``rows="full"`` every present cell
    is imagined one variable at a time (``imagine_rows``), as EIG does.
    """
    assert rows in ("target", "full"), rows
    many = repeat_tasks(single, imagined)
    intervened = many.query_intervened[:, 0]
    if rows == "full":
        slot = intervened.int().argmax(-1)
        value = (many.query_values[:, 0] * intervened).sum(-1)
        shape = (len(logits), imagined)
        cells = imagine_rows(
            model, single, slot.view(shape), value.view(shape), generator
        )
        values, intervened, observed = (x.flatten(0, 1) for x in cells)
    else:
        D = single.present.shape[1]
        draws = model.bar.sample(logits.repeat_interleave(imagined, 0), generator)
        target = one_hot(many.query_target[:, 0], D).bool()
        values = many.query_values[:, 0] * intervened + draws[:, None] * target
        observed = intervened | target
    return append_rows(many, values[:, None], intervened[:, None], observed[:, None])


def drift_loss(
    model: torch.nn.Module,
    task: Task,
    imagined: int,
    rows: str,
    generator: torch.Generator,
) -> Tensor:
    """(b,) noise-corrected drift of each task's first plain query, with gradients.

    KL(mean_m p(y | D + row_m) || p(y | D)) minus its Monte Carlo part, the
    value a coherent model scores at this M (``drift_statistics``). Penalising
    the uncorrected KL at small M would mostly reward ignoring new rows. The
    imagined rows are sampled without gradients (``continuations``).
    """
    single = first_plain_query(task)
    logits = model(single)[:, 0]
    n, k = logits.shape
    grown = continuations(model, single, logits.detach(), imagined, rows, generator)
    updated = model(grown)[:, 0].view(n, imagined, k)
    base = torch.softmax(logits.float(), -1)
    kl, noise = _mixture_kl(base, torch.softmax(updated.float(), -1))
    return kl - noise


@torch.no_grad()
def drift(
    model: torch.nn.Module,
    task: Task,
    imagined: int,
    generator: torch.Generator,
    rows: str = "target",
) -> dict[str, Tensor]:
    """Drift of each query's predictive under one of its own imagined outcomes.

    For a query do(X_c = v) on X_o, imagine M rows of the query
    (``continuations``), add each to the context, and compare the average
    updated predictive with p(y | D) (``drift_statistics``). Returns (b * q,)
    tensors.
    """
    single = one_query_each(task)
    logits = predict(model, single)[:, 0]
    n, k = logits.shape
    grown = continuations(model, single, logits, imagined, rows, generator)
    updated = predict(model, grown)[:, 0]
    base_mean, base_sd = model.bar.moments(logits)
    means = model.bar.moments(updated)[0].view(n, imagined)
    return drift_statistics(
        torch.softmax(logits, -1),
        torch.softmax(updated, -1).view(n, imagined, k),
        base_mean,
        base_sd,
        means,
    )


@torch.no_grad()
def imagine_rows(
    model: torch.nn.Module,
    task: Task,
    slot: Tensor,
    value: Tensor,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Imagined rows per task under do(X_slot = value), from the model itself.

    The other present variables are drawn one at a time in a random order, each
    from p(X_k | do(X_slot = value), the cells drawn so far, context). A task's m
    rows are queries on one shared context: queries don't see each other, so this
    equals a context per row and costs far less.

    Args:
        model: the PFN.
        task: b tasks; their own queries are ignored.
        slot: (b, m) long, each row's intervened slot.
        value: (b, m) standardised do-values.
        generator: random source.

    Returns:
        values, intervened and observed, each (b, m, D), slot order.
    """
    b, D = task.present.shape
    m = slot.shape[1]
    assert slot.shape == value.shape == (b, m), (slot.shape, value.shape)
    intervened = one_hot(slot, D).bool()
    eligible = task.present[:, None] & ~intervened
    key = torch.rand(b, m, D, generator=generator, device=value.device)
    order = key.masked_fill(~eligible, 2.0).argsort(-1)
    values = value[..., None] * intervened
    observed = intervened.clone()
    for step in range(D - 1):
        target = order[..., step]
        active = eligible.gather(-1, target[..., None])
        if not bool(active.any()):
            break
        query = with_query(task, values, intervened, observed, target)
        draw = model.bar.sample(predict(model, query), generator)
        hot = one_hot(target, D).bool() & active
        values = torch.where(hot, draw[..., None], values)
        observed = observed | hot
    assert bool((observed == task.present[:, None]).all()), (
        "an imagined row is incomplete"
    )
    return values, intervened, observed


def exact_nll(
    model: torch.nn.Module, logits: Tensor, task: Task, points: int = 32
) -> Tensor:
    """(b, q) NLL of the predictives ``logits`` under the exact do-densities.

    Averaged over ``points`` equally likely quantiles of each do-density, so it
    is deterministic and shares no draws with ``task.query_samples``.
    """
    assert logits.shape[:2] == task.oracle_mean.shape, logits.shape
    assert not task.scm.curved, "do-densities are Gaussian only for linear SCMs"
    level = (torch.arange(points, device=logits.device) + 0.5) / points
    z = torch.special.ndtri(level)
    total = torch.zeros_like(task.oracle_mean)
    for point in z:
        total += model.bar.log_prob(logits, task.oracle_mean + point * task.oracle_sd)
    return -total / points


@torch.no_grad()
def expected_information_gain(
    model: torch.nn.Module,
    task: Task,
    slots: Tensor,
    values: Tensor,
    imagined: int,
    generator: torch.Generator,
    form: str = "kl",
    rows: str = "imagined",
) -> Tensor:
    """(b, C) EIG of candidate interventions about each task's queries.

    With ``form="kl"`` (the brief's), EIG(do(X_j = v)) = mean over M imagined
    rows r_m, and over the task's queries, of KL(p(y | D + r_m) || p(y | D)).
    With ``form="entropy"`` it is H(p(y | D)) - mean_m H(p(y | D + r_m)), the
    expected gain in the model's own log score. The two agree when the model is
    coherent, mean_m p(y | D + r_m) = p(y | D); otherwise they differ by
    sum_k (mean_m p_mk - p_0k) * (-log density of p_0 in bin k).

    Two diagnostics replace a belief of the model with the truth. With
    ``rows="true"`` the M rows come from the true SCM. With ``form="truth"`` a row
    is worth the drop in NLL it causes under the exact do-density
    (``exact_nll``). Both together are the best greedy one-step choice for this
    model, up to Monte Carlo noise in the M rows.

    Args:
        model: the PFN.
        task: b tasks; their queries are the targets.
        slots: (b, C) long, candidate slots (present variables).
        values: (b, C) candidate do-values, standardised.
        imagined: M, imagined rows per candidate.
        generator: random source.
        form: "kl", "entropy" or "truth".
        rows: "imagined" by the model or "true".
    """
    b, c = slots.shape
    assert values.shape == (b, c), values.shape
    assert form in ("kl", "entropy", "truth"), form
    assert rows in ("imagined", "true"), rows
    assert bool(task.present.gather(-1, slots).all()), "candidate on an absent slot"
    base = predict(model, task)
    many = repeat_tasks(task, c * imagined)
    slot = slots.repeat_interleave(imagined, 1)
    value = values.repeat_interleave(imagined, 1)
    if rows == "true":
        true = run_experiment(many, slot.reshape(-1), value.reshape(-1), generator)
        grown = append_rows(many, *true)
    else:
        cells = imagine_rows(model, task, slot, value, generator)
        grown = append_rows(many, *(x.flatten(0, 1)[:, None] for x in cells))
    after = predict(model, grown)
    before = base.repeat_interleave(c * imagined, 0)
    if form == "truth":
        gain = exact_nll(model, before, grown) - exact_nll(model, after, grown)
    elif form == "entropy":
        gain = model.bar.entropy(before) - model.bar.entropy(after)
    else:
        gain = bar_kl(torch.softmax(after, -1), torch.softmax(before, -1))
    return gain.mean(-1).view(b, c, imagined).mean(-1)
