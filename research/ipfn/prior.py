"""Prior over small structural causal models, with interventions.

Every task is a fresh linear-Gaussian SCM over 3-5 observed variables:

- a random DAG: a random topological order, each forward edge kept with
  probability ``edge_prob``;
- edge weights with magnitude U(0.5, 2) and a random sign, and per-variable
  noise sd U(0.1, 1);
- with probability ``confounded_prob``, one hidden N(0, 1) confounder that
  drives two observed variables (loadings drawn like edge weights) and is
  never shown to the model.

``do(X_j = v)`` cuts every edge into X_j, the confounder's included, and sets
X_j to v. v is uniform over the observational marginal's 95% range, mean
+/- 2 sd, widened by 50% to mean +/- 3 sd.

The simulator runs the mechanisms in topological order. The analytic
interventional moments (``do_moments``) come from a separate route, a matrix
inverse of the mutilated graph, so checking one against the other tests both.

Variables are stored in canonical order, where the DAG is strictly upper
triangular and absent variables (tasks with fewer than ``max_vars``) come
last. The model sees them in slots: present variables in a random order in
the first d slots, padding after. ``perm[t, s]`` is the canonical index of
slot s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor
from torch.nn.functional import one_hot

Device = torch.device | str


@dataclass(frozen=True)
class PriorConfig:
    """Prior and task-shape settings. Defaults follow the brief."""

    min_vars: int = 3
    max_vars: int = 5
    edge_prob: float = 0.5
    weight_low: float = 0.5
    weight_high: float = 2.0
    noise_low: float = 0.1
    noise_high: float = 1.0
    confounded_prob: float = 0.3
    # "uniform": magnitudes U(weight_low, weight_high); "halfnormal": low + |N(0, 1)|
    weight_dist: str = "uniform"
    # "uniform" or "loguniform" over [noise_low, noise_high]
    noise_dist: str = "uniform"
    # do-values ~ U(mean +/- 3 sd): the +/- 2 sd range, widened by 50%
    value_spread: float = 3.0
    max_context: int = 200
    # enough observational rows to standardise with
    min_observational: int = 16
    max_mask: float = 0.3
    queries: int = 32
    # true outcome samples per query
    samples: int = 1
    # Share of queries that also show some of their own row's other cells (each
    # eligible cell with a per-query probability ~ U(0, 1)), so the model learns
    # in-row conditionals p(X_o | do(X_c = v), X_S). Needs samples == 1.
    query_reveal: float = 0.0
    # hook for MLP mechanisms, not implemented yet
    mechanism: str = "linear"


# The brief's bounds let a PFN identify most effects from observational data alone
# (milestone 1). This variant widens them so that shortcut mostly disappears.
WIDENED = PriorConfig(
    weight_dist="halfnormal",
    weight_low=0.2,
    noise_dist="loguniform",
    noise_low=0.05,
    noise_high=2.0,
)


@dataclass
class SCM:
    """A batch of SCMs in canonical order (see the module docstring).

    Attributes:
        weights: (b, D, D), ``weights[t, i, j]`` is the edge i -> j; strictly
            upper triangular.
        noise: (b, D) noise sd, zero for absent variables.
        confounder: (b, D) hidden confounder's loadings, nonzero on two
            variables or none.
        present: (b, D) bool.
        perm: (b, D) long, the canonical index of each slot.
    """

    weights: Tensor
    noise: Tensor
    confounder: Tensor
    present: Tensor
    perm: Tensor

    @property
    def confounded(self) -> Tensor:
        """(b,) bool: whether the task has a hidden confounder."""
        return (self.confounder != 0).any(-1)


@dataclass
class Task:
    """A batch of tasks in slot order, standardised by the observational rows.

    Attributes:
        values: (b, n, D) context values, zero where unobserved.
        intervened: (b, n, D) bool.
        observed: (b, n, D) bool.
        present: (b, D) bool.
        query_values: (b, q, D), the do-value in the intervened slot, the
            revealed values in revealed slots, zero elsewhere.
        query_intervened: (b, q, D) bool, one-hot.
        query_observed: (b, q, D) bool, the query row's cells the model sees:
            the do-value and any revealed cells.
        query_target: (b, q) long, the slot of the outcome variable.
        query_samples: (b, q, s), true samples of the outcome under the
            intervention.
        oracle_mean: (b, q), mean of the analytic do-distribution, given the
            revealed cells.
        oracle_sd: (b, q), its sd.
        centre: (b, D), the standardisation's centre in slot order.
        scale: (b, D), its scale.
        interventional_rows: (b,) long, how many context rows are
            interventional (they are the last ones).
        scm: the tasks' SCMs, canonical order and raw units.
    """

    values: Tensor
    intervened: Tensor
    observed: Tensor
    present: Tensor
    query_values: Tensor
    query_intervened: Tensor
    query_observed: Tensor
    query_target: Tensor
    query_samples: Tensor
    oracle_mean: Tensor
    oracle_sd: Tensor
    centre: Tensor
    scale: Tensor
    interventional_rows: Tensor
    scm: SCM


def _uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    generator: torch.Generator,
    device: Device,
) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=generator, device=device)


def _weights(
    shape: tuple[int, ...],
    config: PriorConfig,
    generator: torch.Generator,
    device: Device,
) -> Tensor:
    """Edge weights and confounder loadings: a random sign times a magnitude."""
    sign = torch.randint(0, 2, shape, generator=generator, device=device) * 2 - 1
    low, high = config.weight_low, config.weight_high
    if config.weight_dist == "uniform":
        magnitude = _uniform(shape, low, high, generator, device)
    elif config.weight_dist == "halfnormal":
        normal = torch.randn(shape, generator=generator, device=device)
        magnitude = low + normal.abs()
    else:
        raise ValueError(f"unknown weight_dist {config.weight_dist!r}")
    return magnitude * sign


def _noise(
    shape: tuple[int, ...],
    config: PriorConfig,
    generator: torch.Generator,
    device: Device,
) -> Tensor:
    """Noise sds."""
    low, high = config.noise_low, config.noise_high
    if config.noise_dist == "uniform":
        return _uniform(shape, low, high, generator, device)
    if config.noise_dist == "loguniform":
        log = _uniform(shape, math.log(low), math.log(high), generator, device)
        return log.exp()
    raise ValueError(f"unknown noise_dist {config.noise_dist!r}")


def sample_scms(
    config: PriorConfig, batch: int, generator: torch.Generator, device: Device = "cpu"
) -> SCM:
    """Draw a batch of SCMs from the prior."""
    if config.mechanism != "linear":
        raise NotImplementedError(f"mechanism {config.mechanism!r} doesn't exist yet")
    D = config.max_vars
    shape = (batch, D, D)
    sizes = (config.min_vars, D + 1)
    d = torch.randint(*sizes, (batch,), generator=generator, device=device)
    present = torch.arange(D, device=device) < d[:, None]
    both = present[:, :, None] & present[:, None, :]
    forward = torch.ones(D, D, dtype=torch.bool, device=device).triu(1)
    coin = torch.rand(shape, generator=generator, device=device) < config.edge_prob
    edges = forward & both & coin
    weights = _weights(shape, config, generator, device) * edges
    noise = _noise((batch, D), config, generator, device) * present

    # The confounder hits two distinct present variables, picked by a random key.
    key = torch.rand(batch, D, generator=generator, device=device)
    pair = key.masked_fill(~present, 2.0).argsort(-1)[:, :2]
    hit = torch.zeros(batch, D, dtype=torch.bool, device=device).scatter(1, pair, True)
    coin = torch.rand(batch, generator=generator, device=device)
    confounded = coin < config.confounded_prob
    loading = _weights((batch, D), config, generator, device)
    confounder = loading * (hit & confounded[:, None])

    # Slots: present variables in a random order, then padding in canonical order.
    order = torch.rand(batch, D, generator=generator, device=device)
    order = order.masked_fill(~present, 2.0) + torch.arange(D, device=device) * ~present
    return SCM(weights, noise, confounder, present, order.argsort(-1))


def simulate(
    scm: SCM, intervened: Tensor, value: Tensor, generator: torch.Generator
) -> Tensor:
    """Draw rows in canonical order.

    Args:
        scm: the SCMs, batch b.
        intervened: (b, n, D) bool, which cells are set by an intervention.
        value: (b, n, D), the values they are set to.
        generator: random source.

    Returns:
        (b, n, D) samples, zero for absent variables.
    """
    b, n, D = intervened.shape
    assert scm.weights.shape == (b, D, D), (scm.weights.shape, intervened.shape)
    assert value.shape == intervened.shape, (value.shape, intervened.shape)
    device = intervened.device
    noise = torch.randn(b, n, D, generator=generator, device=device)
    noise = noise * scm.noise[:, None]
    hidden = torch.randn(b, n, generator=generator, device=device)
    x = torch.zeros(b, n, D, device=device)
    for k in range(D):  # canonical order is topological
        parents = (x * scm.weights[:, None, :, k]).sum(-1)
        drive = parents + hidden * scm.confounder[:, None, k] + noise[..., k]
        x[..., k] = torch.where(intervened[..., k], value[..., k], drive)
    return x * scm.present[:, None]


def _total_effects(weights: Tensor) -> Tensor:
    """(I - W)^-1, for row vectors x = (noise + hidden * loading) (I - W)^-1."""
    D = weights.shape[-1]
    eye = torch.eye(D, device=weights.device, dtype=weights.dtype)
    return torch.linalg.inv(eye - weights)


def observational_covariance(scm: SCM) -> Tensor:
    """(b, D, D) analytic observational covariance, canonical order, float64."""
    total = _total_effects(scm.weights.double())
    from_noise = total * scm.noise.double()[..., None]
    from_hidden = (scm.confounder.double()[:, None] @ total)[:, 0]
    return from_noise.mT @ from_noise + from_hidden[:, :, None] * from_hidden[:, None]


def do_moments(
    scm: SCM, cause: Tensor, value: Tensor, outcome: Tensor
) -> tuple[Tensor, Tensor]:
    """Analytic mean and sd of X_outcome under do(X_cause = value).

    Args:
        scm: the SCMs, batch b.
        cause: (b, q) long canonical index; -1 means no intervention.
        value: (b, q) do-values.
        outcome: (b, q) long canonical index.

    Returns:
        mean and sd, each (b, q).
    """
    b, q = cause.shape
    assert value.shape == outcome.shape == (b, q), (value.shape, outcome.shape)
    D = scm.weights.shape[-1]
    cut = one_hot(cause.clamp(min=0), D).bool() & (cause[..., None] >= 0)
    keep = (~cut).double()  # (b, q, D)
    # Cut the edges into the cause.
    weights = scm.weights.double()[:, None] * keep[:, :, None, :]
    total = _total_effects(weights)  # (b, q, D, D)
    noise = scm.noise.double()[:, None] * keep
    loading = scm.confounder.double()[:, None] * keep
    # Total effect of every variable on the outcome: (b, q, D).
    to_outcome = total.gather(-1, outcome[..., None, None].expand(b, q, D, 1))[..., 0]
    from_cause = to_outcome.gather(-1, cause.clamp(min=0)[..., None])[..., 0]
    mean = value.double() * from_cause * cut.any(-1)
    variance = ((noise * to_outcome) ** 2).sum(-1) + (loading * to_outcome).sum(-1) ** 2
    return mean.float(), variance.sqrt().float()


def do_joint(scm: SCM, cause: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
    """Analytic joint mean and covariance of all variables under do(X_cause = value).

    Args:
        scm: the SCMs, batch b.
        cause: (b, q) long canonical index.
        value: (b, q) do-values.

    Returns:
        mean (b, q, D) and covariance (b, q, D, D), canonical order, float64. The
        cause's row and column of the covariance are zero.
    """
    b, q = cause.shape
    assert value.shape == (b, q), value.shape
    D = scm.weights.shape[-1]
    keep = 1.0 - one_hot(cause, D).double()  # (b, q, D)
    weights = scm.weights.double()[:, None] * keep[:, :, None, :]
    total = _total_effects(weights)  # (b, q, D, D), row i: effects of i
    from_cause = total.gather(-2, cause[..., None, None].expand(b, q, 1, D))[..., 0, :]
    mean = value.double()[..., None] * from_cause
    from_noise = total * (scm.noise.double()[:, None] * keep)[..., None]
    loading = (scm.confounder.double()[:, None] * keep)[:, :, None] @ total
    covariance = from_noise.mT @ from_noise + loading.mT @ loading
    return mean, covariance


def conditional_moments(
    mean: Tensor, covariance: Tensor, outcome: Tensor, given: Tensor, values: Tensor
) -> tuple[Tensor, Tensor]:
    """Mean and sd of one Gaussian coordinate given others.

    Args:
        mean: (b, q, D).
        covariance: (b, q, D, D).
        outcome: (b, q) long index of the coordinate.
        given: (b, q, D) bool, the conditioning coordinates (not the outcome).
        values: (b, q, D), their values (ignored elsewhere).

    Returns:
        mean and sd, each (b, q), float64.
    """
    b, q, D = mean.shape
    assert not bool(given.gather(-1, outcome[..., None]).any()), "outcome is given"
    g = given.double()
    # Restrict to the given block by zeroing the rest and putting ones on its
    # diagonal, so a single batched solve handles every conditioning pattern.
    block = covariance * g[..., :, None] * g[..., None, :]
    block = block + torch.diag_embed(1.0 - g)
    index = outcome[..., None, None].expand(b, q, D, 1)
    cross = covariance.gather(-1, index)[..., 0] * g  # (b, q, D)
    weights = torch.linalg.solve(block, cross[..., None])[..., 0]
    shift = (weights * (values.double() - mean) * g).sum(-1)
    centre = mean.gather(-1, outcome[..., None])[..., 0] + shift
    variance = covariance.gather(-1, index)[..., 0].gather(-1, outcome[..., None])
    variance = variance[..., 0] - (weights * cross).sum(-1)
    return centre, variance.clamp(min=0).sqrt()


def _to_slots(canonical: Tensor, perm: Tensor) -> Tensor:
    """Reorder the last axis of (b, ..., D) from canonical to slot order."""
    shape = (perm.shape[0], *([1] * (canonical.dim() - 2)), perm.shape[-1])
    return canonical.gather(-1, perm.view(shape).expand_as(canonical))


def _random_present(
    scm: SCM,
    shape: tuple[int, int],
    generator: torch.Generator,
    avoid: Tensor | None = None,
) -> Tensor:
    """A uniform present canonical variable per entry, never ``avoid`` if given."""
    b, m = shape
    D = scm.present.shape[-1]
    allowed = scm.present[:, None].expand(b, m, D)
    if avoid is not None:
        allowed = allowed & (torch.arange(D, device=avoid.device) != avoid[..., None])
    key = torch.rand(b, m, D, generator=generator, device=scm.present.device)
    return key.masked_fill(~allowed, -1.0).argmax(-1)


def _do_values(
    scm: SCM, cause: Tensor, spread: float, generator: torch.Generator
) -> Tensor:
    """Uniform over the cause's observational mean +/- spread sd (all means are 0)."""
    sd = observational_covariance(scm).diagonal(dim1=-2, dim2=-1).sqrt().float()
    unit = 2 * torch.rand(cause.shape, generator=generator, device=cause.device) - 1
    return unit * spread * sd.gather(-1, cause)


def _sample_queries(
    config: PriorConfig, scm: SCM, generator: torch.Generator
) -> tuple[Tensor, ...]:
    """Queries do(X_cause = v) on another present outcome, canonical order.

    Returns cause, outcome, value, the cause's one-hot, the full draws
    (b, q * s, D), the outcome samples (b, q, s), the revealed cells, and the
    oracle's mean and sd given them.
    """
    batch, D = scm.present.shape
    device = scm.present.device
    q, s = config.queries, config.samples
    q_cause = _random_present(scm, (batch, q), generator)
    q_outcome = _random_present(scm, (batch, q), generator, avoid=q_cause)
    q_value = _do_values(scm, q_cause, config.value_spread, generator)
    q_hot = one_hot(q_cause, D).bool()
    repeated = q_hot.repeat_interleave(s, 1)
    set_to = q_value.repeat_interleave(s, 1)[..., None] * repeated
    draws = simulate(scm, repeated, set_to, generator)
    outcome = q_outcome.repeat_interleave(s, 1)[..., None]
    samples = draws.gather(-1, outcome)[..., 0].view(batch, q, s)
    revealed = torch.zeros(batch, q, D, dtype=torch.bool, device=device)
    if config.query_reveal > 0:
        assert s == 1, "revealed cells must come from the query's single draw"
        shape = (batch, q, 1)
        shows = torch.rand(shape, generator=generator, device=device)
        rate = torch.rand(shape, generator=generator, device=device)
        cells = torch.rand(batch, q, D, generator=generator, device=device)
        eligible = scm.present[:, None] & ~q_hot & ~one_hot(q_outcome, D).bool()
        revealed = (shows < config.query_reveal) & (cells < rate) & eligible
        joint_mean, joint_cov = do_joint(scm, q_cause, q_value)
        mean, sd = conditional_moments(
            joint_mean, joint_cov, q_outcome, revealed, draws.double()
        )
        mean, sd = mean.float(), sd.float()
    else:
        mean, sd = do_moments(scm, q_cause, q_value, q_outcome)
    return q_cause, q_outcome, q_value, q_hot, draws, samples, revealed, mean, sd


def sample_tasks(
    config: PriorConfig,
    batch: int,
    generator: torch.Generator,
    device: Device = "cpu",
    rows: int | None = None,
    interventional: Tensor | None = None,
) -> Task:
    """A batch of tasks sharing one context size, on fresh SCMs.

    Args:
        config: the prior.
        batch: number of tasks.
        generator: random source, on ``device``.
        device: where to build the tasks.
        rows: context size; uniform on [min_observational, max_context] if None.
        interventional: (batch,) interventional rows per task; uniform on
            [0, rows - min_observational] if None.

    Returns:
        The tasks, standardised, in slot order.
    """
    D = config.max_vars
    low, high = config.min_observational, config.max_context
    scm = sample_scms(config, batch, generator, device)
    if rows is None:
        rows = int(torch.randint(low, high + 1, (), generator=generator, device=device))
    assert low <= rows <= high, rows
    if interventional is None:
        coin = torch.rand(batch, generator=generator, device=device)
        interventional = (coin * (rows - low + 1)).long()
    assert interventional.shape == (batch,), interventional.shape
    assert int(interventional.max()) <= rows - low, int(interventional.max())

    # Context: observational rows first, then single-variable interventions.
    is_int = torch.arange(rows, device=device) >= rows - interventional[:, None]
    cause = _random_present(scm, (batch, rows), generator)
    do_value = _do_values(scm, cause, config.value_spread, generator)
    hot = one_hot(cause, D).bool() & is_int[..., None]
    x = simulate(scm, hot, do_value[..., None] * hot, generator)

    # Mask a per-task share of non-intervened present cells. The first two rows
    # are observational and never masked, so every variable can be standardised.
    rate = config.max_mask * torch.rand(batch, 1, 1, generator=generator, device=device)
    masked = torch.rand(batch, rows, D, generator=generator, device=device) < rate
    masked = masked & ~hot & (torch.arange(rows, device=device) >= 2)[None, :, None]
    observed = scm.present[:, None] & ~masked

    queries = _sample_queries(config, scm, generator)
    q_cause, q_outcome, q_value, q_hot, draws, samples, revealed, mean, sd = queries
    s = config.samples

    # Standardise by the observed cells of the observational rows.
    weight = (observed & ~is_int[..., None]).float()
    count = weight.sum(1)
    assert bool((count[scm.present] >= 2).all())
    centre = (x * weight).sum(1) / count.clamp(min=1)
    variance = (((x - centre[:, None]) * weight) ** 2).sum(1) / (count - 1).clamp(min=1)
    scale = variance.sqrt().masked_fill(~scm.present, 1.0)
    z = (x - centre[:, None]) / scale[:, None] * observed

    o_centre, o_scale = centre.gather(-1, q_outcome), scale.gather(-1, q_outcome)
    c_centre, c_scale = centre.gather(-1, q_cause), scale.gather(-1, q_cause)
    q_values = ((q_value - c_centre) / c_scale)[..., None] * q_hot
    shown = (draws[:, ::s] - centre[:, None]) / scale[:, None] * revealed
    q_values = q_values + shown
    return Task(
        values=_to_slots(z, scm.perm),
        intervened=_to_slots(hot, scm.perm),
        observed=_to_slots(observed, scm.perm),
        present=_to_slots(scm.present, scm.perm),
        query_values=_to_slots(q_values, scm.perm),
        query_intervened=_to_slots(q_hot, scm.perm),
        query_observed=_to_slots(q_hot | revealed, scm.perm),
        query_target=scm.perm.argsort(-1).gather(-1, q_outcome),
        query_samples=(samples - o_centre[..., None]) / o_scale[..., None],
        oracle_mean=(mean - o_centre) / o_scale,
        oracle_sd=sd / o_scale,
        centre=_to_slots(centre, scm.perm),
        scale=_to_slots(scale, scm.perm),
        interventional_rows=interventional,
        scm=scm,
    )


def repeat_tasks(task: Task, k: int) -> Task:
    """Each task repeated k times in a row along the batch: (b * k) tasks."""

    def rep(x: Tensor) -> Tensor:
        return x.repeat_interleave(k, 0)

    scm = SCM(*(rep(getattr(task.scm, f.name)) for f in fields(SCM)))
    tensors = {
        f.name: rep(getattr(task, f.name)) for f in fields(Task) if f.name != "scm"
    }
    return Task(**tensors, scm=scm)


def append_rows(
    task: Task, values: Tensor, intervened: Tensor, observed: Tensor
) -> Task:
    """The tasks with extra context rows (b, m, D), slot order and standardised."""
    b, m, D = values.shape
    assert intervened.shape == observed.shape == (b, m, D), (intervened.shape, b, m)
    assert task.values.shape[0] == b and task.values.shape[2] == D
    return replace(
        task,
        values=torch.cat([task.values, values * observed], 1),
        intervened=torch.cat([task.intervened, intervened], 1),
        observed=torch.cat([task.observed, observed], 1),
        interventional_rows=task.interventional_rows + intervened.any(-1).sum(-1),
    )


def one_query_each(task: Task) -> Task:
    """(b * q) tasks with one query each: every task's context, once per query."""
    b, q = task.query_target.shape
    per_query = {"oracle_mean", "oracle_sd"}

    def split(name: str, x: Tensor) -> Tensor:
        if name.startswith("query_") or name in per_query:
            return x.reshape(b * q, 1, *x.shape[2:])
        return x.repeat_interleave(q, 0)

    scm = SCM(*(getattr(task.scm, f.name).repeat_interleave(q, 0) for f in fields(SCM)))
    names = [f.name for f in fields(Task) if f.name != "scm"]
    return Task(**{name: split(name, getattr(task, name)) for name in names}, scm=scm)


def first_plain_query(task: Task) -> Task:
    """Each task with one query: its first query that shows only the do cell."""
    b, q = task.query_target.shape
    plain = (task.query_observed == task.query_intervened).all(-1)
    assert bool(plain.any(-1).all()), "a task has no query without revealed cells"
    first = plain.int().argmax(-1)
    index = torch.arange(b, device=first.device) * q + first
    return take(one_query_each(task), index)


def with_query(
    task: Task, values: Tensor, intervened: Tensor, observed: Tensor, target: Tensor
) -> Task:
    """The tasks with one new query each, with no samples or oracle.

    Args:
        task: b tasks.
        values: (b, D) standardised query-row values, slot order.
        intervened: (b, D) bool, the do cell.
        observed: (b, D) bool, the cells the query shows.
        target: (b,) long, the slot asked about.
    """
    b, D = values.shape
    assert intervened.shape == observed.shape == (b, D) and target.shape == (b,)
    assert bool((intervened <= observed).all())
    zeros = torch.zeros(b, 1, device=values.device)
    return replace(
        task,
        query_values=(values * observed)[:, None],
        query_intervened=intervened[:, None],
        query_observed=observed[:, None],
        query_target=target[:, None],
        query_samples=zeros[..., None],
        oracle_mean=zeros,
        oracle_sd=zeros + 1,
    )


def _canonical(slots: Tensor, perm: Tensor) -> Tensor:
    """Reorder (b, D) from slot to canonical order."""
    return torch.zeros_like(slots).scatter(-1, perm, slots)


def fixed_queries(
    task: Task,
    unit: Tensor,
    samples: int,
    spread: float,
    generator: torch.Generator,
) -> Task:
    """The tasks asking their first query's cause and outcome at fixed do-values.

    Args:
        task: b tasks.
        unit: (q,) do-values in [-1, 1]; the value is unit * spread * the cause's
            true observational sd, as in ``_do_values``.
        samples: true outcome samples per query.
        spread: the prior's ``value_spread``.
        generator: random source.
    """
    scm, (b, D), q = task.scm, task.present.shape, unit.numel()
    cause_slot = task.query_intervened[:, 0].int().argmax(-1)
    outcome_slot = task.query_target[:, 0]
    cause = scm.perm.gather(-1, cause_slot[:, None]).expand(b, q)
    outcome = scm.perm.gather(-1, outcome_slot[:, None]).expand(b, q)
    sd = observational_covariance(scm).diagonal(dim1=-2, dim2=-1).sqrt().float()
    value = unit.to(sd.device) * spread * sd.gather(-1, cause)
    hot = one_hot(cause, D).bool().repeat_interleave(samples, 1)
    set_to = value.repeat_interleave(samples, 1)[..., None] * hot
    draws = simulate(scm, hot, set_to, generator)
    index = outcome.repeat_interleave(samples, 1)[..., None]
    raw = draws.gather(-1, index)[..., 0].view(b, q, samples)
    mean, sd_do = do_moments(scm, cause, value, outcome)
    o_centre = task.centre.gather(-1, outcome_slot[:, None])
    o_scale = task.scale.gather(-1, outcome_slot[:, None])
    c_centre = task.centre.gather(-1, cause_slot[:, None])
    c_scale = task.scale.gather(-1, cause_slot[:, None])
    slot_hot = one_hot(cause_slot, D).bool()[:, None].expand(b, q, D)
    standard = (value - c_centre) / c_scale
    return replace(
        task,
        query_values=standard[..., None] * slot_hot,
        query_intervened=slot_hot,
        query_observed=slot_hot,
        query_target=outcome_slot[:, None].expand(b, q),
        query_samples=(raw - o_centre[..., None]) / o_scale[..., None],
        oracle_mean=(mean - o_centre) / o_scale,
        oracle_sd=sd_do / o_scale,
    )


def run_experiment(
    task: Task, slot: Tensor, value: Tensor, generator: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    """One fully observed row per task from its true SCM under do(X_slot = value).

    Args:
        task: b tasks.
        slot: (b,) long, the intervened slot.
        value: (b,) do-value in the task's standardised units.
        generator: random source.

    Returns:
        values, intervened and observed, each (b, 1, D) in slot order,
        standardised like the context.
    """
    scm, D = task.scm, task.present.shape[1]
    raw = value * task.scale.gather(-1, slot[:, None])[:, 0]
    raw = raw + task.centre.gather(-1, slot[:, None])[:, 0]
    cause = scm.perm.gather(-1, slot[:, None])[:, 0]
    hot = one_hot(cause, D).bool()[:, None]
    x = simulate(scm, hot, raw[:, None, None] * hot, generator)
    centre, scale = _canonical(task.centre, scm.perm), _canonical(task.scale, scm.perm)
    z = (x - centre[:, None]) / scale[:, None] * scm.present[:, None]
    values = _to_slots(z, scm.perm)
    intervened = one_hot(slot, D).bool()[:, None]
    values = torch.where(intervened, value[:, None, None], values)
    return values, intervened, task.present[:, None].clone()


def observe(task: Task, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """One fully observed row per task from its true SCM, with nothing intervened.

    Returns values, intervened and observed as ``run_experiment`` does.
    """
    scm, (b, D) = task.scm, task.present.shape
    nothing = torch.zeros(b, 1, D, dtype=torch.bool, device=task.present.device)
    x = simulate(scm, nothing, torch.zeros_like(nothing, dtype=torch.float), generator)
    centre, scale = _canonical(task.centre, scm.perm), _canonical(task.scale, scm.perm)
    z = (x - centre[:, None]) / scale[:, None] * scm.present[:, None]
    return _to_slots(z, scm.perm), nothing, task.present[:, None].clone()


def take(task: Task, index: Tensor) -> Task:
    """The tasks at ``index`` (a long tensor over the batch)."""
    scm = SCM(*(getattr(task.scm, f.name)[index] for f in fields(SCM)))
    names = [f.name for f in fields(Task) if f.name != "scm"]
    return Task(**{name: getattr(task, name)[index] for name in names}, scm=scm)
