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

With ``mechanism="curved"`` each edge i -> j carries a random smooth curve instead
of a line: w_ij s_i (cos(a) u + sin(a) g(u)), u = (x_i - m_i) / s_i, where m_i and
s_i are X_i's observational mean and sd (from a pilot simulation), g is a random
Fourier draw from a unit-variance Gaussian process with lengthscale U(1, 3), and
a ~ U(0, pi/2) sets how far from straight the edge is. The confounder and the noise
stay additive and Gaussian. Do-densities are then Monte Carlo mixtures
(``_mixture_oracle``), not closed forms.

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
    # If set, an edge's probability is 2 * mean_parents / (d - 1), at most edge_prob,
    # so a variable has this many parents on average however large the system.
    mean_parents: float | None = None
    weight_low: float = 0.5
    weight_high: float = 2.0
    noise_low: float = 0.1
    noise_high: float = 1.0
    confounded_prob: float = 0.3
    # the hidden confounder drives 2 to this many variables, uniformly
    max_reach: int = 2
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
    # "linear" or "curved" (see the module docstring)
    mechanism: str = "linear"
    # curved: Fourier features per edge, and simulated rows per do-density. With 0
    # draws the oracle is NaN, which is all that training needs.
    curve_features: int = 8
    oracle_draws: int = 0


# The brief's bounds let a PFN identify most effects from observational data alone
# (milestone 1). This variant widens them so that shortcut mostly disappears.
WIDENED = PriorConfig(
    weight_dist="halfnormal",
    weight_low=0.2,
    noise_dist="loguniform",
    noise_low=0.05,
    noise_high=2.0,
)

# Curved edges, and twice the brief's share of tasks with a hidden confounder.
CURVED = PriorConfig(mechanism="curved", confounded_prob=0.6)
# Up to ten variables. The confounder reaches up to four of them, so that queries it
# distorts don't become rare as the systems grow.
TEN = replace(CURVED, max_vars=10, mean_parents=1.5, max_reach=4)
PILOT_ROWS = 1024  # simulated rows that set a curved SCM's centres and spreads


@dataclass
class SCM:
    """A batch of SCMs in canonical order (see the module docstring).

    Attributes:
        weights: (b, D, D), ``weights[t, i, j]`` is the edge i -> j; strictly
            upper triangular.
        noise: (b, D) noise sd, zero for absent variables.
        confounder: (b, D) hidden confounder's loadings, nonzero on the
            variables it drives (none if there is no confounder).
        present: (b, D) bool.
        perm: (b, D) long, the canonical index of each slot.
        centre: (b, D) observational means.
        spread: (b, D) observational sds, one for absent variables.
        bend: (b, D, D) each edge's angle a, zero for a straight line.
        frequency: (b, D, D, J) its curve's Fourier frequencies; J = 0 if linear.
        phase: (b, D, D, J) their phases.
    """

    weights: Tensor
    noise: Tensor
    confounder: Tensor
    present: Tensor
    perm: Tensor
    centre: Tensor
    spread: Tensor
    bend: Tensor
    frequency: Tensor
    phase: Tensor

    @property
    def curved(self) -> bool:
        """Whether the mechanisms are curved, so the linear formulas don't hold."""
        return self.frequency.shape[-1] > 0

    def straightened(self) -> SCM:
        """The linear SCM with the same graph, weights, noise and confounder."""
        return replace(
            self,
            bend=torch.zeros_like(self.bend),
            frequency=self.frequency[..., :0],
            phase=self.phase[..., :0],
        )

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
            revealed cells. NaN for curved SCMs unless ``oracle_draws`` > 0.
        oracle_sd: (b, q), its sd.
        oracle_log_prob: (b, q, s), the exact log density of the samples.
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
    oracle_log_prob: Tensor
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
    if config.mechanism not in ("linear", "curved"):
        raise ValueError(f"unknown mechanism {config.mechanism!r}")
    D = config.max_vars
    shape = (batch, D, D)
    sizes = (config.min_vars, D + 1)
    d = torch.randint(*sizes, (batch,), generator=generator, device=device)
    present = torch.arange(D, device=device) < d[:, None]
    both = present[:, :, None] & present[:, None, :]
    forward = torch.ones(D, D, dtype=torch.bool, device=device).triu(1)
    chance = torch.full((batch, 1, 1), config.edge_prob, device=device)
    if config.mean_parents is not None:
        chance = (2 * config.mean_parents / (d - 1)).clamp(max=config.edge_prob)
        chance = chance[:, None, None]
    coin = torch.rand(shape, generator=generator, device=device) < chance
    edges = forward & both & coin
    weights = _weights(shape, config, generator, device) * edges
    noise = _noise((batch, D), config, generator, device) * present

    # The confounder hits distinct present variables, picked by a random key: two,
    # or up to max_reach.
    key = torch.rand(batch, D, generator=generator, device=device)
    rank = key.masked_fill(~present, 2.0).argsort(-1).argsort(-1)
    reach = torch.full((batch,), 2, device=device)
    if config.max_reach > 2:
        sizes = (2, config.max_reach + 1)
        reach = torch.randint(*sizes, (batch,), generator=generator, device=device)
    hit = (rank < reach[:, None]) & present
    coin = torch.rand(batch, generator=generator, device=device)
    confounded = coin < config.confounded_prob
    loading = _weights((batch, D), config, generator, device)
    confounder = loading * (hit & confounded[:, None])

    # Slots: present variables in a random order, then padding in canonical order.
    order = torch.rand(batch, D, generator=generator, device=device)
    order = order.masked_fill(~present, 2.0) + torch.arange(D, device=device) * ~present
    J = config.curve_features if config.mechanism == "curved" else 0
    scm = SCM(
        weights=weights,
        noise=noise,
        confounder=confounder,
        present=present,
        perm=order.argsort(-1),
        centre=torch.zeros(batch, D, device=device),
        spread=torch.ones(batch, D, device=device),
        bend=torch.zeros(shape, device=device),
        frequency=torch.zeros(*shape, J, device=device),
        phase=torch.zeros(*shape, J, device=device),
    )
    if not scm.curved:
        variance = observational_covariance(scm).diagonal(dim1=-2, dim2=-1)
        return replace(scm, spread=variance.sqrt().float().masked_fill(~present, 1.0))
    scm.bend = _uniform(shape, 0.0, math.pi / 2, generator, device)
    length = _uniform((*shape, 1), 1.0, 3.0, generator, device)
    normal = torch.randn(*shape, J, generator=generator, device=device)
    scm.frequency = normal / length
    scm.phase = _uniform((*shape, J), 0.0, 2 * math.pi, generator, device)
    _pilot(scm, generator)
    return scm


def _pilot(scm: SCM, generator: torch.Generator) -> None:
    """Set a curved SCM's centres and spreads, variable by variable, in place."""
    b, D = scm.present.shape
    device = scm.present.device
    noise = torch.randn(b, PILOT_ROWS, D, generator=generator, device=device)
    hidden = torch.randn(b, PILOT_ROWS, generator=generator, device=device)
    x = torch.zeros_like(noise)
    for k in range(D):
        x[..., k] = _drive(scm, x, hidden, k) + noise[..., k] * scm.noise[:, None, k]
        scm.centre[:, k] = x[..., k].mean(1)
        scm.spread[:, k] = x[..., k].std(1).masked_fill(~scm.present[:, k], 1.0)


def _drive(scm: SCM, x: Tensor, hidden: Tensor, k: int) -> Tensor:
    """(b, n) mean of variable k given rows x of its parents and the confounder."""
    x = x[..., :k]  # canonical order: only earlier variables can be parents
    if scm.curved:
        spread = scm.spread[:, None, :k]
        u = (x - scm.centre[:, None, :k]) / spread
        angle = u[..., None] * scm.frequency[:, None, :k, k] + scm.phase[:, None, :k, k]
        curve = angle.cos().sum(-1) * math.sqrt(2 / scm.frequency.shape[-1])
        bend = scm.bend[:, None, :k, k]
        x = spread * (bend.cos() * u + bend.sin() * curve)
    parents = (x * scm.weights[:, None, :k, k]).sum(-1)
    return parents + hidden * scm.confounder[:, None, k]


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
    return _simulate(scm, intervened, value, generator)[0]


def _simulate(
    scm: SCM, intervened: Tensor, value: Tensor, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """``simulate``'s rows, and each cell's mean given its parents and confounder."""
    b, n, D = intervened.shape
    assert scm.weights.shape == (b, D, D), (scm.weights.shape, intervened.shape)
    assert value.shape == intervened.shape, (value.shape, intervened.shape)
    device = intervened.device
    noise = torch.randn(b, n, D, generator=generator, device=device)
    noise = noise * scm.noise[:, None]
    hidden = torch.randn(b, n, generator=generator, device=device)
    x = torch.zeros(b, n, D, device=device)
    mean = torch.zeros_like(x)
    for k in range(D):  # canonical order is topological
        mean[..., k] = _drive(scm, x, hidden, k)
        free = mean[..., k] + noise[..., k]
        x[..., k] = torch.where(intervened[..., k], value[..., k], free)
    return x * scm.present[:, None], mean


def _total_effects(weights: Tensor) -> Tensor:
    """(I - W)^-1, for row vectors x = (noise + hidden * loading) (I - W)^-1."""
    D = weights.shape[-1]
    eye = torch.eye(D, device=weights.device, dtype=weights.dtype)
    return torch.linalg.inv(eye - weights)


def observational_covariance(scm: SCM) -> Tensor:
    """(b, D, D) analytic observational covariance, canonical order, float64."""
    assert not scm.curved, "no closed form for curved mechanisms"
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
    assert not scm.curved, "no closed form for curved mechanisms"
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
    assert not scm.curved, "no closed form for curved mechanisms"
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


def _normal_log_prob(y: Tensor, mean: Tensor, sd: Tensor) -> Tensor:
    return -0.5 * ((y - mean) / sd) ** 2 - sd.log() - 0.5 * math.log(2 * math.pi)


def _mixture_oracle(
    scm: SCM,
    cause: Tensor,
    value: Tensor,
    outcome: Tensor,
    samples: Tensor,
    draws: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Mean, sd and log density of samples (b, q, s) under each do-distribution.

    The outcome is Gaussian given its parents and the confounder, so its density is
    the average of that Gaussian over ``draws`` simulated rows: a mixture, unbiased
    in the density. NaN throughout for 0 draws.
    """
    b, q = samples.shape[:2]
    if draws == 0:
        missing = torch.full((b, q), math.nan, device=samples.device)
        return missing, missing, torch.full_like(samples, math.nan)
    D = scm.present.shape[1]
    hot = one_hot(cause, D).bool()
    sd = scm.noise.gather(-1, outcome)  # (b, q)
    total, first, second = [], 0.0, 0.0
    for part in torch.arange(draws).split(max(1, 2**17 // (b * q))):
        m = len(part)
        repeated = hot.repeat_interleave(m, 1)
        set_to = value.repeat_interleave(m, 1)[..., None] * repeated
        mean = _simulate(scm, repeated, set_to, generator)[1]
        index = outcome.repeat_interleave(m, 1)[..., None]
        mean = mean.gather(-1, index)[..., 0].view(b, q, m)
        first = first + mean.sum(-1)
        second = second + (mean**2).sum(-1)
        each = _normal_log_prob(
            samples[..., None], mean[:, :, None], sd[..., None, None]
        )
        total.append(each.logsumexp(-1))
    first = first / draws
    spread = (second / draws - first**2).clamp(min=0)
    log_prob = torch.stack(total).logsumexp(0) - math.log(draws)
    return first, (spread + sd**2).sqrt(), log_prob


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
    """Uniform over the cause's observational mean +/- spread sd."""
    unit = 2 * torch.rand(cause.shape, generator=generator, device=cause.device) - 1
    return scm.centre.gather(-1, cause) + unit * spread * scm.spread.gather(-1, cause)


def _sample_queries(
    config: PriorConfig, scm: SCM, generator: torch.Generator
) -> tuple[Tensor, ...]:
    """Queries do(X_cause = v) on another present outcome, canonical order.

    Returns cause, outcome, value, the cause's one-hot, the full draws
    (b, q * s, D), the outcome samples (b, q, s), the revealed cells, and the
    oracle's mean and sd given them, with its log density of the samples. Curved SCMs
    have no oracle given revealed cells: it is NaN.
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
    if scm.curved:
        draws_each = 0 if config.query_reveal > 0 else config.oracle_draws
        mean, sd, log_prob = _mixture_oracle(
            scm, q_cause, q_value, q_outcome, samples, draws_each, generator
        )
    elif config.query_reveal > 0:
        joint_mean, joint_cov = do_joint(scm, q_cause, q_value)
        mean, sd = conditional_moments(
            joint_mean, joint_cov, q_outcome, revealed, draws.double()
        )
        mean, sd = mean.float(), sd.float()
    else:
        mean, sd = do_moments(scm, q_cause, q_value, q_outcome)
    if not scm.curved:
        log_prob = _normal_log_prob(samples, mean[..., None], sd[..., None])
    query = (q_cause, q_outcome, q_value, q_hot, draws, samples, revealed)
    return *query, mean, sd, log_prob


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
    q_cause, q_outcome, q_value, q_hot, draws, samples, revealed = queries[:7]
    mean, sd, log_prob = queries[7:]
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
        oracle_log_prob=log_prob + o_scale[..., None].log(),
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
    per_query = {"oracle_mean", "oracle_sd", "oracle_log_prob"}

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
    """The tasks with m new queries each, with no samples or oracle.

    Args:
        task: b tasks.
        values: (b, m, D) standardised query-row values, slot order.
        intervened: (b, m, D) bool, the do cell.
        observed: (b, m, D) bool, the cells the query shows.
        target: (b, m) long, the slot asked about.
    """
    b, m, D = values.shape
    assert intervened.shape == observed.shape == (b, m, D), intervened.shape
    assert target.shape == (b, m), target.shape
    assert bool((intervened <= observed).all())
    zeros = torch.zeros(b, m, device=values.device)
    return replace(
        task,
        query_values=values * observed,
        query_intervened=intervened,
        query_observed=observed,
        query_target=target,
        query_samples=zeros[..., None],
        oracle_mean=zeros,
        oracle_sd=zeros + 1,
        oracle_log_prob=zeros[..., None],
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
    oracle_draws: int = 0,
) -> Task:
    """The tasks asking their first query's cause and outcome at fixed do-values.

    Args:
        task: b tasks.
        unit: (q,) do-values in [-1, 1]; the value is the cause's observational mean
            plus unit * spread * its sd, as in ``_do_values``.
        samples: true outcome samples per query.
        spread: the prior's ``value_spread``.
        generator: random source.
        oracle_draws: simulated rows per do-density, for curved SCMs.
    """
    scm, (b, D), q = task.scm, task.present.shape, unit.numel()
    cause_slot = task.query_intervened[:, 0].int().argmax(-1)
    outcome_slot = task.query_target[:, 0]
    cause = scm.perm.gather(-1, cause_slot[:, None]).expand(b, q)
    outcome = scm.perm.gather(-1, outcome_slot[:, None]).expand(b, q)
    value = unit.to(cause.device) * spread * scm.spread.gather(-1, cause)
    value = value + scm.centre.gather(-1, cause)
    hot = one_hot(cause, D).bool().repeat_interleave(samples, 1)
    set_to = value.repeat_interleave(samples, 1)[..., None] * hot
    draws = simulate(scm, hot, set_to, generator)
    index = outcome.repeat_interleave(samples, 1)[..., None]
    raw = draws.gather(-1, index)[..., 0].view(b, q, samples)
    if scm.curved:
        mean, sd_do, log_prob = _mixture_oracle(
            scm, cause, value, outcome, raw, oracle_draws, generator
        )
    else:
        mean, sd_do = do_moments(scm, cause, value, outcome)
        log_prob = _normal_log_prob(raw, mean[..., None], sd_do[..., None])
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
        oracle_log_prob=log_prob + o_scale[..., None].log(),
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
