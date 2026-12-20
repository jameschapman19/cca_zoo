"""Milestone 1: the prior matches its oracle, and what data can't identify.

Run from the project root: ``python -m experiments.m1_prior``. Writes
``results/m1/{summary.json, ks.png, identifiability.png}``.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from eval import kolmogorov_pvalue, ks_statistic, uniformity_pvalue
from prior import (
    PriorConfig,
    do_moments,
    observational_covariance,
    sample_scms,
    sample_tasks,
    simulate,
)
from torch import Tensor

OUT = Path(__file__).resolve().parents[1] / "results" / "m1"
SEED, SCMS, CHUNK, SAMPLES = 0, 4000, 250, 2000
# An effect counts as unidentified when plausible answers differ by more than this.
TOLERANCE = 0.05
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"unconfounded": "#257de0", "confounded": "#f47230"}
Example = tuple[np.ndarray, float, float]
Classes = dict[tuple[bytes, tuple], list[np.ndarray]]

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    }
)


def interventional_check(
    config: PriorConfig, generator: torch.Generator
) -> tuple[Tensor, Tensor, Example]:
    """KS p-values of simulated do-samples against the oracle, one query per SCM.

    Goes through ``sample_tasks``, so slot order and standardisation are checked too.
    """
    config = replace(config, queries=1, samples=SAMPLES)
    pvalues, confounded = [], []
    example = None
    for _ in range(SCMS // CHUNK):
        task = sample_tasks(config, CHUNK, generator, rows=config.min_observational)
        samples = task.query_samples[:, 0]
        mean, sd = task.oracle_mean[:, 0], task.oracle_sd[:, 0]
        pvalues.append(kolmogorov_pvalue(ks_statistic(samples, mean, sd), SAMPLES))
        confounded.append(task.scm.confounded)
        if example is None:  # a confounded query with a clear effect, to draw
            pick = int((task.scm.confounded & (mean.abs() > 1)).float().argmax())
            example = (samples[pick].numpy(), float(mean[pick]), float(sd[pick]))
    assert example is not None
    return torch.cat(pvalues), torch.cat(confounded), example


def observational_check(config: PriorConfig, generator: torch.Generator) -> Tensor:
    """KS p-values of observational samples against the analytic marginals."""
    D = config.max_vars
    nothing = torch.zeros(CHUNK, SAMPLES, D, dtype=torch.bool)
    no_cause = torch.full((CHUNK, 1), -1)
    pvalues = []
    for _ in range(SCMS // CHUNK):
        scm = sample_scms(config, CHUNK, generator)
        x = simulate(scm, nothing, torch.zeros(CHUNK, SAMPLES, D), generator)
        for k in range(D):
            keep = scm.present[:, k]
            outcome = torch.full((CHUNK, 1), k)
            mean, sd = do_moments(scm, no_cause, torch.zeros(CHUNK, 1), outcome)
            stat = ks_statistic(x[keep, :, k], mean[keep, 0], sd[keep, 0])
            pvalues.append(kolmogorov_pvalue(stat, SAMPLES))
    return torch.cat(pvalues)


def _random_pairs(present: Tensor, seed: int) -> np.ndarray:
    """(cause, outcome), distinct present canonical variables, one pair per SCM."""
    rng = np.random.default_rng(seed)
    sizes = present.sum(-1).tolist()
    return np.stack([rng.choice(d, 2, replace=False) for d in sizes])


def _regression(cov: np.ndarray, target: int, inputs: list[int]) -> np.ndarray:
    """Population least-squares coefficients of X_target on X_inputs."""
    return np.linalg.solve(cov[np.ix_(inputs, inputs)], cov[inputs, target])


def backdoor_check(
    config: PriorConfig, generator: torch.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backdoor adjustment with the true graph, against the true causal effect.

    Regresses X_k on X_j and X_j's observed parents using the exact observational
    covariance, so this is the infinite-data limit. Without a hidden confounder the
    coefficient is the effect; with one it can be biased whatever the sample size.

    Returns:
        true effects, backdoor estimates and confounded flags, one per SCM.
    """
    scm = sample_scms(config, SCMS, generator)
    cov = observational_covariance(scm).numpy()
    weights = scm.weights.numpy()
    pairs = _random_pairs(scm.present, SEED)
    adjusted = np.array(
        [
            _regression(cov[t], k, [j, *np.flatnonzero(weights[t, :, j])])[0]
            for t, (j, k) in enumerate(pairs)
        ]
    )
    pairs_t = torch.from_numpy(pairs)
    unit = torch.ones(SCMS, 1)
    truth, _ = do_moments(scm, pairs_t[:, :1], unit, pairs_t[:, 1:])
    return truth[:, 0].double().numpy(), adjusted, scm.confounded.numpy()


def _markov_key(adj: np.ndarray) -> tuple[bytes, tuple]:
    """Skeleton plus v-structures: equal keys mean Markov-equivalent DAGs."""
    skeleton = adj | adj.T
    v = tuple(
        (a, b, c)
        for c in range(len(adj))
        for a, b in itertools.combinations(np.flatnonzero(adj[:, c]), 2)
        if not skeleton[a, b]
    )
    return skeleton.tobytes(), v


def equivalence_classes(d: int) -> Classes:
    """Every DAG on d nodes, grouped by Markov equivalence."""
    pairs = list(itertools.combinations(range(d), 2))
    classes: Classes = {}
    for choice in itertools.product((0, 1, 2), repeat=len(pairs)):  # none, ->, <-
        adj = np.zeros((d, d), dtype=bool)
        for (i, j), c in zip(pairs, choice, strict=True):
            adj[i, j], adj[j, i] = c == 1, c == 2
        step = adj.astype(int)
        reach = step.copy()
        for _ in range(d):
            reach = np.minimum(reach + reach @ step, 1)
        if not np.trace(reach):
            classes.setdefault(_markov_key(adj), []).append(adj)
    return classes


def _in_support(cov: np.ndarray, adj: np.ndarray, config: PriorConfig) -> bool:
    """Whether DAG adj can produce cov with weights and noise the prior allows."""
    for k in range(len(adj)):
        parents = list(np.flatnonzero(adj[:, k]))
        beta = _regression(cov, k, parents) if parents else np.zeros(0)
        noise = np.sqrt(cov[k, k] - cov[k, parents] @ beta)
        magnitude = np.abs(beta)
        low, high = config.weight_low, config.weight_high
        weights_ok = bool(((magnitude >= low) & (magnitude <= high)).all())
        if not (weights_ok and config.noise_low <= noise <= config.noise_high):
            return False
    return True


def _ida_effect(cov: np.ndarray, adj: np.ndarray, j: int, k: int) -> float:
    """Effect of X_j on X_k implied by DAG adj and the covariance (IDA)."""
    parents = list(np.flatnonzero(adj[:, j]))
    if k in parents:
        return 0.0
    return float(_regression(cov, k, [j, *parents])[0])


def markov_check(
    config: PriorConfig, generator: torch.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far apart the effects implied by equally well-fitting graphs are.

    Linear-Gaussian SCMs are identified only up to Markov equivalence. For each
    unconfounded SCM and random (cause, outcome), take every DAG in the true DAG's
    equivalence class, and the subset whose implied weights and noise lie inside the
    prior's support. The spread of their implied effects (IDA, Maathuis et al. 2009)
    is what infinite observational data can't settle without, and with, the bounds.

    Returns:
        spreads over the class, spreads over its supported members, supported counts.
    """
    sizes = range(config.min_vars, config.max_vars + 1)
    classes = {d: equivalence_classes(d) for d in sizes}
    scm = sample_scms(replace(config, confounded_prob=0.0), SCMS, generator)
    cov = observational_covariance(scm).numpy()
    pairs = _random_pairs(scm.present, SEED + 1)
    pairs_t = torch.from_numpy(pairs)
    truth, _ = do_moments(scm, pairs_t[:, :1], torch.ones(SCMS, 1), pairs_t[:, 1:])
    spread, supported_spread, supported = [], [], []
    for t, (j, k) in enumerate(pairs):
        d = int(scm.present[t].sum())
        adj = scm.weights[t, :d, :d].numpy() != 0
        c = cov[t][:d, :d]
        assert abs(_ida_effect(c, adj, j, k) - float(truth[t, 0])) < 1e-4
        members = classes[d][_markov_key(adj)]
        is_true = np.array([(g == adj).all() for g in members])
        allowed = np.array([_in_support(c, g, config) for g in members])
        assert is_true.sum() == 1 and allowed[is_true].all()
        effects = np.array([_ida_effect(c, g, j, k) for g in members])
        spread.append(np.ptp(effects))
        supported_spread.append(np.ptp(effects[allowed]))
        supported.append(int(allowed.sum()))
    return np.array(spread), np.array(supported_spread), np.array(supported)


def plot_ks(
    p_int: Tensor, confounded: Tensor, p_obs: Tensor, example: Example, path: Path
) -> None:
    """KS p-value histogram, and one example's samples against its density."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 5), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]}
    )
    bins = np.linspace(0, 1, 21)
    for name, mask in (("unconfounded", ~confounded), ("confounded", confounded)):
        left.hist(
            p_int[mask].numpy(), bins=bins, density=True, histtype="step", linewidth=2,
            color=SERIES[name], label=f"{name} SCMs ({int(mask.sum()):,})",
        )  # fmt: skip
    left.axhline(1, color=MUTED, linestyle="--", linewidth=1.2, label="uniform")
    left.set(
        xlim=(0, 1),
        ylim=(0, 1.6),
        xlabel="KS p-value: simulated do-samples vs analytic do-distribution",
        ylabel="density",
    )
    left.set_title(f"Flat across {SCMS:,} SCMs, {SAMPLES:,} samples each", loc="left")
    left.legend(frameon=False, loc="lower center", fontsize=10.5)
    left.grid(axis="y", color=GRID)
    left.spines[["top", "right"]].set_visible(False)

    samples, mean, sd = example
    grid = np.linspace(mean - 4 * sd, mean + 4 * sd, 300)
    density = np.exp(-0.5 * ((grid - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    right.hist(
        samples, bins=50, density=True, color=SERIES["confounded"], alpha=0.35,
        edgecolor="white", linewidth=0.5, label="simulated do-samples",
    )  # fmt: skip
    right.plot(grid, density, color=INK, linewidth=2, label="analytic do-distribution")
    right.set(xlabel="outcome under do(cause = v), standardised", yticks=[])
    right.set_title("One confounded SCM, one intervention", loc="left")
    right.legend(frameon=False, loc="upper left", fontsize=10.5)
    right.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "The prior's interventions match the oracle",
        x=0.01, ha="left", fontsize=15, fontweight="bold",
    )  # fmt: skip
    rejected_int = float((p_int < 0.05).float().mean())
    rejected_obs = float((p_obs < 0.05).float().mean())
    fig.text(
        0.01, 0.005,
        f"Rejections at 5%: interventional queries {rejected_int:.1%}, "
        f"observational marginals {rejected_obs:.1%} ({p_obs.numel():,} checks).",
        fontsize=10, color=MUTED,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def plot_identifiability(
    truth: np.ndarray,
    adjusted: np.ndarray,
    confounded: np.ndarray,
    shares: list[float],
    path: Path,
) -> None:
    """Backdoor bias scatter, and the share of queries each obstacle leaves open."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 5), dpi=200, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    lim = 6
    left.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, linestyle="--")
    for name, mask in (("unconfounded", ~confounded), ("confounded", confounded)):
        left.scatter(
            truth[mask], adjusted[mask], s=8, color=SERIES[name], alpha=0.55,
            linewidths=0, label=f"{name} SCMs ({int(mask.sum()):,})",
        )  # fmt: skip
    left.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel="true effect of a unit intervention",
        ylabel="backdoor estimate, true graph,\ninfinite observational data",
        aspect="equal",
    )
    left.legend(frameon=False, loc="upper left", markerscale=2.5, fontsize=10)
    left.grid(color=GRID)
    left.spines[["top", "right"]].set_visible(False)
    left.set_title("Off the diagonal: biased by the hidden confounder", loc="left")

    labels = [
        "unconfounded, graph unknown:\nequivalent graphs disagree",
        "unconfounded, graph unknown:\nequivalent graphs the prior allows disagree",
        "confounded, graph known:\nbackdoor estimate biased",
    ]
    colours = [SERIES["unconfounded"], SERIES["unconfounded"], SERIES["confounded"]]
    y = np.arange(3)[::-1]
    bars = right.barh(y, shares, height=0.55, color=colours)
    bars[1].set(facecolor="white", hatch="///", edgecolor=SERIES["unconfounded"])
    for yy, share in zip(y, shares, strict=True):
        right.text(share + 0.01, yy, f"{share:.0%}", va="center", fontsize=12)
    right.set_yticks(y, labels, fontsize=10.5)
    right.set_xlim(0, 0.6)
    right.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    right.set_xlabel("share of random queries left unidentified")
    right.spines[["top", "right"]].set_visible(False)
    right.grid(axis="x", color=GRID)
    right.set_title("What infinite observational data can't settle", loc="left")
    fig.suptitle(
        "Observational data leaves effects unidentified for two reasons",
        x=0.01, ha="left", fontsize=15, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.01, 0.005,
        f"Unidentified: plausible answers differ by more than {TOLERANCE} per unit "
        "intervention. The prior's bounded weights and noise rule out most "
        "equivalent graphs.",
        fontsize=9.5, color=MUTED,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Run every check, write the summary and draw both figures."""
    OUT.mkdir(parents=True, exist_ok=True)
    config = PriorConfig()
    generator = torch.Generator().manual_seed(SEED)
    p_int, confounded, example = interventional_check(config, generator)
    p_obs = observational_check(config, generator)
    truth, adjusted, conf = backdoor_check(config, generator)
    error = np.abs(adjusted - truth)
    spread, supported_spread, supported = markov_check(config, generator)
    shares = [
        float((spread > TOLERANCE).mean()),
        float((supported_spread > TOLERANCE).mean()),
        float((error > TOLERANCE)[conf].mean()),
    ]
    biased = conf & (error > TOLERANCE)
    ambiguous = spread > TOLERANCE
    summary = {
        "config": asdict(config),
        "seed": SEED,
        "scms": SCMS,
        "samples_per_check": SAMPLES,
        "tolerance": TOLERANCE,
        "interventional": {
            "rejected_at_5pc": float((p_int < 0.05).float().mean()),
            "rejected_at_1pc": float((p_int < 0.01).float().mean()),
            "uniformity_pvalue": uniformity_pvalue(p_int),
            "confounded_share": float(confounded.float().mean()),
        },
        "observational": {
            "checks": int(p_obs.numel()),
            "rejected_at_5pc": float((p_obs < 0.05).float().mean()),
            "uniformity_pvalue": uniformity_pvalue(p_obs),
        },
        "backdoor_with_true_graph": {
            "unconfounded_max_error": float(error[~conf].max()),
            "confounded_biased_share": shares[2],
            "median_bias_when_biased": float(np.median(error[biased])),
        },
        "markov_equivalence_unconfounded": {
            "ambiguous_share": shares[0],
            "ambiguous_share_inside_prior_support": shares[1],
            "share_with_several_supported_graphs": float((supported > 1).mean()),
            "median_spread_when_ambiguous": float(np.median(spread[ambiguous])),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_ks(p_int, confounded, p_obs, example, OUT / "ks.png")
    plot_identifiability(truth, adjusted, conf, shares, OUT / "identifiability.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
