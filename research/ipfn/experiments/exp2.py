"""Exp 2: choosing interventions by expected information gain, against random.

Run from the project root:

    python -m experiments.exp2 CHECKPOINT --panel unconfounded --shard 0 --shards 2
    python -m experiments.exp2 CHECKPOINT --plot

Each task starts from ``start_rows`` fully observed observational rows of a fresh
SCM and has one target: the do-distribution of an outcome under interventions
on a cause, asked at ``targets`` do-values across the cause's range. Each policy
then runs ``budget`` experiments, one at a time: it picks do(X_j = v), the true
SCM produces one fully observed row, and the row joins the context. After each
experiment the PFN's NLL on the target queries is scored against the exact
do-density. Policies:

- **active**: the candidate (any present variable, ``grid`` values) with the
  highest expected information gain about the target queries
  (``eval.expected_information_gain``), from rows the PFN imagines one variable
  at a time.
- **entropy**: as active, but scoring each candidate by the expected drop in
  the entropy of the target predictive, the model's own expected gain in log
  score. It equals active's score when the model's updates are coherent.
- **true_rows**: as active, but each candidate's rows come from the true SCM, so
  the model's beliefs about outcomes no longer matter, only its score.
- **true_gain**: true rows, scored by the true expected drop in the model's NLL:
  the best greedy one-step choice for this model. A diagnostic, like true_rows.
- **random**: a uniformly random candidate from the same grid.
- **direct**: always the target's own cause, at the grid's extremes in turn. It
  is what a learner who already knew that this was the experiment to run would
  do.
- **observe**: no experiment, one more observational row.

With ``--ban-cause`` no policy but direct may intervene on the target's cause, so
active has to find a substitute experiment and direct shows what the ban costs.

Panels as in Exp 1: unconfounded SCMs, and confounded SCMs whose target pair the
confounder biases (for curved SCMs, judged on their linear twin). The third panel,
``prior``, takes tasks as the prior draws them: only there is greedy EIG the
best first choice for a coherent, calibrated model. Writes
``results/m5/exp2_PANEL_SHARD.json``; ``--plot`` merges the shards into
``results/m5/exp2.json`` and ``results/m5/exp2.png``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from eval import expected_information_gain, oracle_nll
from model import InterventionalPFN
from prior import (
    PriorConfig,
    Task,
    append_rows,
    fixed_queries,
    observe,
    run_experiment,
    sample_tasks,
    take,
)
from train import PRIORS

from experiments.exp1 import GRID, INK, MUTED, _git_commit, backdoor_bias, load

OUT = Path(__file__).resolve().parents[1] / "results" / "m5"
PANELS = ("unconfounded", "confounded", "prior")
POLICIES = ("active", "entropy", "true_rows", "true_gain", "random", "observe",
            "direct")  # fmt: skip
CHOOSERS = {  # policy: (score, whose rows)
    "active": ("kl", "imagined"),
    "entropy": ("entropy", "imagined"),
    "true_rows": ("kl", "true"),
    "true_gain": ("truth", "true"),
}
COLOURS = {"active": "#257de0", "entropy": "#1baf7a", "true_rows": "#8a4fd3",
           "true_gain": "#1baf7a", "random": "#7a7a7a",
           "observe": "#c9a227", "direct": "#f47230"}  # fmt: skip
NAMES = {
    "active": "active: highest expected information gain",
    "entropy": "active, entropy form: largest expected drop in entropy",
    "true_rows": "true outcomes, model's score",
    "true_gain": "true outcomes, true score",
    "random": "random experiment",
    "observe": "no experiment: one more observational row",
    "direct": "direct: always the target's cause, at ±3 sd",
}


@dataclass(frozen=True)
class Exp2Config:
    """Task counts, the candidate grid and the experiment budget."""

    start_rows: int = 50
    budget: int = 10
    tasks: int = 256
    targets: int = 8
    samples: int = 32
    grid: tuple[float, ...] = (-3.0, -1.5, 1.5, 3.0)
    imagined: int = 8
    chunk: int = 16
    pool: int = 8192
    biased: float = 0.1
    seed: int = 40_000
    oracle_draws: int = 8192
    ban_cause: bool = False


def panel_tasks(prior: PriorConfig, config: Exp2Config, panel: str) -> Task:
    """The panel's tasks, each with its target queries, in a fixed order."""
    generator = torch.Generator().manual_seed(config.seed)
    start = replace(prior, queries=1, samples=1, max_mask=0.0, query_reveal=0.0)
    count = torch.zeros(config.pool, dtype=torch.long)
    pool = sample_tasks(start, config.pool, generator, "cpu", config.start_rows, count)
    confounded = pool.scm.confounded
    if panel == "unconfounded":
        keep = ~confounded
    elif panel == "prior":
        keep = torch.ones_like(confounded)
    else:
        straight = replace(pool, scm=pool.scm.straightened())
        keep = confounded & (backdoor_bias(straight)[:, 0].abs() > config.biased)
    index = keep.nonzero()[:, 0]
    assert len(index) >= config.tasks, f"only {len(index)} {panel} tasks in the pool"
    tasks = take(pool, index[: config.tasks])
    unit = torch.linspace(-1, 1, config.targets)
    spread = prior.value_spread
    return fixed_queries(
        tasks, unit, config.samples, spread, generator, config.oracle_draws
    )


def choose(
    policy: str,
    model: InterventionalPFN,
    task: Task,
    step: int,
    config: Exp2Config,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each task's next experiment: a slot and a standardised do-value."""
    b, D = task.present.shape
    grid = torch.tensor(config.grid)
    cause = task.query_intervened[:, 0].int().argmax(-1)
    if policy == "direct":
        value = grid[-1] if step % 2 == 0 else grid[0]
        return cause, torch.full((b,), float(value))
    allowed = task.present.clone()
    if config.ban_cause:
        allowed[torch.arange(b), cause] = False
    if policy == "random":
        key = torch.rand(b, D, generator=generator).masked_fill(~allowed, -1.0)
        pick = torch.randint(0, len(grid), (b,), generator=generator)
        return key.argmax(-1), grid[pick]
    assert policy in CHOOSERS, policy
    # Present variables fill the first slots, so slot 0 is always present; ruled-out
    # candidates are scored on slot 0 and then masked.
    slots = torch.arange(D).repeat_interleave(len(grid)).expand(b, -1)
    valid = allowed.gather(-1, slots)
    values = grid.repeat(D).expand(b, -1)
    safe = torch.where(valid, slots, torch.zeros_like(slots))
    gain = expected_information_gain(
        model, task, safe, values, config.imagined, generator, *CHOOSERS[policy]
    )
    best = gain.masked_fill(~valid, -torch.inf).argmax(-1)
    rows = torch.arange(b)
    return slots[rows, best], values[rows, best]


@torch.no_grad()
def run(
    checkpoint: Path,
    config: Exp2Config,
    panel: str,
    shard: int,
    shards: int,
    policies: tuple[str, ...],
    task_prior: str | None = None,
) -> dict:
    """Excess NLL after each experiment, per policy, for one shard of a panel.

    Tasks come from ``task_prior``, or by default the checkpoint's own prior.
    """
    model, prior = load(checkpoint)
    if task_prior is not None:
        prior = PRIORS[task_prior]
    tasks = panel_tasks(prior, config, panel)
    chunks = range(shard, config.tasks // config.chunk, shards)
    out: dict = {policy: {"excess": [], "choices": []} for policy in policies}
    for c in chunks:
        index = torch.arange(c * config.chunk, (c + 1) * config.chunk)
        start = take(tasks, index)
        cause = start.query_intervened[:, 0].int().argmax(-1)
        outcome = start.query_target[:, 0]
        for policy in policies:
            seed = config.seed + 1000 * PANELS.index(panel) + c
            world = torch.Generator().manual_seed(seed)  # the true SCMs' noise
            mind = torch.Generator().manual_seed(seed + 500)  # choices, imagination
            context, excess, choices = start, [], []
            for step in range(config.budget + 1):
                nll = -model.log_prob(context).mean((1, 2))
                excess.append(nll - oracle_nll(context).mean(-1))
                if step == config.budget:
                    break
                if policy == "observe":
                    context = append_rows(context, *observe(context, world))
                    choices.append(torch.tensor([3.0, 0.0]).expand(config.chunk, 2))
                    continue
                slot, value = choose(policy, model, context, step, config, mind)
                row = run_experiment(context, slot, value, world)
                context = append_rows(context, *row)
                kind = torch.where(slot == cause, 0, torch.where(slot == outcome, 1, 2))
                choices.append(torch.stack([kind.float(), value.abs()], -1))
            out[policy]["excess"].append(torch.stack(excess, -1).tolist())
            out[policy]["choices"].append(torch.stack(choices, 1).tolist())
            print(panel, c, policy, [round(float(e.mean()), 3) for e in excess],
                  flush=True)  # fmt: skip
    for policy in policies:
        for key in ("excess", "choices"):
            out[policy][key] = [row for part in out[policy][key] for row in part]
    return out


def summarise(shards: list[dict]) -> dict:
    """Per panel and policy: mean excess and SE by experiments run, and choices."""
    summary: dict = {}
    for panel in PANELS:
        parts = [s["result"] for s in shards if s["panel"] == panel]
        if not parts:
            continue
        summary[panel] = {}
        policies = [p for p in POLICIES if p in parts[0]]

        def excess_of(policy: str) -> torch.Tensor:
            return torch.tensor([r for p in parts for r in p[policy]["excess"]])

        # Paired over tasks: every policy starts from the same tasks.
        for chooser in (p for p in CHOOSERS if p in policies):
            for other in (p for p in policies if p != chooser):
                gap = excess_of(chooser) - excess_of(other)
                summary[panel][f"{chooser}_minus_{other}"] = {
                    "mean": [round(float(x), 4) for x in gap.mean(0)],
                    "se": [round(float(x), 4) for x in gap.std(0) / len(gap) ** 0.5],
                }
        for policy in policies:
            excess = torch.tensor([r for p in parts for r in p[policy]["excess"]])
            choices = torch.tensor([r for p in parts for r in p[policy]["choices"]])
            kinds = choices[..., 0]
            summary[panel][policy] = {
                "tasks": excess.shape[0],
                "mean": [round(float(x), 4) for x in excess.mean(0)],
                "se": [
                    round(float(x), 4) for x in excess.std(0) / excess.shape[0] ** 0.5
                ],
                "on_cause": round(float((kinds == 0).float().mean()), 3),
                "on_outcome": round(float((kinds == 1).float().mean()), 3),
                "abs_value": round(float(choices[..., 1].mean()), 3),
            }
    return summary


def plot(summary: dict, budget: int, title: str, path: Path) -> None:
    """Excess NLL against experiments run, one panel per confounding case."""
    panels = [p for p in PANELS if p in summary]
    fig, axes = plt.subplots(1, len(panels), figsize=(11.5, 5), dpi=200, sharey=True)
    axes = list(axes) if len(panels) > 1 else [axes]
    titles = {
        "unconfounded": "No hidden confounder",
        "confounded": "Hidden confounder that biases the target",
        "prior": "Tasks as the prior draws them",
    }
    steps = list(range(budget + 1))
    policies = [p for p in POLICIES if p in summary[panels[0]]]
    for ax, panel in zip(axes, panels, strict=True):
        for policy in policies:
            r = summary[panel][policy]
            mean, se = torch.tensor(r["mean"]), torch.tensor(r["se"])
            ax.plot(steps, mean, color=COLOURS[policy], lw=2, marker="o", ms=4)
            ax.fill_between(steps, mean - 2 * se, mean + 2 * se,
                            color=COLOURS[policy], alpha=0.12, lw=0)  # fmt: skip
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(titles[panel], loc="left")
        ax.set_xlabel("experiments run (one row each)")
        ax.set_xticks(steps)
        ax.grid(color=GRID, lw=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("NLL above the oracle, nats per query")
    handles = [plt.Line2D([], [], color=COLOURS[p], lw=2) for p in policies]
    axes[-1].legend(handles, [NAMES[p] for p in policies], frameon=False, fontsize=10)
    axes[-1].text(budget, 0.01, "0 = exact do-density (oracle)", color=MUTED,
                 fontsize=10, ha="right", va="bottom")  # fmt: skip
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    """Run one shard of a panel, or merge every shard and plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--task-prior", choices=PRIORS, help="default: the model's")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--tasks", type=int, default=Exp2Config.tasks)
    parser.add_argument("--imagined", type=int, default=Exp2Config.imagined)
    parser.add_argument("--ban-cause", action="store_true")
    parser.add_argument("--budget", type=int, default=Exp2Config.budget)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=["active", "random", "direct"],
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--title", default="Choosing experiments by expected gain")
    parser.add_argument("--out", type=Path, default=OUT, help="results folder")
    args = parser.parse_args()
    config = replace(
        Exp2Config(),
        tasks=args.tasks,
        imagined=args.imagined,
        budget=args.budget,
        ban_cause=args.ban_cause,
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.plot:
        shards = [json.loads(p.read_text()) for p in sorted(out.glob("exp2_*_*.json"))]
        summary = summarise(shards)
        record = {"config": shards[0]["config"], "shards": len(shards),
                  "commits": sorted({s["commit"] for s in shards}),
                  "summary": summary}  # fmt: skip
        (out / "exp2.json").write_text(json.dumps(record, indent=1))
        plot(summary, shards[0]["config"]["budget"], args.title, out / "exp2.png")
        return
    policies = tuple(args.policies)
    result = run(
        args.checkpoint, config, args.panel, args.shard, args.shards, policies,
        args.task_prior,
    )  # fmt: skip
    record = {
        "config": asdict(config),
        "panel": args.panel,
        "task_prior": args.task_prior,
        "shard": args.shard,
        "shards": args.shards,
        "checkpoint": str(args.checkpoint),
        "commit": _git_commit(),
        "result": result,
    }
    path = out / f"exp2_{args.panel}_{args.shard}.json"
    path.write_text(json.dumps(record))


if __name__ == "__main__":
    main()
