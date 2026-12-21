"""Exp 1: observational against mixed contexts, by context size.

Run from the project root: ``python -m experiments.exp1 CHECKPOINT``.

Scores the trained PFN, PC followed by local IDA, and (without a confounder)
backdoor regression with the true graph, as NLL above the exact do-density,
on fixed tasks from the checkpoint's prior. Two panels:

- **No hidden confounder**: every query.
- **Hidden confounder**: only the queries the confounder actually biases,
  where adjusting for the cause's true parents misses the true effect by more
  than ``BIASED`` sd of the outcome per sd of the cause, even with infinite
  data. Elsewhere the confounder changes nothing a regression would get wrong.

Writes ``results/m3/exp1.json`` (with the settings and git commit) and
``results/m3/exp1.png``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from eval import NIGPrior, known_graph_nll, oracle_nll, pc_ida_nll
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from model import InterventionalPFN, ModelConfig
from prior import PriorConfig, Task, do_moments, observational_covariance, sample_tasks

OUT = Path(__file__).resolve().parents[1] / "results" / "m3"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"pfn": "#257de0", "pc": "#f47230", "known": "#7a7a7a"}
NAMES = {
    "pfn": "PFN",
    "pc": "PC, then regression (IDA)",
    "known": "true graph, then regression",
}
CONTEXTS = {"mixed": 0.5, "observational": 0.0}
STYLES = {"mixed": "-", "observational": "--"}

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


@dataclass(frozen=True)
class Exp1Config:
    """Task counts and baseline settings."""

    rows: tuple[int, ...] = (32, 64, 128, 200)
    tasks: int = 1024
    queries: int = 32
    samples: int = 4
    seed: int = 20_000
    biased: float = 0.1
    alpha: float = 0.05


def load(checkpoint: Path) -> tuple[InterventionalPFN, PriorConfig]:
    """The trained model and the prior it was trained on."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = state["settings"]
    model = InterventionalPFN(
        ModelConfig(**settings["model"]), state["model"]["bar.borders"]
    )
    model.load_state_dict(state["model"])
    return model.eval(), PriorConfig(**settings["prior"])


def backdoor_bias(task: Task) -> torch.Tensor:
    """(b, q) infinite-data bias of adjusting for the cause's true parents.

    In outcome sd per cause sd, from the exact observational covariance.
    """
    scm = task.scm
    cov = observational_covariance(scm).numpy()
    sd = np.sqrt(cov.diagonal(axis1=-2, axis2=-1))
    perm = scm.perm.numpy()
    cause = perm[np.arange(len(perm))[:, None], task.query_intervened.int().argmax(-1)]
    outcome = perm[np.arange(len(perm))[:, None], task.query_target.numpy()]
    weights = scm.weights.numpy()
    adjusted = np.zeros(cause.shape)
    for t, q in np.ndindex(*cause.shape):
        j, k = cause[t, q], outcome[t, q]
        inputs = [j, *np.flatnonzero(weights[t, :, j])]
        coef = np.linalg.solve(cov[t][np.ix_(inputs, inputs)], cov[t][inputs, k])
        adjusted[t, q] = coef[0]
    unit = torch.ones(cause.shape)
    truth, _ = do_moments(scm, torch.from_numpy(cause), unit, torch.from_numpy(outcome))
    rows = np.arange(len(sd))[:, None]
    ratio = sd[rows, cause] / sd[rows, outcome]
    return torch.from_numpy((adjusted - truth.double().numpy()) * ratio)


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _summary(excess: torch.Tensor, keep: torch.Tensor) -> dict:
    """Mean over kept queries, with a standard error clustered by task."""
    weights = keep.double()
    per_task = (excess * weights).sum(1) / weights.sum(1).clamp(min=1)
    used = weights.sum(1) > 0
    values = per_task[used]
    counts = weights.sum(1)[used]
    mean = float((values * counts).sum() / counts.sum())
    spread = ((values - mean) * counts).std() * len(values) ** 0.5 / counts.sum()
    return {
        "mean": round(mean, 4),
        "se": round(float(spread), 4),
        "tasks": int(used.sum()),
        "queries": int(keep.sum()),
    }


@torch.no_grad()
def run(checkpoint: Path, config: Exp1Config) -> dict:
    """Every method's excess over the oracle, per panel, context and size."""
    model, prior = load(checkpoint)
    prior = replace(prior, queries=config.queries, samples=config.samples)
    out: dict = {"unconfounded": {}, "confounded": {}}
    for rows in config.rows:
        for context, share in CONTEXTS.items():
            k = min(int(rows * share), rows - prior.min_observational)
            generator = torch.Generator().manual_seed(config.seed + rows)
            count = torch.full((config.tasks,), k)
            task = sample_tasks(prior, config.tasks, generator, "cpu", rows, count)
            oracle = oracle_nll(task).double()
            confounded = task.scm.confounded[:, None].expand_as(oracle)
            biased = backdoor_bias(task).abs() > config.biased
            panels = {"unconfounded": ~confounded, "confounded": confounded & biased}
            excess = {
                "pfn": -model.log_prob(task).double().mean(-1) - oracle,
                "pc": pc_ida_nll(task, NIGPrior(), config.alpha) - oracle,
                "known": known_graph_nll(task, NIGPrior()) - oracle,
            }
            for panel, keep in panels.items():
                for method, values in excess.items():
                    if method == "known" and panel == "confounded":
                        continue
                    entry = out[panel].setdefault(method, {}).setdefault(context, {})
                    entry[rows] = _summary(values, keep)
            print(rows, context, {p: out[p]["pfn"][context][rows] for p in panels},
                  flush=True)  # fmt: skip
    return out


def plot(result: dict, path: Path) -> None:
    """Excess NLL against context size, one panel per confounding case."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200, sharey=True)
    titles = {
        "unconfounded": "No hidden confounder: every query",
        "confounded": "Hidden confounder: queries it biases",
    }
    for ax, (panel, methods) in zip(axes, result.items(), strict=True):
        for method, contexts in methods.items():
            for context, by_rows in contexts.items():
                rows = sorted(by_rows, key=int)
                mean = np.array([by_rows[r]["mean"] for r in rows])
                se = np.array([by_rows[r]["se"] for r in rows])
                x = [int(r) for r in rows]
                ax.plot(x, mean, STYLES[context], color=COLOURS[method], lw=2,
                        marker="o", ms=5)  # fmt: skip
                ax.fill_between(x, mean - 2 * se, mean + 2 * se,
                                color=COLOURS[method], alpha=0.12, lw=0)  # fmt: skip
        ax.axhline(0, color=INK, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(r) for r in x])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("context rows")
        ax.set_title(titles[panel], loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("NLL above the oracle, nats per query")
    axes[0].set_ylim(bottom=-0.02)
    key = [Line2D([], [], color=COLOURS[m], lw=2, label=NAMES[m]) for m in NAMES]
    key += [
        Line2D([], [], color=MUTED, lw=2, ls=STYLES[c], label=label)
        for c, label in (("mixed", "half interventional"),
                         ("observational", "observational only"))
    ]  # fmt: skip
    axes[0].legend(handles=key, frameon=False, fontsize=10, loc="upper right")
    axes[1].text(x[-1], 0.012, "0 = exact do-density (oracle)", color=MUTED,
                 fontsize=10, ha="right", va="bottom")  # fmt: skip
    fig.suptitle(
        "Interventional rows close the gap that observational rows cannot",
        x=0.01, ha="left", fontsize=13,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    """Run Exp 1 and save the numbers and the figure, or redraw from saved numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tasks", type=int, default=Exp1Config.tasks)
    parser.add_argument("--replot", action="store_true", help="redraw exp1.json")
    args = parser.parse_args()
    if args.replot:
        plot(json.loads((OUT / "exp1.json").read_text())["excess"], OUT / "exp1.png")
        return
    config = replace(Exp1Config(), tasks=args.tasks)
    torch.manual_seed(config.seed)
    result = run(args.checkpoint, config)
    OUT.mkdir(parents=True, exist_ok=True)
    record = {
        "config": asdict(config),
        "nig_prior": asdict(NIGPrior()),
        "checkpoint": str(args.checkpoint),
        "commit": _git_commit(),
        "excess": result,
    }
    (OUT / "exp1.json").write_text(json.dumps(record, indent=1))
    plot(result, OUT / "exp1.png")


if __name__ == "__main__":
    main()
