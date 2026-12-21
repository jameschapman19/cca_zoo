"""Martingale drift of a trained PFN: does its predictive stay put on average?

Run from the project root: ``python -m experiments.drift CHECKPOINT NAME``.

For each query do(X_c = v) on X_o, draw M outcomes from the model's own
predictive, add each as a context row (do(X_c = v), X_o = y_m, other cells
missing), and compare the average updated predictive with the original one
(``eval.drift``). A coherent (Bayesian) predictive doesn't move on average. Two
numbers per setting, both in nats on the bin masses:

- **update**: mean_m KL(p_m || p0), how far one imagined row moves the
  predictive. This is the scale drift should be judged against.
- **drift**: KL(mean_m p_m || p0) minus its Monte Carlo part at this M, so
  that a coherent model scores zero. The brief's raw statistic at M = 8 is
  reported too.

Writes ``results/m5/drift_NAME.json`` and ``results/m5/drift_NAME.png``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from eval import drift
from matplotlib.ticker import NullLocator
from prior import sample_tasks

from experiments.exp1 import INK, MUTED, _git_commit, load

OUT = Path(__file__).resolve().parents[1] / "results" / "m5"
CONTEXTS = {"mixed": 0.5, "observational": 0.0}
COLOURS = {"update": "#7a7a7a", "drift": "#257de0"}


@dataclass(frozen=True)
class DriftConfig:
    """Task counts."""

    rows: tuple[int, ...] = (32, 64, 128, 199)
    tasks: int = 128
    queries: int = 4
    imagined: int = 64
    brief_imagined: int = 8
    chunk: int = 16
    seed: int = 30_000


def _mean_se(x: torch.Tensor, per_task: int) -> dict:
    """Mean and a standard error clustered by task."""
    tasks = x.view(-1, per_task).mean(1).double()
    return {
        "mean": round(float(tasks.mean()), 5),
        "se": round(float(tasks.std() / len(tasks) ** 0.5), 5),
    }


@torch.no_grad()
def run(checkpoint: Path, config: DriftConfig) -> dict:
    """Drift and update size per context type and size."""
    model, prior = load(checkpoint)
    prior = replace(prior, queries=config.queries, samples=1, query_reveal=0.0)
    generator = torch.Generator().manual_seed(config.seed)
    out: dict = {}
    for context, share in CONTEXTS.items():
        for rows in config.rows:
            k = min(int(rows * share), rows - prior.min_observational)
            stats: dict[str, list] = {}
            for _ in range(config.tasks // config.chunk):
                count = torch.full((config.chunk,), k)
                task = sample_tasks(prior, config.chunk, generator, "cpu", rows, count)
                result = drift(model, task, config.imagined, generator)
                brief = drift(model, task, config.brief_imagined, generator)
                result["brief_kl"] = brief["kl"]
                for key, value in result.items():
                    stats.setdefault(key, []).append(value)
            s = {key: torch.cat(value) for key, value in stats.items()}
            out[f"{context}/{rows}"] = {
                "update": _mean_se(s["update"], config.queries),
                "drift": _mean_se(s["kl"] - s["noise"], config.queries),
                "raw_kl": _mean_se(s["kl"], config.queries),
                "noise": _mean_se(s["noise"], config.queries),
                "brief_kl_m8": _mean_se(s["brief_kl"], config.queries),
                "shift": _mean_se(s["shift"], config.queries),
                "abs_shift": _mean_se(s["shift"].abs(), config.queries),
                "significant_shift": round(
                    float((s["shift"].abs() > 2 * s["shift_se"]).float().mean()), 3
                ),
            }
            print(context, rows, out[f"{context}/{rows}"], flush=True)
    return out


def plot(result: dict, rows: tuple[int, ...], title: str, path: Path) -> None:
    """Update size and drift against context size, log scale."""
    fig, ax = plt.subplots(figsize=(11.5, 5), dpi=200)
    styles = {"mixed": "-", "observational": "--"}
    for context, style in styles.items():
        for key in ("update", "drift"):
            means = [result[f"{context}/{n}"][key]["mean"] for n in rows]
            ses = [result[f"{context}/{n}"][key]["se"] for n in rows]
            low = [max(m - 2 * e, 1e-5) for m, e in zip(means, ses, strict=True)]
            high = [m + 2 * e for m, e in zip(means, ses, strict=True)]
            ax.plot(rows, means, style, color=COLOURS[key], lw=2, marker="o", ms=5)
            ax.fill_between(rows, low, high, color=COLOURS[key], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(rows, [str(n) for n in rows])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("context rows")
    ax.set_ylabel("nats on the bin masses")
    ax.grid(color="#e6e6e6", lw=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    end = rows[-1]
    for key, label in (("update", "one imagined row moves the predictive"),
                       ("drift", "the average of those moves (drift)")):  # fmt: skip
        y = result[f"mixed/{end}"][key]["mean"]
        ax.annotate(label, (end, y), (6, 0), textcoords="offset points",
                    color=COLOURS[key], va="center", fontsize=11)  # fmt: skip
    ax.plot([], [], "-", color=MUTED, label="half interventional")
    ax.plot([], [], "--", color=MUTED, label="observational only")
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.set_xlim(rows[0] * 0.9, end * 2.6)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    """Measure drift for one checkpoint and save numbers and figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("name")
    parser.add_argument("--title", default="Martingale drift of the PFN's predictive")
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args()
    config = DriftConfig()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"drift_{args.name}.json"
    if args.replot:
        result = json.loads(path.read_text())["drift"]
    else:
        result = run(args.checkpoint, config)
        record = {
            "config": asdict(config),
            "checkpoint": str(args.checkpoint),
            "commit": _git_commit(),
            "drift": result,
        }
        path.write_text(json.dumps(record, indent=1))
    plot(result, config.rows, args.title, OUT / f"drift_{args.name}.png")


if __name__ == "__main__":
    main()
