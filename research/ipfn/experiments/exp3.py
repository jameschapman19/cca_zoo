"""Exp 3: does penalising martingale drift help calibration and active choice?

Run from the project root:

    python -m experiments.exp3 evaluate ARM
    python -m experiments.exp3 plot

Every arm fine-tunes the in-row checkpoint of milestone 5 for the same 24,000
steps on the same task stream, adding ``λ`` times the noise-corrected drift of
one plain query in each of 8 tasks per batch (``eval.drift_loss``, 8 imagined
rows each). Arms live in ``results/m6/exp3/ARM/``:

- ``l0``: λ = 0, the control (the same fine-tune without the penalty);
- ``l01-target`` and ``l1-target``: λ = 0.1 and 1 on the brief's imagined rows
  (the do cell and the target);
- ``l1-full``: λ = 1 on full imagined rows, the kind EIG uses.

``evaluate`` scores one arm on fixed held-out tasks: NLL above the oracle, PIT
histograms of the true samples, and drift on both kinds of imagined row.
``plot`` draws the arms' drift, calibration and training curves, and their
Exp 2 results from ``results/m6/exp3/ARM/exp2/exp2.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from eval import drift, oracle_nll
from prior import sample_tasks

from experiments.exp1 import GRID, INK, MUTED, _git_commit, load

OUT = Path(__file__).resolve().parents[1] / "results" / "m6" / "exp3"
ARMS = ("l0", "l01-target", "l1-target", "l1-full")
NAMES = {
    "l0": "λ = 0 (control)",
    "l01-target": "λ = 0.1, target rows (brief)",
    "l1-target": "λ = 1, target rows (brief)",
    "l1-full": "λ = 1, full rows (as EIG)",
}
COLOURS = {
    "l0": "#7a7a7a",
    "l01-target": "#8fbcef",
    "l1-target": "#257de0",
    "l1-full": "#f47230",
}
CONTEXTS = {"observational": 0.0, "mixed": 0.5}
ROW_KINDS = ("target", "full")


@dataclass(frozen=True)
class Exp3Config:
    """Held-out task counts, PIT bins and drift settings."""

    rows: tuple[int, ...] = (32, 200)
    tasks: int = 512
    queries: int = 8
    samples: int = 8
    pit_bins: int = 20
    drift_rows: tuple[int, ...] = (32, 199)
    drift_tasks: int = 512
    drift_queries: int = 2
    imagined: int = 32
    chunk: int = 16
    seed: int = 50_000


def _mean_se(x: torch.Tensor, per_task: int) -> dict:
    """Mean and a standard error clustered by task."""
    tasks = x.reshape(-1, per_task).mean(1).double()
    return {
        "mean": round(float(tasks.mean()), 6),
        "se": round(float(tasks.std() / len(tasks) ** 0.5), 6),
    }


def _count(rows: int, share: float, min_observational: int, n: int) -> torch.Tensor:
    return torch.full((n,), min(int(rows * share), rows - min_observational))


@torch.no_grad()
def evaluate(checkpoint: Path, config: Exp3Config) -> dict:
    """NLL above the oracle, PIT histograms and drift on fixed held-out tasks."""
    model, prior = load(checkpoint)
    out: dict = {"calibration": {}, "drift": {}}
    held_out = replace(prior, queries=config.queries, samples=config.samples)
    held_out = replace(held_out, query_reveal=0.0)
    generator = torch.Generator().manual_seed(config.seed)
    for context, share in CONTEXTS.items():
        for rows in config.rows:
            pits, excess, confounded = [], [], []
            for _ in range(config.tasks // config.chunk):
                count = _count(rows, share, prior.min_observational, config.chunk)
                task = sample_tasks(
                    held_out, config.chunk, generator, "cpu", rows, count
                )
                logits = model(task)
                expanded = logits[:, :, None].expand(-1, -1, config.samples, -1)
                pits.append(model.bar.cdf(expanded, task.query_samples))
                nll = -model.log_prob(task).mean((1, 2))
                excess.append(nll - oracle_nll(task).mean(-1))
                confounded.append(task.scm.confounded)
            pit, gap = torch.cat(pits), torch.cat(excess)
            hidden = torch.cat(confounded)
            bins = config.pit_bins
            share_of = torch.histc(pit, bins=bins, min=0, max=1) / pit.numel()
            out["calibration"][f"{context}/{rows}"] = {
                "excess": _mean_se(gap, 1),
                "excess_unconfounded": _mean_se(gap[~hidden], 1),
                "excess_confounded": _mean_se(gap[hidden], 1),
                "pit_histogram": [round(float(x) * bins, 4) for x in share_of],
                "pit_sd": round(float(pit.std()), 4),
                "pit_ks": round(float(_ks_uniform(pit.flatten())), 4),
            }
            print(context, rows, out["calibration"][f"{context}/{rows}"], flush=True)
    plain = replace(prior, queries=config.drift_queries, samples=1, query_reveal=0.0)
    for context, share in CONTEXTS.items():
        for rows in config.drift_rows:
            for kind in ROW_KINDS:
                generator = torch.Generator().manual_seed(config.seed + rows)
                stats: dict[str, list] = {}
                for _ in range(config.drift_tasks // config.chunk):
                    count = _count(rows, share, prior.min_observational, config.chunk)
                    task = sample_tasks(
                        plain, config.chunk, generator, "cpu", rows, count
                    )
                    result = drift(model, task, config.imagined, generator, kind)
                    for key, value in result.items():
                        stats.setdefault(key, []).append(value)
                s = {key: torch.cat(value) for key, value in stats.items()}
                q = config.drift_queries
                per_task = (s["kl"] - s["noise"]).reshape(-1, q).mean(1)
                out["drift"][f"{context}/{rows}/{kind}"] = {
                    "drift": _mean_se(s["kl"] - s["noise"], q),
                    "update": _mean_se(s["update"], q),
                    "per_task": [round(float(x), 7) for x in per_task],
                    "significant_shift": round(
                        float((s["shift"].abs() > 2 * s["shift_se"]).float().mean()), 3
                    ),
                }
                print(context, rows, kind, out["drift"][f"{context}/{rows}/{kind}"],
                      flush=True)  # fmt: skip
    return out


def _ks_uniform(u: torch.Tensor) -> float:
    """Kolmogorov-Smirnov distance between PITs and the uniform distribution."""
    u = u.double().sort().values
    n = u.numel()
    above = torch.arange(1, n + 1, dtype=torch.float64) / n - u
    below = u - torch.arange(n, dtype=torch.float64) / n
    return float(torch.maximum(above, below).max())


def _style(ax: plt.Axes) -> None:
    ax.grid(color=GRID, lw=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


SETTINGS = (("observational", 32), ("observational", 199), ("mixed", 32),
            ("mixed", 199))  # fmt: skip


def drift_change(evaluations: dict) -> dict:
    """Each penalised arm's drift against the control's, paired over tasks.

    Returns, per arm, setting and kind of imagined row, the mean change in
    per-task drift as a percentage of the control's mean drift, and its SE.
    """
    control = evaluations["l0"]["drift"]
    out: dict = {}
    for arm, result in evaluations.items():
        if arm == "l0":
            continue
        out[arm] = {}
        for key, r in result["drift"].items():
            base = torch.tensor(control[key]["per_task"], dtype=torch.float64)
            gap = torch.tensor(r["per_task"], dtype=torch.float64) - base
            scale = 100 / float(base.mean())
            out[arm][key] = {
                "percent": round(float(gap.mean()) * scale, 1),
                "se": round(float(gap.std() / len(gap) ** 0.5) * scale, 1),
            }
    return out


def plot_drift(evaluations: dict, title: str, path: Path) -> None:
    """Change in drift against the control, paired over tasks, per kind of row."""
    change = drift_change(evaluations)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200, sharey=True)
    labels = [f"{context}\n{rows} rows" for context, rows in SETTINGS]
    offsets = torch.linspace(-0.2, 0.2, len(change))
    for ax, kind in zip(axes, ROW_KINDS, strict=True):
        for offset, (arm, result) in zip(offsets, change.items(), strict=True):
            keys = [f"{context}/{rows}/{kind}" for context, rows in SETTINGS]
            means = [result[k]["percent"] for k in keys]
            errors = [2 * result[k]["se"] for k in keys]
            x = torch.arange(len(SETTINGS)) + float(offset)
            ax.errorbar(x, means, yerr=errors, fmt="o", ms=7, color=COLOURS[arm],
                        elinewidth=1.5, capsize=0, label=NAMES[arm])  # fmt: skip
        ax.axhline(0, color=INK, lw=1)
        ax.axhline(-100, color=MUTED, lw=1, ls=":")
        ax.set_xticks(range(len(SETTINGS)), labels, fontsize=10)
        title_of = {"target": "Imagined rows: do cell and target (brief)",
                    "full": "Imagined rows: every cell (as EIG)"}  # fmt: skip
        ax.set_title(title_of[kind], loc="left")
        _style(ax)
    axes[0].set_ylabel("drift against λ = 0, % (±2 SE, paired)\n-100 = no drift")
    axes[1].set_ylim(-120, 45)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def plot_calibration(evaluations: dict, title: str, path: Path) -> None:
    """PIT histograms per arm at 200 rows, for both context types."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200, sharey=True)
    for ax, context in zip(axes, CONTEXTS, strict=True):
        for arm, result in evaluations.items():
            r = result["calibration"][f"{context}/200"]
            heights = r["pit_histogram"]
            edges = torch.linspace(0, 1, len(heights) + 1)
            label = f"{NAMES[arm]}  (KS {r['pit_ks']:.3f})"
            ax.stairs(heights, edges, color=COLOURS[arm], lw=2, label=label,
                      baseline=None)  # fmt: skip
        ax.axhline(1, color=INK, lw=1)
        ax.set_ylim(0.6, 1.4)
        names = {"observational": "Observational context, 200 rows",
                 "mixed": "Half-interventional context, 200 rows"}  # fmt: skip
        ax.set_title(names[context], loc="left")
        ax.set_xlabel("PIT of the true outcome")
        ax.legend(frameon=False, fontsize=9, loc="lower center")
        _style(ax)
    axes[0].set_ylabel("density of PITs (1 = calibrated)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def plot_training(logs: dict, title: str, path: Path) -> None:
    """Validation NLL above the oracle and full-row drift against training steps."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200)
    for arm, records in logs.items():
        steps = [r["step"] for r in records]
        excess = [r["validation"]["mixed/200"]["excess_confounded"] for r in records]
        observed = [r["validation"]["observational/200"]["excess_confounded"]
                    for r in records]  # fmt: skip
        drifts = [r["validation"]["drift/observational/64"]["full"]["drift"]
                  for r in records]  # fmt: skip
        axes[0].plot(steps, excess, "-", color=COLOURS[arm], lw=2, label=NAMES[arm])
        axes[0].plot(steps, observed, "--", color=COLOURS[arm], lw=2)
        axes[1].plot(steps, drifts, "-", color=COLOURS[arm], lw=2, marker="o", ms=4)
    axes[0].plot([], [], "-", color=MUTED, label="half interventional")
    axes[0].plot([], [], "--", color=MUTED, label="observational")
    axes[0].set_title("Confounded tasks, 200 rows: NLL above the oracle", loc="left")
    axes[0].set_ylabel("nats per query")
    axes[1].set_title("Drift, observational, 64 rows, full imagined rows", loc="left")
    axes[1].set_ylabel("nats on the bin masses")
    axes[1].axhline(0, color=INK, lw=1)
    for ax in axes:
        ax.set_xlabel("fine-tuning steps")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def plot_exp2(summaries: dict, title: str, path: Path) -> None:
    """Exp 2's active-minus-direct gap per arm, paired over tasks."""
    panels = ("unconfounded", "confounded")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200, sharey=True)
    for ax, panel in zip(axes, panels, strict=True):
        for arm, summary in summaries.items():
            gap = summary[panel]["active_minus_direct"]
            mean, se = torch.tensor(gap["mean"]), torch.tensor(gap["se"])
            steps = torch.arange(len(mean))
            ax.plot(steps, mean, color=COLOURS[arm], lw=2, marker="o", ms=4,
                    label=NAMES[arm])  # fmt: skip
            ax.fill_between(steps, mean - 2 * se, mean + 2 * se, color=COLOURS[arm],
                            alpha=0.12, lw=0)  # fmt: skip
        ax.axhline(0, color=INK, lw=1)
        names = {"unconfounded": "No hidden confounder",
                 "confounded": "Hidden confounder that biases the target"}  # fmt: skip
        ax.set_title(names[panel], loc="left")
        ax.set_xlabel("experiments run (one row each)")
        _style(ax)
    axes[0].set_ylabel(
        "active minus direct, nats per query\n(above 0: active is worse)"
    )
    axes[1].legend(frameon=False, fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    """Evaluate one arm, or draw every figure from the arms done so far."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("evaluate", "plot"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    config = Exp3Config()
    if args.action == "evaluate":
        folder = OUT / args.arm
        result = evaluate(folder / "checkpoint.pt", config)
        record = {"config": asdict(config), "commit": _git_commit(), **result}
        (folder / "evaluation.json").write_text(json.dumps(record, indent=1))
        return
    done = [arm for arm in ARMS if (OUT / arm / "evaluation.json").exists()]
    evaluations = {
        a: json.loads((OUT / a / "evaluation.json").read_text()) for a in done
    }
    if "l0" in evaluations and len(evaluations) > 1:
        title = "The penalty cuts drift, most reliably on the kind of row it trains on"
        plot_drift(evaluations, title, OUT / "drift.png")
    title = "Every arm is already calibrated, so the penalty has nothing to fix"
    plot_calibration(evaluations, title, OUT / "calibration.png")
    logs = {}
    for arm in done:
        lines = (OUT / arm / "log.jsonl").read_text().splitlines()
        logs[arm] = [json.loads(x) for x in lines if '"validation"' in x]
    title = "The penalty lowers drift without costing accuracy"
    plot_training(logs, title, OUT / "training.png")
    with_exp2 = [a for a in done if (OUT / a / "exp2" / "exp2.json").exists()]
    if with_exp2:
        summaries = {
            a: json.loads((OUT / a / "exp2" / "exp2.json").read_text())["summary"]
            for a in with_exp2
        }
        title = (
            "Less drift does not measurably close the gap to always testing the cause"
        )
        plot_exp2(summaries, title, OUT / "exp2.png")


if __name__ == "__main__":
    main()
