"""Impute held-out rows that each miss their own cells, against compute.

Real rows rarely miss whole views: each lacks its own cells. Every held-out row
here draws its own missing set M, 1 to c - 1 of its c columns at random, and is
scored on log p(x_M | x_O), the density of its missing cells given its observed
ones, per missing cell. Context rows are complete. Tasks are drawn as in
evaluate_real, so with the same seed they are the first held-out rows of its
tasks.

A consistent joint answers every row from one fit per task: the copula, our
joint heads and the TabPFN copula and kernel densities condition in closed form.
Chained TabPFN v2 builds each answer from one-column regressions, chained over
the row's missing cells in a random order, in one of two ways:

- refit: one regression per missing cell per row, on exactly the cells known at
  that step (O and the missing cells before it). The best use of TabPFN, and its
  cost grows with the number of distinct patterns: |M| fits per row and order.
- nan: one regression per column on all the others, predicting each row's cells
  with the ones not yet known as NaN, which TabPFN handles natively. At most c
  fits per task whatever the patterns: TabPFN at the compute of a joint.

Each chain runs in random orders per row, the same for both: ``--orders`` for
nan, whose extra orders cost no extra fits, and ``--refit-orders`` for refit,
whose every order costs another sum of |M| fits. With two, the mean absolute
difference of the two answers per missing cell is the
order gap (exactly zero for a joint), and the log of the average over the
first K orders, itself a proper density, is scored as a K-order ensemble
("xK", K = 2, 4, 8). Every scorer's
wall-clock seconds and TabPFN fits per task are recorded, so accuracy can be
set against compute.

Run: python evaluate_missing.py --model anchored10h=a.pt --baseline tabpfn_nan
and ``--shard 0/3`` to score every third table only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import copula
import density_baselines
import numpy as np
import pandas as pd
import torch
from evaluate_joint import load
from evaluate_real import LOW, VIEWS, Table, continuous, fetch, tasks
from joint import JointPFN
from tabjoint import TabJoint

WIDTHS, ROWS, HELD_OUT = (4,), (64, 256), 16
ENSEMBLES = (2, 4, 8)  # chained orders averaged into one density
Chained = Callable[[np.ndarray, np.ndarray, np.ndarray, list], tuple[np.ndarray, int]]


def patterns(columns: torch.Tensor, m: int, g: np.random.Generator) -> torch.Tensor:
    """Each held-out row's missing cells (b, m, c): 1 to c - 1 present columns."""
    missing = torch.zeros(len(columns), m, columns.shape[1], dtype=torch.bool)
    for i, present in enumerate(columns):
        slots = present.nonzero()[:, 0].numpy()
        for r in range(m):
            k = g.integers(1, len(slots))
            missing[i, r, g.choice(slots, k, replace=False)] = True
    return missing


def refit(
    context: np.ndarray, held: np.ndarray, missing: np.ndarray, chains: list
) -> tuple[np.ndarray, int]:
    """Log p(x_M | x_O) (orders, m), one TabPFN fit per missing cell per chain."""
    out = np.zeros((len(chains), len(held)))
    fits = 0
    for o, chain in enumerate(chains):
        for r, order in enumerate(chain):
            known = ~missing[r]
            for j in order:
                features = np.flatnonzero(known)
                out[o, r] += density_baselines.tabpfn_log_density(
                    context[:, features],
                    context[:, j],
                    held[r : r + 1, features],
                    held[r : r + 1, j],
                )[0]
                known[j] = True
                fits += 1
    return out, fits


def nan(
    context: np.ndarray, held: np.ndarray, missing: np.ndarray, chains: list
) -> tuple[np.ndarray, int]:
    """Log p(x_M | x_O) (orders, m), one TabPFN fit per column, unknowns as NaN."""
    out = np.zeros((len(chains), len(held)))
    fits = 0
    for j in range(context.shape[1]):
        features = np.delete(np.arange(context.shape[1]), j)
        x, where = [], []
        for o, chain in enumerate(chains):
            for r, order in enumerate(chain):
                if not missing[r, j]:
                    continue
                row = held[r].copy()
                row[order[list(order).index(j) + 1 :]] = np.nan
                x.append(row[features])
                where.append((o, r))
        if not where:
            continue
        o, r = np.array(where).T
        out[o, r] += density_baselines.tabpfn_log_density(
            context[:, features], context[:, j], np.stack(x), held[r, j]
        )
        fits += 1
    return out, fits


def score_joint(
    model: JointPFN | TabJoint | None, t: Table, missing: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Log p(x_M | x_O) (b, m) from one fitted joint per task, and TabPFN fits.

    ``model`` None is the copula. TabJoint runs TabPFN twice per present
    column: once for its marginal and once for its cards.
    """
    if model is None:
        fitted = copula.fit(t.context, t.observed.any(2), t.columns)
        return fitted.conditional(t.queries.double(), missing), 0
    joint = model(t.context, t.observed, t.columns, VIEWS)
    fits = 2 * int(t.columns.sum()) if isinstance(model, TabJoint) else 0
    return joint.conditional(t.queries, missing).double(), fits


def score_scores(
    fit: Callable, t: Table, missing: torch.Tensor, g: np.random.Generator
) -> tuple[torch.Tensor, int]:
    """Log p(x_M | x_O) (b, m) from a density on TabPFN's scores, and its fits."""
    out = torch.zeros(missing.shape[:2], dtype=torch.float64)
    fits = 0
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0]
        density = fit(
            t.context[i][:, slots].double().numpy(),
            t.queries[i][:, slots].double().numpy(),
            g,
        )
        everything = torch.ones(1, len(slots), dtype=torch.bool)
        out[i] = density.log_prob(everything) - density.log_prob(~missing[i][:, slots])
        fits += len(slots)
    return out, fits


def score_chained(
    chained: Chained,
    t: Table,
    missing: torch.Tensor,
    chains: list,
) -> tuple[torch.Tensor, int]:
    """Log p(x_M | x_O) (orders, b, m) of chained TabPFN, and its fits.

    ``chains`` holds each order's per-task, per-row orders of missing columns.
    """
    out = torch.zeros(len(chains), *missing.shape[:2], dtype=torch.float64)
    fits = 0
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0]
        found, n = chained(
            t.context[i][:, slots].double().numpy(),
            t.queries[i][:, slots].double().numpy(),
            missing[i][:, slots].numpy(),
            [chain[i] for chain in chains],
        )
        out[:, i] = torch.from_numpy(found)
        fits += n
    return out, fits


def per_cell(loglik: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
    """Log-likelihood per missing cell (b,), pooled over each task's rows."""
    return loglik.sum(-1) / missing.sum((1, 2))


@torch.no_grad()
def orders(
    label: str, loglik: torch.Tensor, missing: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Per-cell scores (b,) of a chain's first order and of its K-order ensembles."""
    found = {label: per_cell(loglik[0], missing)}
    for k in ENSEMBLES:
        if k <= len(loglik):
            mean = torch.logsumexp(loglik[:k], 0) - np.log(k)
            found[f"{label}_x{k}"] = per_cell(mean, missing)
    return found


def evaluate(
    models: dict[str, JointPFN | TabJoint],
    tables: dict[str, np.ndarray],
    baselines: list[str],
    b: int,
    held: int,
    count: dict[str, int],
    device: torch.device,
    rows: tuple[int, ...] = ROWS,
) -> dict:
    """Per-cell log-likelihood, standard error, seconds and fits for every scorer.

    ``se`` is the standard error over tasks of each scorer's lead over the
    copula, ``tasks`` every task's score, and ``gap`` each chained scorer's
    order gap. ``count`` holds each chained scorer's number of orders.
    """
    results = {}
    for (name, data), width, size in (
        (t, w, r) for t in tables.items() for w in WIDTHS for r in rows
    ):
        if data.shape[1] < 2 * LOW[width]:
            continue
        seed = [sum(map(ord, name)), width, size]
        t = tasks(data, width, size, b, np.random.default_rng(seed), held)
        g = np.random.default_rng([*seed, 1])
        missing = patterns(t.columns, held, g)
        chains = [  # [order][task][row]: missing columns, as present-column indices
            [
                [
                    g.permutation(np.flatnonzero(row))
                    for row in missing[i][:, on].numpy()
                ]
                for i, on in enumerate(t.columns)
            ]
            for _ in range(max(count.values()))
        ]
        found, seconds, fits, gaps = {}, {}, {}, {}

        def timed(label: str, run: Callable[[], tuple[torch.Tensor, int]]) -> None:
            start = time.perf_counter()
            loglik, n = run()
            seconds[label] = (time.perf_counter() - start) / b
            fits[label] = n / b
            if loglik.dim() == 3:  # chained: (orders, b, m)
                found.update(orders(label, loglik, missing))
                if len(loglik) > 1:
                    rows_gap = (loglik[0] - loglik[1]).abs() / missing.sum(-1)
                    gaps[label] = rows_gap.mean(-1)
            else:
                found[label] = per_cell(loglik, missing)

        timed("copula", lambda: score_joint(None, t, missing))
        on = t.to(device)
        for label, model in models.items():
            # the CCAPFN body draws random column ids on every forward
            label_seed = np.random.default_rng([*seed, sum(map(ord, label))])
            torch.manual_seed(int(label_seed.integers(2**31)))
            timed(
                label,
                lambda model=model: tuple(
                    v.cpu() if torch.is_tensor(v) else v
                    for v in score_joint(model, on, missing.to(device))
                ),
            )
        for label in baselines:
            g_label = np.random.default_rng([*seed, sum(map(ord, label))])
            if label in SCORES:
                fit = SCORES[label]
                timed(label, lambda fit=fit: score_scores(fit, t, missing, g_label))
            else:
                chained = CHAINED[label]
                timed(
                    label,
                    lambda chained=chained, k=count[label]: score_chained(
                        chained, t, missing, chains[:k]
                    ),
                )
        cell = {
            "columns": int(min(2 * width, data.shape[1])),
            "missing_cells": int(missing.sum()),
            "loglik": {k: float(v.mean()) for k, v in found.items()},
            "se": {
                k: float((v - found["copula"]).std() / b**0.5)
                for k, v in found.items()
                if k != "copula"
            },
            "seconds": seconds,
            "fits": fits,
            "gap": {k: float(v.mean()) for k, v in gaps.items()},
            "tasks": {k: [round(float(x), 5) for x in v] for k, v in found.items()},
        }
        results[f"{name}/{width}/{size}"] = cell
        print(
            f"{name}/{width}/{size}",
            json.dumps({k: cell[k] for k in ("loglik", "seconds", "fits", "gap")}),
            flush=True,
        )
    return results


SCORES = {
    "tabpfn_copula": density_baselines.tabpfn_gaussian,
    "tabpfn_kernel": density_baselines.tabpfn_kernels,
}
CHAINED = {"tabpfn_nan": nan, "tabpfn_refit": refit}


def main() -> None:
    """Parse arguments, fetch the suite, evaluate and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", default=[], help="LABEL=path/joint.pt"
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        choices=(*SCORES, *CHAINED),
    )
    parser.add_argument("--shard", default="0/1", help="i/n: every nth table from i")
    parser.add_argument("--tables", nargs="*", help="only these tables")
    parser.add_argument("--tasks", type=int, default=8, help="tasks per cell")
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    parser.add_argument("--held-out", type=int, default=HELD_OUT)
    parser.add_argument("--orders", type=int, default=2, help="nan orders per row")
    parser.add_argument("--refit-orders", type=int, default=1)
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--out", default="eval_missing")
    parser.add_argument("--device", default="cpu", help="where the models run")
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    shard, shards = map(int, args.shard.split("/"))
    found = sorted(fetch(Path(args.cache)).items())[shard::shards]
    tables = {}
    for name, (path, ignored) in found:
        if args.tables and name not in args.tables:
            continue
        data = continuous(pd.read_parquet(path), ignored)
        if data.shape[1] >= 2 * LOW[WIDTHS[0]]:
            tables[name] = data
    print(f"{len(tables)} tables:", {k: v.shape for k, v in tables.items()}, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate(
        models,
        tables,
        args.baseline,
        args.tasks,
        args.held_out,
        {"tabpfn_nan": args.orders, "tabpfn_refit": args.refit_orders},
        device,
        tuple(args.rows),
    )
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
