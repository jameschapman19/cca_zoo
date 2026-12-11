"""TabPFN v2's order gap: the same held-out rows' density chained in two orders.

Chained TabPFN is a joint density for one order of the columns: the first
column given an independent noise feature, then each column given those
before it. Two random orders give two densities for the same rows. The gap
is the mean over held-out rows of |log p_1(x) - log p_2(x)| per cell, the
measure evaluate_joint.py uses for the masked head. Each cell also reports
each order's mean log-likelihood per cell and that of their average density.

With --same-order the two chains share one order and only the noise feature is
redrawn: the control for how much of the gap is TabPFN's own randomness.

Run: python tabpfn_order_gap.py --out order_gap.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from density_baselines import _tabpfn_log_density
from evaluate_real import LOW, continuous, fetch, tasks
from scipy.special import logsumexp

TABLES = ("red_wine", "kin8nm", "abalone", "superconductivity", "pumadyn32nh")


def chain(
    order: np.ndarray, context: np.ndarray, held: np.ndarray, g: np.random.Generator
) -> np.ndarray:
    """Log-density (m,) of the held-out rows, the columns chained in ``order``."""
    noise = g.standard_normal((len(context) + len(held), 1))
    total = np.zeros(len(held))
    for k, column in enumerate(order):
        x = context[:, order[:k]] if k else noise[: len(context)]
        x_held = held[:, order[:k]] if k else noise[len(context) :]
        total += _tabpfn_log_density(x, context[:, column], x_held, held[:, column])
    return total


def main() -> None:
    """Score every table, width and context size, and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", default=",".join(TABLES))
    parser.add_argument("--widths", default="4,8")
    parser.add_argument("--rows", default="64,256")
    parser.add_argument("--tasks", type=int, default=8, help="tasks per cell")
    parser.add_argument("--held-out", type=int, default=64)
    parser.add_argument("--same-order", action="store_true", help="the control")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--out", default="order_gap.json")
    args = parser.parse_args()
    found = fetch(Path(args.cache))
    result = {}
    for name in args.tables.split(","):
        data = continuous(pd.read_parquet(found[name][0]), found[name][1])
        for width in map(int, args.widths.split(",")):
            if data.shape[1] < 2 * LOW[width]:
                continue
            for rows in map(int, args.rows.split(",")):
                seed = [sum(map(ord, name)), width, rows]
                t = tasks(
                    data, width, rows, args.tasks, np.random.default_rng(seed),
                    args.held_out,
                )  # fmt: skip
                g = np.random.default_rng([width, rows, 7])
                gaps, logliks, started = [], [], time.time()
                for i in range(len(t.columns)):
                    present = t.columns[i].nonzero()[:, 0].numpy()
                    context = t.context[i].double().numpy()
                    held = t.queries[i].double().numpy()
                    fixed = g.permutation(present) if args.same_order else None
                    chains = [
                        chain(
                            fixed if args.same_order else g.permutation(present),
                            context, held, g,
                        )
                        for _ in range(2)
                    ]  # fmt: skip
                    d = len(present)
                    gaps.append(np.abs(chains[0] - chains[1]).mean() / d)
                    both = logsumexp(np.stack(chains), 0) - np.log(2)
                    logliks.append([c.mean() / d for c in (*chains, both)])
                means = np.array(logliks).mean(0)
                cell = {
                    "order_gap": float(np.mean(gaps)),
                    "order_1": float(means[0]),
                    "order_2": float(means[1]),
                    "average_of_two": float(means[2]),
                    "seconds": round(time.time() - started),
                }
                result[f"{name}/{width}/{rows}"] = cell
                print(f"{name}/{width}/{rows}", json.dumps(cell), flush=True)
                Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
