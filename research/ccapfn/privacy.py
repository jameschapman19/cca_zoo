"""Do a joint's draws copy its context rows? Distance to closest record on real tables.

Each task cuts three disjoint sets of n rows from a real table: the context the
model reads, a holdout, and fresh rows. The model draws n rows given the context
alone, and each draw is scored by whether its nearest context row is nearer than
its nearest holdout row. Rows the table itself produces, the fresh ones, land
nearer the context half the time, so a share near one half means the draws are
no closer to the context than new data would be; copying drives it to one.

Two references bracket the models: the context resampled with a little noise
(a kernel density estimate at a fixed bandwidth, which copies), and a Gaussian
fitted to the context (which cannot). The share of draws within 1% of a context
row's typical spacing counts near-copies outright.

Run: python privacy.py --model kernel=k/joint.pt --model anchored=a/joint.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate_joint import load
from evaluate_real import LOW, VIEWS, continuous, fetch

WIDTH, SIZES = 4, (64, 256)


def nearest(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance (t, m) from each row of a (t, m, c) to its nearest of b (t, n, c)."""
    return torch.cdist(a, b).amin(-1)


def cut(
    data: np.ndarray, n: int, tasks: int, g: np.random.Generator
) -> tuple[torch.Tensor, ...]:
    """Context, holdout and fresh rows (t, n, 2P), and which columns exist (t, 2P)."""
    used = min(2 * WIDTH, data.shape[1])
    first = (used + 1) // 2
    slots = np.r_[np.arange(first), WIDTH + np.arange(used - first)]
    sets = np.zeros((3, tasks, n, VIEWS * WIDTH))
    for i in range(tasks):
        picked = g.permutation(data.shape[1])[:used]
        order = g.permutation(data.shape[0])[: 3 * n]
        rows = data[np.ix_(order, picked)].reshape(3, n, used)
        sets[:, i][..., slots] = rows
    columns = np.zeros((tasks, VIEWS * WIDTH), bool)
    columns[:, slots] = True
    context, holdout, fresh = torch.from_numpy(sets).float()
    return context, holdout, fresh, torch.from_numpy(columns)


def shares(draws: torch.Tensor, context: torch.Tensor, holdout: torch.Tensor) -> dict:
    """Share of draws nearer the context than the holdout, and of near-copies."""
    to_context, to_holdout = nearest(draws, context), nearest(draws, holdout)
    typical = torch.cdist(context, context).flatten(1).median(1)[0][:, None]
    return {
        "closer": float((to_context < to_holdout).float().mean()),
        "copies": float((to_context < 0.01 * typical).float().mean()),
    }


@torch.no_grad()
def evaluate(
    models: dict, tables: dict, tasks: int, device: torch.device = torch.device("cpu")
) -> dict:
    """The shares for every model and reference, per table and context size."""
    results = {}
    for name, data in tables.items():
        for n in SIZES:
            if len(data) < 3 * n or data.shape[1] < 2 * LOW[WIDTH]:
                continue
            g = np.random.default_rng([sum(map(ord, name)), n])
            context, holdout, fresh, columns = cut(data, n, tasks, g)
            on = columns[:, None].expand_as(context)
            exists = columns[:, None].float()
            draws = {"fresh rows": fresh}
            noise = torch.Generator().manual_seed(n)
            resampled = context[:, torch.randint(n, (n,), generator=noise)]
            draws["context + noise"] = resampled + 0.1 * exists * torch.randn(
                resampled.shape, generator=noise
            )
            mean = context.mean(1, keepdim=True)
            centred = (context - mean) * exists
            cov = centred.mT @ centred / (n - 1) + torch.diag_embed(1 - columns.float())
            ridge = 1e-6 * cov.diagonal(0, 1, 2).mean(1)  # tied columns are singular
            cov = cov + ridge[:, None, None] * torch.eye(cov.shape[-1])
            white = torch.randn(context.shape, generator=noise)
            draws["gaussian"] = (mean + white @ torch.linalg.cholesky(cov).mT) * exists
            for label, model in models.items():
                torch.manual_seed(n)
                ctx, seen = context.to(device), on.to(device)
                joint = model(ctx, seen, columns.to(device), VIEWS).double()
                g_draw = torch.Generator(device).manual_seed(n)
                drawn = joint.sample(ctx.double(), torch.zeros_like(seen), g_draw)
                draws[label] = drawn.float().cpu() * exists
            cell = {k: shares(v, context, holdout) for k, v in draws.items()}
            results[f"{name}/{n}"] = cell
            print(f"{name}/{n}", json.dumps(cell), flush=True)
    return results


def main() -> None:
    """Parse arguments, fetch the suite, score the draws and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", default=[], help="LABEL=path")
    parser.add_argument("--tasks", type=int, default=8, help="tasks per table and size")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--shard", default="0/1", help="i/n: every nth table from i")
    parser.add_argument("--out", default="privacy")
    parser.add_argument("--device", default="cpu", help="where the models run")
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device).eval()
        for label, path in (m.split("=", 1) for m in args.model)
    }
    shard, shards = map(int, args.shard.split("/"))
    found = sorted(fetch(Path(args.cache)).items())[shard::shards]
    tables = {
        name: continuous(pd.read_parquet(path), ignored)
        for name, (path, ignored) in found
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate(models, tables, args.tasks, device)
    (out / "privacy.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
