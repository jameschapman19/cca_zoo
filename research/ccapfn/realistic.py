"""Training tasks from TabICL's prior, made to look more like real tables.

TabICL's structural causal model prior (random MLPs and trees, BSD 3-Clause,
https://github.com/soda-inria/tabicl) gives whole regression tables; drawing
them is too slow to do every step, so ``build`` fills a bank of tables once
and ``draw`` cuts training tasks out of it: random rows and columns, split
into views, with missing cells as in prior.py. Two transforms add what the
real-table gap points at and smooth SCM tables rarely have:

- lattices: a share of the tasks put about half their columns on a lattice
  of 2 to 16 levels (prior._quantise), so rows tie;
- duplicates: a share of the tasks repeat some rows, in the context and the
  queries alike, as real tables with repeated measurements do.

Near-deterministic relations come from TabICL itself, whose noise scale runs
down to 1e-4. The tasks carry no density.

Build a bank: python realistic.py bank.pt --tables 40000 --jobs 4
"""

from __future__ import annotations

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from prior import CAUSAL, K_MAX, Tasks, _present, _quantise, _shapes

ROWS, COLUMNS = 512, 16  # bank tables: enough for 256 context rows and queries


def _part(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``count`` standardised tables, zero-padded to COLUMNS, and their widths."""
    from tabicl.prior import PriorDataset

    warnings.filterwarnings("ignore")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    import numpy as np

    np.random.seed(seed)
    prior = PriorDataset(
        regression=True, batch_size=8, batch_size_per_gp=1, min_features=3,
        max_features=COLUMNS - 1, min_seq_len=ROWS, max_seq_len=ROWS + 1,
        prior_type="mix_scm", n_jobs=1,
    )  # fmt: skip
    values = torch.zeros(count, ROWS, COLUMNS)
    widths = torch.zeros(count, dtype=torch.long)
    filled = 0
    while filled < count:
        x, y, d, _, _ = prior.get_batch()
        for i in range(len(d)):
            table = torch.cat([x[i, :ROWS, : int(d[i])], y[i, :ROWS, None]], 1)
            table = table[:, table.std(0) > 1e-6].float()
            if table.shape[1] < 4 or not torch.isfinite(table).all() or filled == count:
                continue
            table = (table - table.mean(0)) / table.std(0)
            values[filled, :, : table.shape[1]] = table
            widths[filled] = table.shape[1]
            filled += 1
    return values, widths


def build(tables: int, jobs: int, seed: int) -> dict[str, torch.Tensor]:
    """A bank of ``tables`` tables drawn in ``jobs`` processes."""
    each = -(-tables // jobs)
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(_part, range(seed, seed + jobs), [each] * jobs))
    return {
        "values": torch.cat([p[0] for p in parts])[:tables],
        "widths": torch.cat([p[1] for p in parts])[:tables],
    }


def draw(
    bank: dict[str, torch.Tensor],
    b: int,
    rows: int,
    width: int,
    views: int,
    queries: int,
    g: torch.Generator,
    lattice: float = 0.5,
    duplicates: float = 0.25,
) -> Tasks:
    """``b`` tasks cut from the bank, padded like prior.sample's."""
    n, widths = _shapes(b, rows, width, views, g, exact=False)
    need = widths.sum(1)
    found = bank["widths"]
    picked = torch.empty(b, dtype=torch.long)
    for i in range(b):
        fits = (found >= need[i]).nonzero()[:, 0]
        picked[i] = fits[torch.randint(len(fits), (), generator=g)]
    total = rows + queries
    data = torch.zeros(b, total, views * width)
    columns = torch.zeros(b, views * width, dtype=torch.bool)
    for i in range(b):
        table = bank["values"][picked[i]]
        order = torch.randperm(ROWS, generator=g)[:total]
        chosen = torch.randperm(int(found[picked[i]]), generator=g)
        start = 0
        for v in range(views):
            w = int(widths[i, v])
            slots = v * width + torch.arange(w)
            data[i][:, slots] = table[order][:, chosen[start : start + w]]
            columns[i, slots] = True
            start += w
    repeat = torch.rand(b, generator=g) < duplicates
    for i in repeat.nonzero()[:, 0]:  # some rows become copies of context rows
        share = float(torch.rand((), generator=g)) * 0.3
        copies = (torch.rand(total, generator=g) < share).nonzero()[:, 0]
        sources = torch.randint(int(n[i]), (len(copies),), generator=g)
        data[i, copies] = data[i, sources]
    present = _present(n, columns, rows, views, g, missing=True)
    context = data[:, :rows] * present
    tasks = Tasks(
        context=context,
        observed=present,
        queries=data[:, rows:],
        columns=columns,
        strength=torch.zeros(b, K_MAX),
        members=torch.zeros(b, K_MAX, views, dtype=torch.bool),
        kind=torch.full((b,), CAUSAL),
        linear_context=context,
        linear_queries=data[:, rows:],
    )
    return _quantise(tasks, lattice, g) if lattice > 0 else tasks


def main() -> None:
    """Build a bank and save it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--tables", type=int, default=40_000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    began = time.time()
    bank = build(args.tables, args.jobs, args.seed)
    torch.save(bank, Path(args.out))
    widths = bank["widths"].float()
    print(
        f"{len(widths)} tables in {(time.time() - began) / 60:.1f} min,",
        f"median width {widths.median():.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
