"""Does a joint head's predictive drift when it learns from its own imagined rows?

A Bayesian predictive is a martingale: draw k rows from the predictive, add
them to the context, and the new predictive equals the old one on average.
For each synthetic task this compares, on 256 held-out rows, three densities,
each the average of REFITS fits (the head's column ids and slots are random,
so a single fit is noisy):

* base: fitted to the context;
* imagined: each fit's own k drawn rows added to the context, then refitted;
* real: k more true rows added, then refitted, which sets the scale.

Drift is imagined minus base, in nats per cell, and should be zero; the gain
from real rows is real minus base. Both are averaged over held-out rows. The
floor is a second, independent base minus the first: the noise in either.

Run: python drift.py --model population=run/joint.pt --model anchored=a.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch
from evaluate_joint import load
from prior import KINDS, sample

VIEWS, WIDTH, ROWS = 2, 4, (32, 64, 128)
REFITS = 4


@torch.no_grad()
def averaged(
    model: torch.nn.Module,
    context: torch.Tensor,
    queries: torch.Tensor,
    columns: torch.Tensor,
    extra: list[torch.Tensor] | None,
) -> torch.Tensor:
    """Log of the mean density (b, m) over REFITS fits.

    The r-th fit's context is extended by ``extra[r]`` (b, k, c) when given.
    """
    logs = []
    for r in range(REFITS):
        rows = context if extra is None else torch.cat([context, extra[r]], 1)
        joint = model(rows, torch.ones_like(rows, dtype=torch.bool), columns, VIEWS)
        logs.append(joint.double().log_prob(queries.double()))
    return torch.logsumexp(torch.stack(logs), 0) - math.log(REFITS)


@torch.no_grad()
def imagined(
    model: torch.nn.Module,
    context: torch.Tensor,
    queries: torch.Tensor,
    columns: torch.Tensor,
    k: int,
    g: torch.Generator,
) -> torch.Tensor:
    """Like :func:`averaged`, each fit refitted after adding k of its own draws."""
    logs = []
    observed = torch.ones_like(context, dtype=torch.bool)
    for _ in range(REFITS):
        joint = model(context, observed, columns, VIEWS)
        template = context[:, :k]
        drawn = joint.sample(template, torch.zeros_like(template, dtype=torch.bool), g)
        rows = torch.cat([context, drawn.to(context.dtype)], 1)
        refit = model(rows, torch.ones_like(rows, dtype=torch.bool), columns, VIEWS)
        logs.append(refit.double().log_prob(queries.double()))
    return torch.logsumexp(torch.stack(logs), 0) - math.log(REFITS)


def main() -> None:
    """Parse arguments, measure and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", required=True,
                        help="LABEL=path/joint.pt")  # fmt: skip
    parser.add_argument("--tasks", type=int, default=8, help="tasks per cell")
    parser.add_argument("--out", default="drift.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(path).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    g = torch.Generator().manual_seed(97)  # the tasks
    draws = torch.Generator(device=device).manual_seed(98)  # the imagined rows
    out = {}
    for kind, rows in itertools.product(KINDS, ROWS):
        k = rows
        t = sample(
            args.tasks, rows + k, WIDTH, VIEWS, 256, g, exact=True,
            kind=KINDS[kind], missing=False, density=False, ancestral=True,
        )  # fmt: skip
        t = t.to(device)
        context, more = t.context[:, :rows], t.context[:, rows:]
        cells = t.columns.sum(1).double()[:, None]
        cell = {}
        for label, model in models.items():
            base = averaged(model, context, t.queries, t.columns, None)
            dream = imagined(model, context, t.queries, t.columns, k, draws)
            real = averaged(model, context, t.queries, t.columns, [more] * REFITS)
            again = averaged(model, context, t.queries, t.columns, None)
            cell[label] = {
                "drift": float(((dream - base) / cells).mean()),
                "real gain": float(((real - base) / cells).mean()),
                "floor": float(((again - base) / cells).mean()),
            }
        out[f"{kind}/{rows}"] = cell
        print(kind, rows, json.dumps(cell), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
