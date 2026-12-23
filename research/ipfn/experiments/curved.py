"""Milestone 7: a curved-trained model against the linear-trained one it started from.

Run from the project root:

    python -m experiments.curved LINEAR_CHECKPOINT CURVED_CHECKPOINT --out FOLDER

Scores both models on the same fresh tasks from the curved and the linear prior,
with observational and half-interventional contexts of 200 rows. The two kinds of
context share neither tasks nor SCMs; the two models share everything. Writes
``accuracy.json``: excess over the oracle in nats, mean and SE over tasks.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from eval import oracle_nll
from prior import sample_tasks
from train import PRIORS

from experiments.exp1 import _git_commit, load

ROWS = 200
TASKS = 1024
CHUNK = 64


def _mean_se(x: torch.Tensor) -> list[float]:
    return [round(float(x.mean()), 4), round(float(x.std() / len(x) ** 0.5), 4)]


@torch.no_grad()
def main() -> None:
    """Score both models and write the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("linear", type=Path)
    parser.add_argument("curved", type=Path)
    parser.add_argument("--tasks", type=int, default=TASKS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = {"linear": load(args.linear)[0], "curved": load(args.curved)[0]}
    result: dict = {}
    for name in ("curved", "brief"):
        prior = replace(PRIORS[name], queries=16, samples=8, query_reveal=0.0,
                        oracle_draws=4096)  # fmt: skip
        for context, share in (("observational", 0.0), ("mixed", 0.5)):
            generator = torch.Generator().manual_seed(70_000 + int(share * 10))
            excess: dict[str, list] = {m: [] for m in models}
            confounded = []
            for _ in range(args.tasks // CHUNK):
                count = torch.full((CHUNK,), int(ROWS * share))
                task = sample_tasks(prior, CHUNK, generator, "cpu", ROWS, count)
                exact = oracle_nll(task).mean(-1)
                confounded.append(task.scm.confounded)
                for m, model in models.items():
                    nll = -model.log_prob(task).mean((1, 2))
                    excess[m].append(nll - exact)
            hidden = torch.cat(confounded)
            both = {m: torch.cat(x) for m, x in excess.items()}
            for kind, keep in (("unconfounded", ~hidden), ("confounded", hidden)):
                row = {m: _mean_se(x[keep]) for m, x in both.items()}
                row["change"] = _mean_se((both["curved"] - both["linear"])[keep])
                row["tasks"] = int(keep.sum())
                result[f"{name}/{context}/{kind}"] = row
                print(f"{name}/{context}/{kind}", row, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"commit": _git_commit(), "linear": str(args.linear),
              "curved": str(args.curved), "rows": ROWS, "result": result}  # fmt: skip
    (args.out / "accuracy.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
