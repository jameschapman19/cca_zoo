"""Which parts of the trained kernel head earn their place: one knockout at a time.

TabJoint runs once per task and its kernel head's inputs are kept, as in
headroom.py. Each knockout switches off one component of the head and puts the
simplest thing in its place (headroom.KNOCKOUTS), with nothing retrained or
retuned, on the same tasks as headroom.py and the real-table benchmarks. A
knockout that costs little without retraining can go: retraining could only
recover more. One that costs a lot may matter, or the rest of the head may
lean on it; retraining without it settles which.

Run: python ablate.py CHECKPOINT OUT [--tables a,b] [--discrete]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_real
import numpy as np
import pandas as pd
import torch
from evaluate_joint import load, queries, scores
from headroom import HELD, KNOCKOUTS, ROWS, TASKS, WIDTHS, Knobs, capture, fit


def main() -> None:
    """Score every knockout on every table's settings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--tables", help="comma-separated names, default every one")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--discrete", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load(Path(args.checkpoint))
    model.head.double().requires_grad_(False)
    found = evaluate_real.fetch(Path(args.cache))
    names = args.tables.split(",") if args.tables else sorted(found)
    results = {}
    for name in names:
        path, ignored = found[name]
        data = evaluate_real.continuous(pd.read_parquet(path), ignored, args.discrete)
        for width in WIDTHS:
            if data.shape[1] < 2 * evaluate_real.LOW[width]:
                continue
            for rows in ROWS:
                seed = [sum(map(ord, name)), width, rows]
                rng = np.random.default_rng(seed)
                t = evaluate_real.tasks(data, width, rows, TASKS, rng, HELD)
                hidden = queries(t, width)
                label = "tabjoint_control_single"
                inputs = capture(model, t, [*seed, 0, sum(map(ord, label))])
                b, c = t.context.shape[0], t.context.shape[2]
                cell = {}
                with torch.no_grad():
                    for knockout in KNOCKOUTS:
                        knobs = Knobs(b, c, "base", knockout).double()
                        joint = fit(model.head, inputs, knobs, args.discrete)
                        cell[knockout or "full"] = {
                            q: [round(float(x), 5) for x in v]
                            for q, v in scores(joint, t, hidden).items()
                        }
                key = f"{name}/{width}/{rows}"
                results[key] = cell
                print(
                    key,
                    {k: round(float(np.mean(v["joint"])), 3) for k, v in cell.items()},
                    flush=True,
                )
                Path(args.out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
