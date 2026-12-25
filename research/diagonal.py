"""LeJEPA with one predictor weight per coordinate, scored on raw coordinates.

With whitened outputs, ``sum_i (a_i z_x,i - z_y,i)^2`` at the best ``a`` is
``sum_i 1 - c_i^2``. A rotation keeps ``sum_i c_i`` but lowers ``sum_i c_i^2``
unless the cross-correlation stays diagonal, so learnable ``a`` picks the basis
that the identity predictor cannot.

Predicted before running: identity predictor leaves the two sources mixed in
the coordinates; diagonal predictor separates them (each coordinate above 0.9
with its own source) at kappa 0 and 0.35.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nested import mlp
from overlap import data
from torch import Tensor

from cca_zoo.deep._lejepa import _sigreg

OUT = Path(__file__).parent / "diagonal.jsonl"
LAM = 0.05

if __name__ == "__main__":
    torch.set_num_threads(1)
    shift, mode = float(sys.argv[1]), sys.argv[2]
    rows = OUT.read_text().splitlines() if OUT.exists() else []
    done = {(r["a"], r["mode"], r["seed"]) for r in map(json.loads, rows)}
    for seed in range(5):
        if (shift, mode, seed) in done:
            continue
        torch.manual_seed(seed)
        (x, y), u = data(seed, shift, 7000)
        f, g = mlp(5, 2), mlp(5, 2)
        a = torch.ones(2, 2, requires_grad=mode == "diagonal")
        opt = torch.optim.Adam([*f.parameters(), *g.parameters(), a], lr=3e-3)

        def objective(rows: slice | Tensor, step: int) -> Tensor:
            """Symmetric prediction error plus SIGReg on each view."""
            p, q = f(x[rows]), g(y[rows])
            error = ((a[0] * p - q) ** 2 + (a[1] * q - p) ** 2).mean() / 4
            penalty = _sigreg(p, step, 256, 17, 5.0) + _sigreg(q, step, 256, 17, 5.0)
            return (1 - LAM) * error + LAM * penalty / 2

        best, since, state = np.inf, 0, None
        for step in range(6000):
            opt.zero_grad()
            objective(torch.randperm(4000)[:512], step).backward()
            opt.step()
            if step % 10 == 0:
                with torch.no_grad():
                    value = objective(slice(4000, 5000), 0).item()
                if value < best - 1e-4:
                    best, since = value, 0
                    state = copy.deepcopy(f.state_dict())
                else:
                    since += 1
                if since == 100:
                    break
        f.load_state_dict(state)
        with torch.no_grad():
            p = f(x[5000:]).numpy()
        match = np.abs(np.corrcoef(p.T, u[5000:].T)[:2, 2:])
        # The coordinates have no order, so take the better assignment.
        if match[0, 0] + match[1, 1] < match[0, 1] + match[1, 0]:
            match = match[::-1]
        with OUT.open("a") as handle:
            row = {"a": shift, "mode": mode, "seed": seed, "match": match.tolist()}
            handle.write(json.dumps(row) + "\n")
