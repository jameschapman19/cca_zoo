"""Does a projector make EY fill a two-number bottleneck with new information?

Encoders give ``h`` in R^2. EY acts on ``h`` itself, on ``z = P(h)`` with a wide
projector, or nested: ``P1(h1)`` plus ``P2(h1, h2)`` with ``h1`` detached.

Predicted before running: without a projector ``h`` misses u2 (it spends the
second number on the square of u1). With one, ``h`` carries both u1 and u2,
mixed. Nested, ``h1`` is u1 and the part of ``h2`` new to it is u2.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hscore import loss
from nested import mlp
from overlap import data
from sklearn.neighbors import KNeighborsRegressor
from torch import Tensor, nn

OUT = Path(__file__).parent / "projector.jsonl"


def projector(width: int) -> nn.Module:
    """A wide head from the bottleneck to the space the loss sees."""
    return nn.Sequential(
        nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 64),
    )  # fmt: skip


def predict(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
    """A nearest-neighbour estimate of ``E[y | x]`` at ``new``."""
    return KNeighborsRegressor(50).fit(x, y).predict(new)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = float(sys.argv[1])
    rows = OUT.read_text().splitlines() if OUT.exists() else []
    done = {(r["a"], r["seed"], r["mode"]) for r in map(json.loads, rows)}
    for seed in range(5):
        for mode in ("none", "projector", "nested"):
            if (a, seed, mode) in done:
                continue
            torch.manual_seed(seed)
            (x, y), u = data(seed, a, 7000)
            f, g = mlp(5, 2), mlp(5, 2)
            widths = {"none": [], "projector": [2], "nested": [1, 2]}[mode]
            heads = nn.ModuleList(
                [nn.ModuleList([projector(w), projector(w)]) for w in widths]
            )

            def objective(rows: slice | Tensor) -> Tensor:
                """The loss of the chosen mode on some rows."""
                p, q = f(x[rows]), g(y[rows])
                if mode == "none":
                    return loss(p, q)
                if mode == "projector":
                    return loss(heads[0][0](p), heads[0][1](q))
                seen = [torch.cat([v[:, :1].detach(), v[:, 1:]], 1) for v in (p, q)]
                return loss(heads[0][0](p[:, :1]), heads[0][1](q[:, :1])) + loss(
                    heads[1][0](seen[0]), heads[1][1](seen[1])
                )

            params = [*f.parameters(), *g.parameters(), *heads.parameters()]
            opt = torch.optim.Adam(params, lr=1e-3)
            best, since, state = np.inf, 0, None
            for step in range(8000):
                opt.zero_grad()
                objective(torch.randperm(4000)[:512]).backward()
                opt.step()
                if step % 10 == 0:
                    with torch.no_grad():
                        value = objective(slice(4000, 5000)).item()
                    if value < best - 1e-3:
                        best, since = value, 0
                        state = copy.deepcopy(f.state_dict())
                    else:
                        since += 1
                    if since == 100:
                        break
            f.load_state_dict(state)
            with torch.no_grad():
                h = f(x).numpy()
            h = (h - h[:4000].mean(0)) / h[:4000].std(0)
            train, test = slice(0, 4000), slice(5000, 7000)
            # What h as a whole says about each source.
            carried = predict(h[train], u[train], h[test])
            first = h[:, :1]
            alone = predict(first[train], u[train], first[test])
            new = h[:, 1] - predict(first[train], h[train, 1], first)
            corr = lambda p, q: float(abs(np.corrcoef(p, q)[0, 1]))  # noqa: E731
            row = {
                "a": a, "seed": seed, "mode": mode,
                "u1": corr(carried[:, 0], u[test, 0]),
                "u2": corr(carried[:, 1], u[test, 1]),
                "h1_u1": corr(alone[:, 0], u[test, 0]),
                "h1_u2": corr(alone[:, 1], u[test, 1]),
                "new_u2": corr(new[test], u[test, 1]),
            }  # fmt: skip
            with OUT.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
