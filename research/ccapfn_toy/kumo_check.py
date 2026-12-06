"""Can Kumo's in-context regression give CCA-level scores on the toy's 8+8 linear tasks?

Same prior as the toy CCAPFN. For each task: ConditionalExpectationCCA with
Kumo as the regressor, the same with ordinary least squares, and plain CCA,
all fitted on the context rows and scored on 256 new rows.

Run from this directory: python kumo_check.py 24 results/kumo_check/kumo_check.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ccapfn_toy import sample_tasks
from sklearn.linear_model import LinearRegression

from cca_zoo._base import BaseModel
from cca_zoo.linear import CCA
from cca_zoo.nonparametric import ConditionalExpectationCCA, KumoSmoother

TASKS = int(sys.argv[1])
OUT = sys.argv[2]


def held_out(model: BaseModel, x: np.ndarray, y: np.ndarray, n: int) -> float:
    """Absolute component-1 correlation on rows after the first ``n``."""
    model.fit([x[:n], y[:n]])
    a, b = model.transform([x[n:], y[n:]])
    return float(abs(np.corrcoef(a[:, 0], b[:, 0])[0, 1]))


g = torch.Generator().manual_seed(31)
results = {}
for n in (64, 256):
    x, y, rho = sample_tasks(4 * TASKS, n + 256, 8, 8, g)
    keep = torch.nonzero(rho[:, 0] > 0.3)[:TASKS, 0]
    rows = []
    for i in keep.tolist():
        xi, yi = x[i].double().numpy(), y[i].double().numpy()
        start = time.time()
        row = {
            "rho1": float(rho[i, 0]),
            "kumo": held_out(
                ConditionalExpectationCCA(
                    regressor=KumoSmoother(), smoothed_view=0, shrinkage=0
                ),
                xi,
                yi,
                n,
            ),
            "kumo_seconds": time.time() - start,
            "ols": held_out(
                ConditionalExpectationCCA(
                    regressor=LinearRegression(), smoothed_view=0, shrinkage=0
                ),
                xi,
                yi,
                n,
            ),
            "cca": held_out(CCA(), xi, yi, n),
        }
        rows.append(row)
        print(n, json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
    results[n] = rows
    means = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    print("MEAN", n, json.dumps(means), flush=True)
Path(OUT).write_text(json.dumps(results))
