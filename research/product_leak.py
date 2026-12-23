"""Spline against projection deflation where a product outranks the third source."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import stress
from ace_projection import ProjectionACECCA

from cca_zoo.tabular import ACECCA

OUT = Path(__file__).parent / "product_leak.jsonl"

for seed in range(5):
    train, test, targets = stress.data(stress.job("spiral3", 1000, seed, "ace"))
    u1, u2, u3 = targets.T
    for name, model in [("spline", ACECCA), ("projection", ProjectionACECCA)]:
        p, _ = model(n_components=3, random_state=seed).fit(train).transform(test)
        third = p[:, 2] if p.shape[1] == 3 else None
        row = {"seed": seed, "method": name, "found": p.shape[1]}
        if third is not None:
            row["u3"] = float(abs(np.corrcoef(third, u3)[0, 1]))
            row["product"] = float(abs(np.corrcoef(third, u1 * u2)[0, 1]))
        print(row, flush=True)
        with OUT.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
