"""The four-component test of extras.py, with projection deflation."""

from __future__ import annotations

import json

import numpy as np
import torch
from ace import heldout_corr
from ace_projection import ProjectionACECCA
from extras import OUT, emit, four_gaussian, four_nonlinear

if __name__ == "__main__":
    torch.set_num_threads(4)
    done = {
        (row["design"], row["seed"])
        for row in map(json.loads, OUT.read_text().splitlines())
        if row.get("method") == "ACECCA-projection"
    }
    for seed in range(5):
        for name, design in [
            ("gaussian", four_gaussian),
            ("nonlinear", four_nonlinear),
        ]:
            if (name, seed) in done:
                continue
            views, truth = design(np.random.default_rng(seed), 3000)
            train, test = [v[:1000] for v in views], [v[1000:] for v in views]
            model = ProjectionACECCA(4, random_state=seed).fit(train)
            first, second = model.transform(test)
            k = first.shape[1]
            corr = heldout_corr(first, second).tolist() + [0.0] * (4 - k)
            match = np.abs(np.corrcoef(first.T, truth[1000:].T)[:k, k:])
            emit(check="four", design=name, seed=seed, method="ACECCA-projection",
                 corr=corr, match=match.tolist())  # fmt: skip
