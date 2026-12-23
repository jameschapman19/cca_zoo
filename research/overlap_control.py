"""Can a correlation objective learn the second association at all?

overlap.py with the first pair's correlation set to zero, so plain EY has only
``u2`` to find.
"""

from __future__ import annotations

import numpy as np
import overlap
import torch
from hscore import canonical, train

overlap.RHO = np.array([0.0, 0.5])
torch.set_num_threads(4)
for a in (1.0, 2.0):
    for seed in range(5):
        torch.manual_seed(seed)
        (x, y), u = overlap.data(seed, a, 7000)
        f, g = train(x, y, "0")
        with torch.no_grad():
            p, q = f(x).numpy(), g(y).numpy()
        mf, _, Wf, _ = canonical(p[:4000], q[:4000])
        first = (p[5000:] - mf) @ Wf[:, 0]
        match = abs(np.corrcoef(first, u[5000:, 1])[0, 1])
        print(f"a {a} seed {seed}: |corr| with u2 {match:.2f}", flush=True)
