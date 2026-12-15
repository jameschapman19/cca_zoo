"""Draw whole regression tables from TabICL's prior and save them as one .npz."""
import sys
import time

import numpy as np
import torch
from tabicl.prior import PriorDataset

out, count = sys.argv[1], int(sys.argv[2])
torch.manual_seed(0)
np.random.seed(0)
prior = PriorDataset(
    regression=True, batch_size=8, batch_size_per_gp=1, min_features=3, max_features=15,
    max_seq_len=1025, min_seq_len=1024, prior_type="mix_scm", n_jobs=1,
)
tables = {}
began = time.time()
while len(tables) < count:
    X, y, d, seq, _ = prior.get_batch()
    for i in range(len(d)):
        x = torch.cat([X[i, :, : int(d[i])], y[i, :, None]], 1).double().numpy()
        x = x[:, x.std(0) > 1e-8]
        if x.shape[1] >= 4:
            tables[f"tabicl_{len(tables):03d}"] = (x - x.mean(0)) / x.std(0)
print(len(tables), "tables in", round(time.time() - began, 1), "s;",
      "widths", sorted(v.shape[1] for v in tables.values()))
distinct = [np.mean([len(np.unique(c)) / len(c) for c in v.T]) for v in tables.values()]
print("median distinct-value share per column", round(float(np.median(distinct)), 3))
np.savez(out, **dict(list(tables.items())[:count]))
