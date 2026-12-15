"""Score TabJoint, the causal head and chained TabPFN on TabICL prior tables."""
import json
import sys
from pathlib import Path

import density_baselines
import evaluate_real
import numpy as np
import torch
from evaluate_joint import load

tables_path, out, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
evaluate_real.ROWS = (64, 256)
torch.set_num_threads(1)
found = np.load(tables_path)
tables = {k: found[k] for k in sorted(found)[first:last]}
models = {
    "tabjoint": load(Path("results/tabjoint_gpu/tuned/joint.pt")),
    "causal": load(Path("results/causal_cpu_10h/causal.pt")),
}
result = evaluate_real.evaluate(
    models, tables, 8, 8, evaluate_real.HELD_OUT, {"tabpfn": density_baselines.tabpfn}
)
Path(out).write_text(json.dumps(result))
