"""Kaggle script: score the strong baselines on one shard of the real tables.

Chained TabPFN v2 costs one TabPFN fit and prediction per column of every task,
about a second each on CPU, so the suite is split into SHARDS free Kaggle CPU
sessions, each pushed with its own SHARD. Each scores the ten-hour anchored head,
the copula, the BIC Gaussian mixture and TabPFN on the same tasks, keeping every
task's score so later checkpoints can be paired with them, and writes
``eval_baselines/evaluation.json``.
"""

import subprocess
import sys
import urllib.request

SHARD, SHARDS = 0, 3
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "copula.py", "density_baselines.py", "evaluate_joint.py", "evaluate_real.py",
)  # fmt: skip
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.3.0"], check=True
)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(
    f"{BASE}/results/kaggle_cpu_10h/anchored.pt", "anchored10h.pt"
)
command = [
    sys.executable, "evaluate_real.py", "--model=anchored10h=anchored10h.pt",
    "--baseline", "mixture", "--baseline", "tabpfn", "--shard", f"{SHARD}/{SHARDS}",
    "--tasks", "16", "--chunk", "16", "--held-out", "64", "--out", "eval_baselines",
]  # fmt: skip
subprocess.run(command, check=True)
