"""Kaggle script: the missing-pattern benchmark on one shard of the real tables.

Refitting chained TabPFN costs one fit per missing cell per held-out row, about
a second each on CPU, so the suite is split into SHARDS free Kaggle CPU
sessions, each pushed with its own SHARD. Each scores the copula, the ten-hour
anchored head, the TabPFN copula and kernel densities and both chained TabPFN
scorers on the same tasks, keeping every task's score so later models can be
paired with them, and writes ``eval_missing/evaluation.json``.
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
    "tabjoint.py", "copula.py", "density_baselines.py", "evaluate_joint.py",
    "evaluate_real.py", "evaluate_missing.py",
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
    sys.executable, "evaluate_missing.py", "--shard", f"{SHARD}/{SHARDS}",
    "--model=anchored10h=anchored10h.pt", "--out", "eval_missing",
]  # fmt: skip
for baseline in ("tabpfn_copula", "tabpfn_kernel", "tabpfn_nan", "tabpfn_refit"):
    command += ["--baseline", baseline]
subprocess.run(command, check=True)
