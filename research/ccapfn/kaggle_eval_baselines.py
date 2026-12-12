"""Kaggle script: score the strong baselines on one shard of the real tables.

Chained TabPFN v2 costs one TabPFN fit and prediction per column of every task,
about a second each on CPU, so the suite is split into SHARDS free Kaggle CPU
sessions, each pushed with its own SHARD and BASELINES. Each scores the copula,
the chosen baselines and, with ANCHORED, the ten-hour anchored head on the same
tasks, keeping every task's score so later runs can be paired with them, and
writes ``eval_baselines/evaluation.json``. With DISCRETE, the tables keep their
discrete columns and every scorer scores lattice columns as level
probabilities (evaluate_real --discrete); the copula is left out, and the
reference model is the causal-prior head instead.
"""

import subprocess
import sys
import urllib.request

SHARD, SHARDS = 0, 3
DISCRETE = False
BASELINES = ("tabpfn",) if DISCRETE else ("mixture", "tabpfn")
ANCHORED = True
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "density_baselines.py", "evaluate_joint.py",
    "evaluate_real.py",
)  # fmt: skip
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.3.0"], check=True
)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
command = [
    sys.executable, "evaluate_real.py", "--shard", f"{SHARD}/{SHARDS}",
    "--tasks", "16", "--chunk", "16", "--held-out", "64", "--out", "eval_baselines",
    *(["--discrete"] if DISCRETE else []),
]  # fmt: skip
for baseline in BASELINES:
    command += ["--baseline", baseline]
if ANCHORED and DISCRETE:
    urllib.request.urlretrieve(f"{BASE}/results/causal_cpu_10h/causal.pt", "causal.pt")
    command.insert(2, "--model=causal=causal.pt")  # first: the reference
elif ANCHORED:
    urllib.request.urlretrieve(
        f"{BASE}/results/kaggle_cpu_10h/anchored.pt", "anchored10h.pt"
    )
    command.append("--model=anchored10h=anchored10h.pt")
subprocess.run(command, check=True)
