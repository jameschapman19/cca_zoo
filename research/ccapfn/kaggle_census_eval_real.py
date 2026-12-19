"""Kaggle script: test 4, score the trained small-body heads on real tables.

The GPU session trains the census heads and plain EM on synthetic tables only.
This scores them, with the anchored head and the Gaussian copula, on the real
OpenML-CTR23 tables at 8 columns and 64-256 context rows, so the decision does
not rest on the prior alone. One CPU session per shard; writes
``evaluation.json``. COMMIT and SHARD are pinned at push.
"""

import os
import subprocess
import sys
import urllib.request

COMMIT = "PINNED_AT_PUSH"
SHARD = "PINNED_AT_PUSH"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "density_baselines.py", "evaluate_joint.py",
    "evaluate_real.py",
)  # fmt: skip
MODELS = {
    "census64": "results/census/census64/joint.pt",
    "census256": "results/census/census256/joint.pt",
    "em64": "results/census/em64/joint.pt",
    "anchored": "results/anchored_cpu_allkinds/joint.pt",
}
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
for label, path in MODELS.items():
    urllib.request.urlretrieve(f"{BASE}/{path}", f"{label}.pt")
command = [
    sys.executable, "evaluate_real.py",
    *(f"--model={label}={label}.pt" for label in MODELS),
    "--shard", SHARD, "--tasks", "32", "--cache", "openml", "--out", ".",
]  # fmt: skip
subprocess.run(command, check=True, env={**os.environ, "OMP_NUM_THREADS": "4"})
