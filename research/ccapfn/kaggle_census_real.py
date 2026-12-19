"""Kaggle script: can TabCensus's atom family represent real tables?

On every OpenML-CTR23 table's continuous columns, 8 and 16 at a time, EM fits
mixtures of M diagonal atoms (the census family) and of full atoms to up to
16,000 rows and scores held-out rows, as the gain per cell over the Gaussian
copula (atoms.py real). No network is involved: this is the family's ceiling
with plenty of data. Design and criteria in TABCENSUS.md.
"""

import os
import subprocess
import sys
import urllib.request

COMMIT = "pinned at push"
SHARD = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "density_baselines.py", "evaluate_joint.py",
    "evaluate_real.py", "atoms.py",
)  # fmt: skip
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)

env = {**os.environ, "OMP_NUM_THREADS": "4"}
subprocess.run(
    [sys.executable, "atoms.py", "real", "--cache", "openml", "--rows", "16000",
     "--tasks", "2", "--atoms", "1,16,64,256,1024", "--shard", SHARD, "--out", "."],
    env=env, check=True,
)  # fmt: skip
