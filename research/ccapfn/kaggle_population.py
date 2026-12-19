"""Kaggle script: the population head against the anchored head, on a free CPU session.

The population head (joint.py) is the anchored head with any number of atoms,
drawn as random slots, each atom's covariance cut to a diagonal (rank 0) or a
diagonal plus a few directions. Each arm starts from v0's K = 1 checkpoint and
takes the anchored all-kinds run's exact recipe and task stream (seed 0, 8000
cells, the same 2,893 updates), so the arms differ from it in the head alone.
It then scores the arm, and in the first arm the anchored checkpoint too, on
fresh synthetic tasks against their exact densities and the copula, with the
atom count changed at inference as well.

``RUN`` picks the arm; each is pushed as its own Kaggle script with this line set.
"""

import subprocess
import sys
import urllib.request

RUN = "m64"
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "evaluate_joint.py", "realistic.py",
)  # fmt: skip
ARMS = {  # atoms, rank, the atom counts also scored, whether to score the anchored head
    "m64": ("64", "0", (16, 256), True),
    "m64r2": ("64", "2", (256,), False),
    "m256": ("256", "0", (64,), False),
}
atoms, rank, others, anchored = ARMS[RUN]
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/joint_v0_gpu/joint_k1.pt", "start.pt")
subprocess.run(
    [
        sys.executable, "train_joint.py", "--device", "cpu", "--warm-joint",
        "start.pt", "--head", "population", "--components", atoms, "--rank", rank,
        "--cells", "8000", "--steps", "2893", "--minutes", "600", "--seed", "0",
        "--log-every", "50", "--validate-every", "400", "--save-every", "400",
        "--checks", "16", "--out", "run",
    ],
    check=True,
)  # fmt: skip
models = [f"--model=population{atoms}r{rank}=run/joint.pt"]
models += [f"--model=as{n}=run/joint.pt+atoms{n}" for n in others]
if anchored:
    urllib.request.urlretrieve(
        f"{BASE}/results/anchored_cpu_allkinds/joint.pt", "anchored.pt"
    )
    models.append("--model=anchored=anchored.pt")
subprocess.run(
    [
        sys.executable, "evaluate_joint.py", *models, "--tasks", "64",
        "--kinds", "linear,monotone,flow", "--out", "eval",
    ],
    check=True,
)  # fmt: skip
