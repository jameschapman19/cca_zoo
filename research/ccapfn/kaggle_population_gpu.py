"""Kaggle script: every population-head question in one GPU session.

On the session's two T4s, three arms train with the anchored all-kinds run's
recipe and task stream (v0's K = 1 checkpoint, seed 0, 8000 cells, 2,893
updates), so they differ from it in the head alone: 64 product atoms and 256
product atoms at once, then 64 rank-2 atoms. Meanwhile the CPU runs the
capacity test (atoms.py), the atom families fitted by EM to large samples.
Then evaluate_joint.py scores every arm, the anchored checkpoint and the
64-atom arm at other atom counts on fresh synthetic tasks against their exact
densities and the copula, while drift.py measures the martingale drift of the
two product arms and the anchored head.
"""

import os
import subprocess
import sys
import urllib.request

COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "evaluate_joint.py", "realistic.py", "atoms.py", "drift.py",
)  # fmt: skip
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/joint_v0_gpu/joint_k1.pt", "start.pt")
urllib.request.urlretrieve(
    f"{BASE}/results/anchored_cpu_allkinds/joint.pt", "anchored.pt"
)


def run(args: list[str], log: str, threads: int = 1) -> subprocess.Popen:
    """A background process writing to ``log``."""
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    return subprocess.Popen(
        [sys.executable, *args], stdout=open(log, "w"), stderr=subprocess.STDOUT,
        env=env,
    )  # fmt: skip


def train(arm: str, atoms: int, rank: int, gpu: int) -> subprocess.Popen:
    """One arm on one GPU."""
    os.makedirs(arm, exist_ok=True)
    return run(
        [
            "train_joint.py", "--device", f"cuda:{gpu}", "--warm-joint", "start.pt",
            "--head", "population", "--components", str(atoms), "--rank", str(rank),
            "--cells", "8000", "--steps", "2893", "--minutes", "600", "--seed", "0",
            "--log-every", "50", "--validate-every", "400", "--save-every", "400",
            "--checks", "16", "--out", arm,
        ],
        f"{arm}/stdout.txt",
    )  # fmt: skip


capacity = run(
    ["atoms.py", "capacity", "--rows", "16000", "--tasks", "2", "--atoms",
     "1,4,16,64,256", "--out", "atoms"],
    "capacity.txt", threads=2,
)  # fmt: skip
m64, m256 = train("m64", 64, 0, 0), train("m256", 256, 0, 1)
assert m64.wait() == 0, "m64 failed"
m64r2 = train("m64r2", 64, 2, 0)
assert m256.wait() == 0, "m256 failed"
drift = run(
    ["drift.py", "--model=m64=m64/joint.pt", "--model=m256=m256/joint.pt",
     "--model=anchored=anchored.pt", "--tasks", "16", "--device", "cuda:1",
     "--out", "drift.json"],
    "drift.txt",
)  # fmt: skip
assert m64r2.wait() == 0, "m64r2 failed"
evaluate = run(
    ["evaluate_joint.py", "--model=m64=m64/joint.pt", "--model=m256=m256/joint.pt",
     "--model=m64r2=m64r2/joint.pt", "--model=m64_as16=m64/joint.pt+atoms16",
     "--model=m64_as256=m64/joint.pt+atoms256", "--model=anchored=anchored.pt",
     "--tasks", "64", "--kinds", "linear,monotone,flow", "--device", "cuda:0",
     "--out", "eval"],
    "eval.txt",
)  # fmt: skip
for name, process in (("eval", evaluate), ("drift", drift), ("capacity", capacity)):
    assert process.wait() == 0, f"{name} failed"
