"""Kaggle script: TabCensus test 5, tilted clusters, in one GPU session.

Three arms, each the anchored all-kinds run's recipe and task stream (v0's
K = 1 checkpoint, seed 0, 8000 cells, 2,893 updates), differing in the head
alone: 64 diagonal clusters with five EM rounds instead of three (the fix
TABCENSUS.md's rules prescribed), and 16 and 64 tilted clusters, each a
full-covariance Gaussian fitted by EM with missing data. Then
evaluate_joint.py scores them, test 1's census64 and the anchored head on
fresh synthetic tasks against their exact densities and the copula;
drift.py measures their martingale drift; and evaluate_real.py scores them
on the real OpenML-CTR23 tables. Design and pre-registered criteria in
TABCENSUS.md, test 5.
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
    "tabjoint.py", "copula.py", "baselines.py", "density_baselines.py",
    "train.py", "train_joint.py", "evaluate_joint.py", "evaluate_real.py",
    "realistic.py", "drift.py",
)  # fmt: skip
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/joint_v0_gpu/joint_k1.pt", "start.pt")
urllib.request.urlretrieve(
    f"{BASE}/results/anchored_cpu_allkinds/joint.pt", "anchored.pt"
)
urllib.request.urlretrieve(f"{BASE}/results/census/census64/joint.pt", "census64.pt")


def run(args: list[str], log: str, threads: int = 2) -> subprocess.Popen:
    """A background process writing to ``log``."""
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    return subprocess.Popen(
        [sys.executable, *args], stdout=open(log, "w"), stderr=subprocess.STDOUT,
        env=env,
    )  # fmt: skip


def train(arm: str, head: str, atoms: int, gpu: int, *extra: str) -> subprocess.Popen:
    """One arm on one GPU."""
    os.makedirs(arm, exist_ok=True)
    return run(
        [
            "train_joint.py", "--device", f"cuda:{gpu}", "--warm-joint", "start.pt",
            "--head", head, "--components", str(atoms),
            "--cells", "8000", "--steps", "2893", "--minutes", "600", "--seed", "0",
            "--log-every", "50", "--validate-every", "400", "--save-every", "400",
            "--checks", "16", "--out", arm, *extra,
        ],
        f"{arm}/stdout.txt",
    )  # fmt: skip


ARMS = ("tilted64", "tilted16", "rounds5")
t64, t16 = train("tilted64", "tilted", 64, 0), train("tilted16", "tilted", 16, 1)
assert t16.wait() == 0, "tilted16 failed"
r5 = train("rounds5", "census", 64, 1, "--em-steps", "4")
assert t64.wait() == 0, "tilted64 failed"
assert r5.wait() == 0, "rounds5 failed"
models = [f"--model={arm}={arm}/joint.pt" for arm in ARMS]
evaluate = run(
    ["evaluate_joint.py", *models, "--model=census64=census64.pt",
     "--model=anchored=anchored.pt",
     "--tasks", "64", "--kinds", "linear,monotone,flow", "--device", "cuda:0",
     "--out", "eval"],
    "eval.txt",
)  # fmt: skip
drift = run(
    ["drift.py", *models, "--model=anchored=anchored.pt", "--tasks", "16",
     "--device", "cuda:1", "--out", "drift.json"],
    "drift.txt",
)  # fmt: skip
for name, process in (("eval", evaluate), ("drift", drift)):
    assert process.wait() == 0, f"{name} failed"
real = run(
    ["evaluate_real.py", *models, "--model=census64=census64.pt",
     "--model=anchored=anchored.pt", "--tasks", "32", "--cache", "openml",
     "--device", "cuda:0", "--out", "real"],
    "real.txt", threads=4,
)  # fmt: skip
assert real.wait() == 0, "real failed"
