"""Kaggle script: TabCensus's first test, in one GPU session.

On the session's two T4s, the census head (neural EM) trains with 64 atoms
and with 256 atoms at once, then the amortised-EM population head (64
diagonal atoms, closed-form M-step) as the test of the network's M-step.
Every arm uses the anchored all-kinds run's recipe and task stream (v0's
K = 1 checkpoint, seed 0, 8000 cells, 2,893 updates), so it differs from
that run in the head alone. Meanwhile the CPU runs the capacity test
(atoms.py), the atom family fitted by EM to large synthetic samples. Then
evaluate_joint.py scores every arm and the anchored checkpoint on fresh
synthetic tasks against their exact densities and the copula, and drift.py
measures the martingale drift of the census arms and the anchored head.
Design and pre-registered criteria in TABCENSUS.md.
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


capacity = run(
    ["atoms.py", "capacity", "--rows", "16000", "--tasks", "2", "--atoms",
     "1,4,16,64,256", "--out", "atoms"],
    "capacity.txt", threads=2,
)  # fmt: skip
c64, c256 = train("census64", "census", 64, 0), train("census256", "census", 256, 1)
assert c64.wait() == 0, "census64 failed"
em = train("em64", "population", 64, 0, "--rank", "0")
assert c256.wait() == 0, "census256 failed"
drift = run(
    ["drift.py", "--model=census64=census64/joint.pt",
     "--model=census256=census256/joint.pt",
     "--model=anchored=anchored.pt", "--tasks", "16", "--device", "cuda:1",
     "--out", "drift.json"],
    "drift.txt",
)  # fmt: skip
assert em.wait() == 0, "em64 failed"
evaluate = run(
    ["evaluate_joint.py", "--model=census64=census64/joint.pt",
     "--model=census256=census256/joint.pt", "--model=em64=em64/joint.pt",
     "--model=anchored=anchored.pt",
     "--tasks", "64", "--kinds", "linear,monotone,flow", "--device", "cuda:0",
     "--out", "eval"],
    "eval.txt",
)  # fmt: skip
for name, process in (("eval", evaluate), ("drift", drift), ("capacity", capacity)):
    assert process.wait() == 0, f"{name} failed"
