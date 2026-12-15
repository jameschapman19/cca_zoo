"""Kaggle script: does the head learn a bandwidth per column from the context?

The headroom test (results/headroom) found that a bandwidth per column, tuned on
spare rows of each table, closes most of the gap on the tables we lose worst.
This trains only the head of the realistic run's control TabJoint, every other
weight frozen, with the new per-column bandwidth starting at one, on the
control's task mix for TRAIN_MINUTES on a free CPU session. It then scores the
trained head and the control, alone and with the same tasks, on the real tables
(continuous, then with discrete columns kept, while time is left), for pairing
with chained TabPFN's scores in results/real_baselines and results/discrete.
"""

import subprocess
import sys
import time
import urllib.request

COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "density_baselines.py", "evaluate_joint.py", "evaluate_real.py",
    "realistic.py",
)  # fmt: skip
CONTROL = "results/tabjoint_realistic/control/joint.pt"
TRAIN_MINUTES = 240
TASKS = 8
DEADLINE = time.time() + 60 * 690

pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "tabpfn==10.3.0", "psutil", "einops"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/{CONTROL}", "control.pt")
subprocess.run(
    [
        sys.executable, "train_joint.py", "--device", "cpu", "--body", "tabpfn",
        "--head", "kernel", "--cards", "table", "--tune-tabpfn", "--only-head",
        "--warm-joint", "control.pt", "--rows", "32,64,128,256",
        "--causal", "0.5", "--discrete", "0.25", "--cells", "16000",
        "--head-lr", "3e-4", "--warmup", "100", "--minutes", str(TRAIN_MINUTES),
        "--log-every", "50", "--validate-every", "1500", "--save-every", "500",
        "--keep", "60", "120", "180", "--out", "run",
    ],
    check=True,
)  # fmt: skip
models = ["--model=control=control.pt", "--model=shapes=run/joint.pt"]
shared = ["--device", "cpu", "--tasks", str(TASKS), "--chunk", "8", "--held-out", "64"]
for stage in ("real", "discrete"):
    left = DEADLINE - time.time()
    if left < 60 * 30:
        print("no time left for", stage, flush=True)
        break
    flags = ["--discrete"] if stage == "discrete" else []
    subprocess.run(
        [sys.executable, "evaluate_real.py", *models, *shared, *flags,
         "--out", f"eval_{stage}"],
        check=True, timeout=left - 60 * 5,
    )  # fmt: skip
