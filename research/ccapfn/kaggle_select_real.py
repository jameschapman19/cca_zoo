"""Kaggle script: the real-table benchmark with the bandwidth selector built in.

The headroom test (results/headroom) chose each column's bandwidth from the
context's leave-one-out likelihood inside a separate harness. The kernel head
now does this itself at fit time (``path+select``). This scores the realistic
run's control TabJoint with and without it on one shard of the real tables,
continuous and then with discrete columns kept, with the tasks of
results/shape_cpu, for pairing with chained TabPFN in results/real_baselines
and results/discrete.
"""

import subprocess
import sys
import time
import urllib.request

COMMIT = "pinned at push"
SHARD = "pinned at push"  # i/n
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
TASKS = 8
DEADLINE = time.time() + 60 * 690

pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "tabpfn==10.3.0", "psutil", "einops"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/{CONTROL}", "control.pt")
models = ["--model=control=control.pt", "--model=select=control.pt+select"]
shared = ["--device", "cpu", "--tasks", str(TASKS), "--chunk", "8", "--held-out", "64"]
for stage in ("real", "discrete"):
    left = DEADLINE - time.time()
    if left < 60 * 30:
        print("no time left for", stage, flush=True)
        break
    flags = ["--discrete"] if stage == "discrete" else []
    subprocess.run(
        [sys.executable, "evaluate_real.py", *models, *shared, *flags,
         "--shard", SHARD, "--out", f"eval_{stage}"],
        check=True, timeout=left - 60 * 5,
    )  # fmt: skip
