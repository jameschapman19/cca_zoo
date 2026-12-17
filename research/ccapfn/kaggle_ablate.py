"""Kaggle script: knock out the trained kernel head's components one at a time.

Runs ablate.py with the realistic run's control TabJoint on every real table,
continuous or with discrete columns kept (STAGE), on the headroom test's tasks.
"""

import subprocess
import sys
import urllib.request

COMMIT = "pinned at push"
STAGE = "pinned at push"  # "real" or "discrete"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "density_baselines.py", "evaluate_joint.py", "evaluate_real.py",
    "realistic.py", "headroom.py", "ablate.py",
)  # fmt: skip
CONTROL = "results/tabjoint_realistic/control/joint.pt"

pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "tabpfn==10.3.0", "psutil", "einops"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/{CONTROL}", "control.pt")
flags = ["--discrete"] if STAGE == "discrete" else []
subprocess.run(
    [sys.executable, "ablate.py", "control.pt", f"{STAGE}.json", "--threads", "4",
     *flags],
    check=True,
)  # fmt: skip
