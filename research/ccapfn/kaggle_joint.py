"""Kaggle notebook: a long TPU run of the row-anchored joint head.

Fetches the code and the anchored K = 4 checkpoint from its CPU run at a pinned
commit, checks it is on the TPU VM image, then trains the whole model on every
chip and every kind of task for a fixed time. Validation logs the excess nats
per cell over the exact density, and the lead on a cross-validated Gaussian
copula, by kind and context size. Outputs land in run_anchored.
"""

import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "84c81327de08f90a63424cd26c1539164c049c83"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = ("prior.py", "model.py", "joint.py", "copula.py", "baselines.py", "train.py")
for name in (*CODE, "train_joint.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/anchored_cpu_allkinds/joint.pt", "joint.pt")
# Kaggle's TPU VM image ships PyTorch/XLA. Without it this is the CPU image,
# where libtpu stalls for hours on instance metadata instead of failing.
if importlib.util.find_spec("torch_xla") is None:
    raise RuntimeError("no PyTorch/XLA, so this session is not on the TPU VM image")
# A TPU session runs for at most 9 hours; leave room for setup and compiling.
MINUTES = "480"
subprocess.run(
    [
        sys.executable,
        "train_joint.py",
        "--tpu",
        "--warm-joint",
        "joint.pt",
        "--head",
        "anchored",
        "--components",
        "4",
        # A quarter of the budget that fills a chip, for more updates per minute.
        "--cells",
        "25000",
        "--minutes",
        MINUTES,
        "--validate-every",
        "1000",
        "--out",
        "run_anchored",
    ],
    check=True,
    env={**os.environ, "PJRT_DEVICE": "TPU"},
)
