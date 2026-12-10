"""Kaggle notebook: the row-anchored joint head against one Gaussian, on a TPU.

Fetches the code and the 12-layer CCAPFN checkpoint at a pinned commit, checks
it is on the TPU VM image, then trains two joint heads in turn on the
checkpoint's body, each for a fixed time on every chip and on every kind of
task: the row-anchored mixture of four (K = 4), then the column head with one
Gaussian (K = 1) as its control. Validation logs each model's excess nats per
cell over the exact density, and its lead on a cross-validated Gaussian copula,
by kind and context size. Outputs land in run_anchored and run_k1.
"""

import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "68ee82385fe96e5fa389aa5d047a0dbcfc78d8b8"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = ("prior.py", "model.py", "joint.py", "copula.py", "baselines.py", "train.py")
for name in (*CODE, "train_joint.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/tpu12/ccapfn.pt", "ccapfn.pt")
# Kaggle's TPU VM image ships PyTorch/XLA. Without it this is the CPU image,
# where libtpu stalls for hours on instance metadata instead of failing.
if importlib.util.find_spec("torch_xla") is None:
    raise RuntimeError("no PyTorch/XLA, so this session is not on the TPU VM image")
MINUTES = "85"  # each; the week's TPU quota has about 3.9 hours left
ARMS = {
    "run_anchored": ("--head", "anchored", "--components", "4"),
    "run_k1": ("--head", "columns", "--components", "1"),
}
for out, arm in ARMS.items():
    subprocess.run(
        [
            sys.executable,
            "train_joint.py",
            "--tpu",
            "--warm-from",
            "ccapfn.pt",
            *arm,
            "--cells",
            "100000",
            "--minutes",
            MINUTES,
            "--validate-every",
            "250",
            "--out",
            out,
        ],
        check=True,
        env={**os.environ, "PJRT_DEVICE": "TPU"},
    )
