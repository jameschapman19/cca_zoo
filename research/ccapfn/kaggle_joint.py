"""Kaggle notebook: version 0 of the joint head on a TPU, with K = 1 and K = 4.

Fetches the code and the 12-layer CCAPFN checkpoint at a pinned commit, checks
it is on the TPU VM image, then trains two joint heads in turn on the
checkpoint's body, one Gaussian (K = 1) and a mixture of four (K = 4), each for
a fixed time on every chip. Validation logs each model's excess nats per cell
over the exact density, and its lead on a cross-validated Gaussian copula, by
kind and context size. Outputs land in run_k1 and run_k4.
"""

import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "5c4ddb146321d59d7541f07969055daa5cbe774f"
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
for components in ("1", "4"):
    subprocess.run(
        [
            sys.executable,
            "train_joint.py",
            "--tpu",
            "--warm-from",
            "ccapfn.pt",
            "--components",
            components,
            "--cells",
            "100000",
            "--minutes",
            MINUTES,
            "--validate-every",
            "250",
            "--out",
            f"run_k{components}",
        ],
        check=True,
        env={**os.environ, "PJRT_DEVICE": "TPU"},
    )
