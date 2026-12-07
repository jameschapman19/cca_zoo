"""Kaggle script: train the multiview CCAPFN on 2 to 4 views on a TPU.

Fetches the code at a pinned commit, checks it is on the TPU VM image, finds
the one checkpoint among the attached inputs, and trains on every TPU chip, as
one SPMD program, for a fixed time budget. It first prints what the container
shows of the TPU. Script kernels pushed through the API landed on the CPU
image, so this is pushed as a one-cell notebook.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "6b88e35123ade9b202e8e325df2abee2fba9803b"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
for name in ("prior.py", "model.py", "train.py", "train_tpu.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
print({k: v for k, v in os.environ.items() if "TPU" in k or "XLA" in k}, flush=True)
print(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*"), flush=True)
# Kaggle's TPU VM image ships PyTorch/XLA. Without it this is the CPU image,
# where libtpu stalls for hours on instance metadata instead of failing.
if importlib.util.find_spec("torch_xla") is None:
    raise RuntimeError("no PyTorch/XLA, so this session is not on the TPU VM image")
subprocess.run(
    [
        sys.executable,
        "-c",
        "import torch, torch_xla; print(torch.__version__, torch_xla.__version__)",
    ],
    check=True,
)
(checkpoint,) = glob.glob("/kaggle/input/**/ccapfn.pt", recursive=True)
subprocess.run(
    [
        sys.executable,
        "train_tpu.py",
        "--views",
        "2,3,4",
        "--rows",
        "64,256",
        "--widths",
        "8,32",
        "--minutes",
        "400",
        "--score-warmup",
        "0",
        "--warm-from",
        checkpoint,
        "--out",
        "run",
    ],
    check=True,
    env={**os.environ, "PJRT_DEVICE": "TPU"},
)
