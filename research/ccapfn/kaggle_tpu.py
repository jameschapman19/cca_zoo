"""Kaggle script: the depth ablation, a 12-layer CCAPFN on two views on a TPU.

Fetches the code at a pinned commit, checks it is on the TPU VM image, finds
the one checkpoint among the attached inputs, grows its 6 layers to 12 (the
new layers start as the identity), and trains on every TPU chip, as one SPMD
program, for a fixed time budget. Views, buckets, time and code match the
6-layer GPU run ccapfn-mv2; half the cells per chip leave room for the depth.
It first prints what the container shows of the TPU. Script kernels pushed
through the API landed on the CPU image, so this is pushed as a one-cell
notebook.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "813a8d171543afc27dd1c96b612218a84fad3ce2"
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
        "2",
        "--layers",
        "12",
        "--rows",
        "32,64,128,256",
        "--widths",
        "4,8,16,32",
        "--cells",
        "100000",
        "--minutes",
        "480",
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
