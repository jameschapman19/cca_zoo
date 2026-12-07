"""Kaggle script: train the multiview CCAPFN on 2 to 4 views on a TPU.

Fetches the code at a pinned commit, installs PyTorch/XLA if the image lacks
it, finds run 4's checkpoint among the attached inputs, and trains on every
TPU core for a fixed time budget.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "808c30c19af31988a639478c6bc7649f6f48e6c1"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
for name in ("prior.py", "model.py", "train.py", "train_tpu.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
if importlib.util.find_spec("torch_xla") is None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch==2.9.0",
            "torch_xla==2.9.0",
            # the [tpu] extra pins libtpu 0.0.21, which has no build for this
            # Python; 0.0.21.1 is its patch release
            "libtpu==0.0.21.1",
            "-f",
            "https://storage.googleapis.com/libtpu-wheels/index.html",
            "-f",
            "https://storage.googleapis.com/libtpu-releases/index.html",
        ],
        check=True,
    )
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
        "--warm-from",
        checkpoint,
        "--out",
        "run",
    ],
    check=True,
    env={**os.environ, "PJRT_DEVICE": "TPU"},
)
