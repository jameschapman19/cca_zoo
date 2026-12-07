"""Kaggle script: continue training the CCAPFN from a checkpoint on every GPU.

Fetches the code at a pinned commit, finds the one checkpoint among the attached
inputs (a CCAPFN run's, or run 4's), and trains two-view tasks for a fixed time
budget under torchrun, one process per GPU, in half precision and compiled.
The score loss starts at EY, without the warm-up, as the checkpoint already
makes scores.
"""

import glob
import subprocess
import sys
import urllib.request

import torch

COMMIT = "813a8d171543afc27dd1c96b612218a84fad3ce2"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
for name in ("prior.py", "model.py", "train.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
(checkpoint,) = glob.glob("/kaggle/input/**/ccapfn.pt", recursive=True)
gpus = torch.cuda.device_count()
print(f"{gpus} GPU(s):", [torch.cuda.get_device_name(i) for i in range(gpus)])
subprocess.run(
    [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={gpus}",
        "train.py",
        "--views",
        "2",
        "--minutes",
        "480",
        "--score-warmup",
        "0",
        "--amp",
        "--compile",
        "--warm-from",
        checkpoint,
        "--out",
        "run",
    ],
    check=True,
)
