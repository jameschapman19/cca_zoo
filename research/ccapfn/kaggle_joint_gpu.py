"""Kaggle script: a quick version 0 of the joint head on two T4s, K = 1 and K = 4.

Fetches the code and the 12-layer CCAPFN checkpoint at a pinned commit and
trains two joint heads at once on the checkpoint's body, one per GPU: one
Gaussian (K = 1) and a mixture of four (K = 4), in half precision, for a fixed
time that fits the week's last 94 GPU minutes. Each run validates against the
exact densities and a cross-validated copula; logs land in run_k1 and run_k4.
"""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

COMMIT = "814bc3975daefa512afbca340766c601e5384ac7"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = ("prior.py", "model.py", "joint.py", "copula.py", "baselines.py", "train.py")
for name in (*CODE, "train_joint.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/tpu12/ccapfn.pt", "ccapfn.pt")
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(torch.__version__, gpus, flush=True)
assert len(gpus) == 2, gpus
runs = []
for gpu, components in enumerate(("1", "4")):
    out = f"run_k{components}"
    os.makedirs(out, exist_ok=True)
    command = [
        sys.executable, "train_joint.py", "--device", "cuda", "--amp",
        "--warm-from", "ccapfn.pt", "--components", components,
        "--cells", "60000", "--minutes", "68",
        "--log-every", "25", "--validate-every", "200", "--out", out,
    ]  # fmt: skip
    log = open(f"{out}/stdout.txt", "w")  # noqa: SIM115
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    runs.append(
        (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), out)
    )
for process, out in runs:
    process.wait()
    print(out, "exit", process.returncode, flush=True)
    print(Path(out, "stdout.txt").read_text()[-4000:], flush=True)
assert all(process.returncode == 0 for process, _ in runs)
