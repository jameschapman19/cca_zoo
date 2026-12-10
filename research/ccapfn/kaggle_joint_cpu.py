"""Kaggle script: ten hours of the anchored head on a free CPU session.

CPU sessions use no GPU or TPU quota, run unattended for up to twelve hours and
can be started through the API, so they suit long runs that a browser tab or
this session's container would not survive. The script fetches the code and
the anchored all-kinds checkpoint at a pinned commit and continues training it
on one cosine schedule over 600 minutes; the run lands in ``run``.
"""

import subprocess
import sys
import urllib.request

import torch

COMMIT = "f4a7ef293d796b48cc61d0fcd33b1e796d2b3f60"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = ("prior.py", "model.py", "joint.py", "masked.py", "copula.py", "baselines.py")
for name in (*CODE, "train.py", "train_joint.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/results/anchored_cpu_allkinds/joint.pt", "joint.pt")
print(torch.__version__, "threads", torch.get_num_threads(), flush=True)
command = [
    sys.executable, "train_joint.py", "--device", "cpu",
    "--warm-joint", "joint.pt", "--head", "anchored", "--components", "4",
    "--cells", "8000", "--minutes", "600", "--seed", "3",
    "--log-every", "100", "--validate-every", "1000", "--save-every", "500",
    "--checks", "16", "--out", "run",
]  # fmt: skip
subprocess.run(command, check=True)
