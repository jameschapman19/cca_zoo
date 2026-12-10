"""Kaggle script: ten hours of one head on a free CPU session.

CPU sessions use no GPU or TPU quota, run unattended for up to twelve hours and
can be started through the API, so they suit long runs that a browser tab or
this session's container would not survive. The script fetches the code and a
checkpoint at a pinned commit and continues training it on one cosine schedule
over 600 minutes; the run lands in ``run``.

``RUN`` picks the head. Each is pushed as its own Kaggle script, with this line
set, so both can train at once on identical sessions: the anchored head from
the all-kinds checkpoint (kernel ccapfn-anchored-cpu) and the masked baseline
from its matched-update checkpoint (kernel ccapfn-masked-cpu). The masked head
validates less often because each whole row costs one pass per column.
"""

import subprocess
import sys
import urllib.request

import torch

RUN = "anchored"
COMMIT = "7ae5543f4f3d64e322aabb39783483758141f53d"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = ("prior.py", "model.py", "joint.py", "masked.py", "copula.py", "baselines.py")
RUNS = {
    "anchored": (
        "results/anchored_cpu_allkinds/joint.pt",
        ["--head", "anchored", "--components", "4", "--seed", "3"],
        ["--validate-every", "1000", "--checks", "16"],
    ),
    "masked": (
        "results/masked_cpu/joint.pt",
        ["--head", "masked", "--queries", "32", "--seed", "4"],
        ["--validate-every", "5000", "--checks", "8"],
    ),
}
checkpoint, head, validation = RUNS[RUN]
for name in (*CODE, "train.py", "train_joint.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(f"{BASE}/{checkpoint}", "joint.pt")
print(RUN, torch.__version__, "threads", torch.get_num_threads(), flush=True)
command = [
    sys.executable, "train_joint.py", "--device", "cpu", "--warm-joint", "joint.pt",
    *head, "--cells", "8000", "--minutes", "600", "--log-every", "100",
    *validation, "--save-every", "500", "--out", "run",
]  # fmt: skip
subprocess.run(command, check=True)
