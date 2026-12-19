"""Kaggle script: the Mulan joint multi-target benchmark on one shard of tables.

Runs evaluate_mtr.py (independent TabPFN, sampled chains in random orders and
their mixture, a Gaussian copula on out-of-fold PITs, and the realistic run's
control TabJoint) on the shard ``SHARD`` names; each shard is pushed as its own
Kaggle script with this line set. Results are written after every split, so a
session that runs out of time keeps what it finished.
"""

import subprocess
import sys
import urllib.request

SHARD = "small"
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "density_baselines.py",
    "evaluate_joint.py", "evaluate_real.py", "api.py", "evaluate_mtr.py",
)  # fmt: skip
SHARDS = {
    "small": "slump,enb,edm,jura,sf1,sf2,andro,scpf,wq",
    "rest": "sf1,sf2,andro,scpf,wq",  # small's tables after jura
    "medium": "atp1d,atp7d,osales,rf1",
    "large": "scm20d,scm1d,rf2",
    "tail": "osales,rf1,rf2",  # medium ran out of time after atp7d/0
    "rf2": "rf2",  # scm1d's parquet is truncated at OpenML; large stopped there
}

pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "tabpfn==10.3.0", "psutil", "einops"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(
    f"{BASE}/results/tabjoint_realistic/control/joint.pt", "control.pt"
)
subprocess.run(
    [sys.executable, "evaluate_mtr.py", f"{SHARD}.json", "--tables", SHARDS[SHARD],
     "--tabjoint", "control.pt*4p", "--threads", "4", "--minutes", "690"],
    check=True,
)  # fmt: skip
