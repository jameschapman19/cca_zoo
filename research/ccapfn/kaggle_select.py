"""Kaggle script: headroom.py variants on one shard of the headroom tables.

Runs headroom.py's ``VARIANTS`` (by default the trained head and the
leave-one-out bandwidth selector) with the realistic run's
control TabJoint on one shard of the headroom test's tables, the same tasks,
so the selector can be set against the trained head and the spare-row upper
bound in results/headroom. ``SHARD`` names the shard; each is pushed as its own
Kaggle script with this line set.
"""

import subprocess
import sys
import urllib.request

SHARD = "cont0"
VARIANTS = "base,select"
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "density_baselines.py",
    "evaluate_joint.py", "evaluate_real.py", "headroom.py",
)  # fmt: skip
SHARDS = {
    "cont0": "video_transcoding,miami_housing,naval_propulsion_plant,"
    "california_housing,kin8nm,white_wine",
    "cont1": "forest_fires,diamonds,superconductivity,kings_county,"
    "grid_stability,pumadyn32nh",
    "disc0": "diamonds,fps_benchmark,energy_efficiency,airfoil_self_noise,abalone",
    "disc1": "cpu_activity,Moneyball,fifa,student_performance_por,"
    "naval_propulsion_plant,video_transcoding",
}

pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "tabpfn==10.3.0", "psutil", "einops"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
urllib.request.urlretrieve(
    f"{BASE}/results/tabjoint_realistic/control/joint.pt", "control.pt"
)
flags = ["--discrete"] if SHARD.startswith("disc") else []
subprocess.run(
    [sys.executable, "headroom.py", "control.pt", f"{SHARD}.json",
     "--tables", SHARDS[SHARD], "--variants", VARIANTS, "--threads", "4",
     *flags],
    check=True,
)  # fmt: skip
