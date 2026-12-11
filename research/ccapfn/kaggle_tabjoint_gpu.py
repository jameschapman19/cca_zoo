"""Kaggle script: train and score TabJoint with TabPFN frozen and fine-tuned.

Two arms, one per T4, identical but for one factor (see
results/tabjoint_gpu/DESIGN.md):

- frozen: TabPFN v2 runs as pretrained; only the adapter and the anchored head
  (K = 16) train.
- tuned: a copy of TabPFN that makes the cards trains too, at a hundredth of
  the head's peak rate; the marginals still come from the frozen original.

Both train on the same task stream (seed 0; CCA and causal priors half and
half) for the same wall-clock time, so the tuned arm takes fewer, costlier
steps. MODE "smoke" trains each arm for a few minutes and runs every
evaluation on one table and a few tasks, to check speed and memory on the GPUs;
"full" trains for TRAIN_MINUTES, keeping snapshots at KEEP minutes, then scores
the final model and the snapshots on the 23 real tables (the baseline runs'
tasks, so every score pairs with chained TabPFN's), the final model on the
missing-pattern benchmark (paired with evaluate_missing's shards) and on the
synthetic grid against the exact densities.
"""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

MODE = "full"
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "density_baselines.py", "evaluate_joint.py", "evaluate_real.py",
    "evaluate_missing.py",
)  # fmt: skip
ARMS = {"frozen": [], "tuned": ["--tune-tabpfn", "--lr", "1e-5"]}
SMOKE = MODE == "smoke"
TRAIN_MINUTES = 6 if SMOKE else 450
KEEP = (2, 4) if SMOKE else (60, 180)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.3.0"], check=True
)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(MODE, torch.__version__, gpus, flush=True)
assert len(gpus) == len(ARMS), gpus


def stages(arm: str) -> list[list[str]]:
    """Train one arm, then score it on real tables, missing patterns and the grid."""
    out = f"run_{arm}"
    final = f"--model=tabjoint_{arm}={out}/joint.pt"
    snapshots = [f"--model=tabjoint_{arm}_{m}min={out}/joint_{m}min.pt" for m in KEEP]
    cache = ["--cache", f"{out}/openml_cache"]
    few = ["--shard", "0/23", "--tasks", "2"] if SMOKE else []
    return [
        [
            "train_joint.py", "--device", "cuda", "--amp", "--body", "tabpfn",
            "--head", "anchored", "--components", "16", "--causal", "0.5",
            "--cells", "20000", "--seed", "0", "--minutes", str(TRAIN_MINUTES),
            "--log-every", "10" if SMOKE else "50",
            "--validate-every", "100" if SMOKE else "1000",
            "--save-every", "500", "--keep", *map(str, KEEP), "--out", out,
            *ARMS[arm],
        ],
        [
            "evaluate_real.py", final, *snapshots, "--device", "cuda",
            "--tasks", "16", "--chunk", "16", "--held-out", "64", *cache, *few,
            "--out", f"{out}/eval_real",
        ],
        [
            "evaluate_missing.py", final, "--device", "cuda", *cache, *few,
            "--out", f"{out}/eval_missing",
        ],
        [
            "evaluate_joint.py", final, "--device", "cuda",
            "--tasks", "4" if SMOKE else "64", "--out", f"{out}/eval_joint",
        ],
    ]  # fmt: skip


def chain(arm: str, gpu: int) -> subprocess.Popen:
    """Run one arm on its own GPU, logging to stdout.txt.

    Every evaluation runs once training succeeds, even if another fails; the
    arm fails if any stage does.
    """
    out = Path(f"run_{arm}")
    out.mkdir(exist_ok=True)
    train, *scoring = (" ".join([sys.executable, *s]) for s in stages(arm))
    codes = " ".join(f"{command}; s{i}=$?;" for i, command in enumerate(scoring))
    total = "|".join(f"s{i}" for i in range(len(scoring)))
    script = f"{train} && {{ {codes} exit $(({total})); }}"
    log = open(out / "stdout.txt", "w")  # noqa: SIM115
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    return subprocess.Popen(
        ["bash", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env
    )


runs = [(chain(arm, gpu), arm) for gpu, arm in enumerate(ARMS)]
for process, arm in runs:
    process.wait()
    print(f"{arm} exit", process.returncode, flush=True)
    print(Path(f"run_{arm}/stdout.txt").read_text()[-6000:], flush=True)
assert all(process.returncode == 0 for process, _ in runs)
