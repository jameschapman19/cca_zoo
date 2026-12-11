"""Kaggle script: train and score the TabPFN-body joint, K = 16 and K = 64.

Fetches the code at a pinned commit and installs TabPFN v2, whose network
stays frozen. On each of the two T4s it trains the adapter layers and the
anchored head (tabjoint.py) on the CCA and causal priors, one run with up to
16 components and one with up to 64, then scores the model on the 23 real
tables (the same tasks as the baseline runs, so every score pairs with
chained TabPFN's), on the missing-pattern benchmark (paired with
evaluate_missing's shards in the same way) and on the synthetic grid against
the exact densities.
"""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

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
TRAIN_MINUTES = "450"
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.3.0"], check=True
)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(torch.__version__, gpus, flush=True)
assert len(gpus) == 2, gpus


def stage(components: str) -> list[list[str]]:
    """Train, then score on real tables, missing patterns and the synthetic grid."""
    out = f"run_k{components}"
    model = f"--model=tabjoint{components}={out}/joint.pt"
    return [
        [
            "train_joint.py", "--device", "cuda", "--amp", "--body", "tabpfn",
            "--head", "anchored", "--components", components, "--causal", "0.5",
            "--cells", "20000", "--minutes", TRAIN_MINUTES, "--log-every", "50",
            "--validate-every", "1000", "--save-every", "500", "--out", out,
        ],
        [
            "evaluate_real.py", model, "--device", "cuda", "--tasks", "16",
            "--chunk", "16", "--held-out", "64", "--cache", f"{out}/openml_cache",
            "--out", f"{out}/eval_real",
        ],
        [
            "evaluate_missing.py", model, "--device", "cuda", "--cache",
            f"{out}/openml_cache", "--out", f"{out}/eval_missing",
        ],
        [
            "evaluate_joint.py", model, "--device", "cuda", "--tasks", "64",
            "--out", f"{out}/eval_joint",
        ],
    ]  # fmt: skip


def chain(components: str, gpu: int) -> subprocess.Popen:
    """Run one arm's stages in order on its own GPU, logging to stdout.txt."""
    out = Path(f"run_k{components}")
    out.mkdir(exist_ok=True)
    script = " && ".join(
        " ".join([sys.executable, *command]) for command in stage(components)
    )
    log = open(out / "stdout.txt", "w")  # noqa: SIM115
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    return subprocess.Popen(
        ["bash", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env
    )


runs = [(chain(k, gpu), k) for gpu, k in enumerate(("16", "64"))]
for process, k in runs:
    process.wait()
    print(f"K={k} exit", process.returncode, flush=True)
    print(Path(f"run_k{k}/stdout.txt").read_text()[-4000:], flush=True)
assert all(process.returncode == 0 for process, _ in runs)
