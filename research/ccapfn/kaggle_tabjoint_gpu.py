"""Kaggle script: train and score TabJoint with TabPFN frozen and fine-tuned.

TabJoint is TabPFN v2's pretrained network, an adapter and the kernel head:
one Gaussian per context row on normal scores, so every table gets one exact
joint density. Two arms, one per T4, identical but for one factor (see
results/tabjoint_gpu/DESIGN.md):

- frozen: TabPFN runs as pretrained; only the adapter and the head train.
- tuned: a copy of TabPFN that makes the cards trains too, at a hundredth of
  the head's peak rate; the marginals still come from the frozen original.

Both train on the same task stream (seed 0: half CCA and half causal tasks, a
quarter of tasks with discrete columns, missing cells on) for the same wall
clock, so the tuned arm takes fewer, costlier steps. Each arm then runs its
scoring stages in order of priority, each only while the session has time
left and stopped at DEADLINE, so outputs are saved inside Kaggle's 12-hour
limit:

1. real: the 23 real tables, the final model as a powered four-member
   ensemble (the primary endpoint) and alone, on the baseline runs' tasks, so
   every score pairs with chained TabPFN's;
2. missing: the missing-pattern benchmark, paired with evaluate_missing's
   shards;
3. synthetic: the synthetic grid against the exact densities;
4. discrete: the real tables with discrete columns kept, paired with the
   discrete baseline shards;
5. privacy: whether draws copy context rows;
6. snapshots: the models kept at KEEP minutes on the real tables, to show
   whether training was still paying.

MODE "smoke" trains each arm for a few minutes and runs every stage on one or
two tables and a few tasks, to time the stages and check memory.
"""

import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MODE = "full"
COMMIT = "pinned at push"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "baselines.py", "train.py", "train_joint.py",
    "density_baselines.py", "evaluate_joint.py", "evaluate_real.py",
    "evaluate_missing.py", "privacy.py",
)  # fmt: skip
CARDS = "table"
ROWS = "32,64,128,256"
# The tuned arm backpropagates through TabPFN, which needs memory for every
# cell: it takes the same 20,000-cell batches in slices of 4,000, one backward
# pass each, which gives the same update.
ARMS = {
    "frozen": [],
    "tuned": ["--tune-tabpfn", "--lr", "1e-5", "--micro-cells", "4000"],
}
SMOKE = MODE == "smoke"
TRAIN_MINUTES = 6 if SMOKE else 420
KEEP = (2, 4) if SMOKE else (60, 180)
DEADLINE = time.time() + 60 * (50 if SMOKE else 690)
CACHE = "openml_cache"
# Kaggle's image ships PyTorch built for CUDA 13, without kernels for the T4
# (compute capability 7.5); the same release built for CUDA 12.8 has them.
TORCH = "torch==2.11.0+cu128"
PREFLIGHT = """
import torch
print(torch.__version__, torch.cuda.get_arch_list(), flush=True)
for dtype in (torch.float32, torch.float64):
    a = torch.randn(64, 8, 8, device="cuda", dtype=dtype)
    eye = torch.eye(8, device="cuda", dtype=dtype)
    chol = torch.linalg.cholesky(a @ a.mT + 8 * eye)
    b = torch.randn(64, 8, 3, device="cuda", dtype=dtype)
    torch.cholesky_solve(b, chol)
    torch.linalg.solve_triangular(chol, b, upper=False)
    torch.special.log_ndtr(b), torch.special.ndtri(torch.rand_like(b))
with torch.autocast("cuda", dtype=torch.float16):
    torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")
torch.cuda.synchronize()
"""

pip = [sys.executable, "-m", "pip", "install", "-q"]
index = "https://download.pytorch.org/whl/cu128"
subprocess.run([*pip, TORCH, "--extra-index-url", index], check=True)
subprocess.run([*pip, "tabpfn==10.3.0"], check=True)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
gpus = subprocess.run(
    ["nvidia-smi", "-L"], capture_output=True, text=True, check=True
).stdout.splitlines()
print(MODE, gpus, flush=True)
assert len(gpus) == len(ARMS), gpus
for gpu in range(len(gpus)):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    subprocess.run([sys.executable, "-c", PREFLIGHT], check=True, env=env)
fetch = "from pathlib import Path; from evaluate_real import fetch; fetch(Path('{}'))"
subprocess.run([sys.executable, "-c", fetch.format(CACHE)], check=True)


def stages(arm: str) -> list[tuple[str, list[str]]]:
    """One arm's training and scoring commands, in order of priority."""
    out = f"run_{arm}"
    joint = f"{out}/joint.pt"
    ensemble = f"--model=tabjoint_{arm}={joint}*4p"
    single = f"--model=tabjoint_{arm}_single={joint}"
    snapshots = [
        f"--model=tabjoint_{arm}_{m:g}min={out}/joint_{m:g}min.pt" for m in KEEP
    ]
    shared = ["--device", "cuda", "--cache", CACHE]
    real = ["--chunk", "16", "--held-out", "64"]
    few = ["--shard", "0/23", "--tasks", "2"] if SMOKE else ["--tasks", "16"]
    return [
        ("train", [
            "train_joint.py", "--device", "cuda", "--amp", "--body", "tabpfn",
            "--head", "kernel", "--cards", CARDS, "--rows", ROWS,
            "--causal", "0.5", "--discrete", "0.25", "--cells", "20000",
            "--seed", "0", "--minutes", str(TRAIN_MINUTES),
            "--log-every", "10" if SMOKE else "50",
            "--validate-every", "100" if SMOKE else "1000",
            "--save-every", "500", "--keep", *map(str, KEEP), "--out", out,
            *ARMS[arm],
        ]),
        ("real", [
            "evaluate_real.py", ensemble, single, *shared, *real, *few,
            "--out", f"{out}/eval_real",
        ]),
        ("missing", [
            "evaluate_missing.py", ensemble, *shared,
            *(["--shard", "0/23", "--tasks", "2"] if SMOKE else []),
            "--out", f"{out}/eval_missing",
        ]),
        ("synthetic", [
            "evaluate_joint.py", single, "--device", "cuda",
            "--tasks", "4" if SMOKE else "64", "--out", f"{out}/eval_joint",
        ]),
        ("discrete", [
            "evaluate_real.py", "--discrete", ensemble, *shared, *real, *few,
            "--out", f"{out}/eval_discrete",
        ]),
        ("privacy", [
            "privacy.py", single, *shared,
            *(["--shard", "0/23", "--tasks", "2"] if SMOKE else []),
            "--out", f"{out}/privacy",
        ]),
        ("snapshots", [
            "evaluate_real.py", *snapshots, *shared, *real, *few,
            "--out", f"{out}/eval_snapshots",
        ]),
    ]  # fmt: skip


def run(arm: str, gpu: int, failed: dict[str, list[str]]) -> None:
    """Run one arm's stages on its own GPU, logging to run_<arm>/stdout.txt.

    A stage starts only with ten minutes or more left before DEADLINE and is
    stopped there; scoring stops if training fails. Stages that exit non-zero
    or run out of time are recorded in ``failed``.
    """
    out = Path(f"run_{arm}")
    out.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    failed[arm] = []
    with open(out / "stdout.txt", "w") as log:
        for name, command in stages(arm):
            left = DEADLINE - time.time()
            if left < 600:
                print(
                    f"== {name} skipped, {left / 60:.0f} min left", file=log, flush=True
                )
                continue
            began = time.time()
            print(f"== {name}: {' '.join(command)}", file=log, flush=True)
            try:
                code = subprocess.run(
                    [sys.executable, *command], stdout=log, stderr=subprocess.STDOUT,
                    env=env, timeout=left, check=False,
                ).returncode  # fmt: skip
            except subprocess.TimeoutExpired:
                code = "out of time"
            minutes = (time.time() - began) / 60
            print(
                f"== {name} exit {code} after {minutes:.1f} min", file=log, flush=True
            )
            if code != 0:
                failed[arm].append(name)
                if name == "train":
                    return


failed: dict[str, list[str]] = {}
threads = [
    threading.Thread(target=run, args=(arm, gpu, failed))
    for gpu, arm in enumerate(ARMS)
]
for thread in threads:
    thread.start()
for thread, arm in zip(threads, ARMS, strict=True):
    thread.join()
    print(f"{arm} failed stages:", failed[arm], flush=True)
    log = Path(f"run_{arm}/stdout.txt").read_text()
    print("\n".join(line for line in log.splitlines() if line.startswith("==")))
    print(log[-4000:], flush=True)
assert not any(failed.values()), failed
