"""Kaggle script: does training on realistic tables close TabJoint's real-table gap?

Both arms continue the fine-tuned TabJoint of results/tabjoint_gpu (warm start,
TabPFN copy tuned at 1e-5) for the same wall clock on the same task stream,
one per T4, identical but for one factor (results/tabjoint_realistic/DESIGN.md):

- control: the earlier run's tasks (half CCA, half causal, a quarter with
  discrete columns, missing cells on), so any gain from more training alone
  shows here;
- realistic: half the tasks cut instead from a bank of TabICL prior tables
  (realistic.py), with lattices and duplicated rows, the rest as control.

The bank is built first, on the session's CPUs. Each arm then scores, in order
of priority and only while time is left before DEADLINE:

1. real: the 23 real tables, as a powered four-member ensemble and alone,
   paired task by task with chained TabPFN (results/real_baselines);
2. discrete: the real tables with discrete columns kept, paired with the
   discrete baseline shards;
3. synthetic: the synthetic grid against exact densities, to check the new
   tasks cost nothing there;
4. snapshots: the models kept at KEEP minutes on the real tables.

MODE "smoke" trains each arm for a few minutes on a small bank and runs every
stage on one table and a few tasks.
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
    "realistic.py", "results/tabjoint_gpu/tuned/joint.pt",
)  # fmt: skip
CARDS = "table"
ROWS = "32,64,128,256"
WARM = "results/tabjoint_gpu/tuned/joint.pt"
BANK = "bank.pt"
ARMS = {"control": [], "realistic": ["--realistic", "0.5", "--bank", BANK]}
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
subprocess.run([*pip, "--no-deps", "tabicl==2.2.1"], check=True)
subprocess.run([*pip, "psutil", "einops", "xgboost"], check=True)
for name in CODE:
    Path(name).parent.mkdir(parents=True, exist_ok=True)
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
tables = "400" if SMOKE else "40000"
subprocess.run(
    [sys.executable, "realistic.py", BANK, "--tables", tables, "--jobs", "4"],
    check=True,
)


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
            "--warm-joint", WARM, "--tune-tabpfn", "--lr", "1e-5", *ARMS[arm],
        ]),
        ("real", [
            "evaluate_real.py", ensemble, single, *shared, *real, *few,
            "--out", f"{out}/eval_real",
        ]),
        ("discrete", [
            "evaluate_real.py", "--discrete", ensemble, *shared, *real, *few,
            "--out", f"{out}/eval_discrete",
        ]),
        ("synthetic", [
            "evaluate_joint.py", single, "--device", "cuda",
            "--tasks", "4" if SMOKE else "64", "--out", f"{out}/eval_joint",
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
