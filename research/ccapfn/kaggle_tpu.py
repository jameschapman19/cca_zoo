"""Kaggle script: fine-tune Kumo-Tabular small as a CCAPFN on a TPU.

Fetches the code at a pinned commit, checks it is on the TPU VM image, installs
structured-data-models (Kumo's code; its weights come from Hugging Face)
without its dependencies so that pip leaves the image's PyTorch alone, and
trains two-view tasks on every TPU chip, as one SPMD program, for a fixed time
budget. The body starts from Kumo's released weights at a fine-tuning rate,
and the parts Kumo lacks (view codes, summary tokens, heads) from scratch at a
rate ten times higher, so the score loss warms up first. Each held-out view
is also scored straight from its cells, a path that starts at zero. It first
prints what the container shows of the TPU. Script kernels pushed through the
API landed on the CPU image, so this is pushed as a one-cell notebook.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import urllib.request

COMMIT = "8fcaf36897f67fc267bb03c2bc0fca58574db371"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
for name in ("prior.py", "model.py", "train.py", "train_tpu.py", "kumo_cca.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
print({k: v for k, v in os.environ.items() if "TPU" in k or "XLA" in k}, flush=True)
print(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*"), flush=True)
# Kaggle's TPU VM image ships PyTorch/XLA. Without it this is the CPU image,
# where libtpu stalls for hours on instance metadata instead of failing.
if importlib.util.find_spec("torch_xla") is None:
    raise RuntimeError("no PyTorch/XLA, so this session is not on the TPU VM image")
pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "--no-deps", "structured-data-models==0.3.0"], check=True)
subprocess.run([*pip, "huggingface_hub", "pyarrow", "safetensors"], check=True)
subprocess.run(
    [
        sys.executable,
        "-c",
        "import torch, torch_xla; print(torch.__version__, torch_xla.__version__)",
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        "train_tpu.py",
        "--body",
        "kumo",
        "--cell-path",
        "--views",
        "2",
        "--rows",
        "32,64,128,256",
        "--widths",
        "4,8,16,32",
        "--cells",
        "50000",
        "--minutes",
        "480",
        "--lr",
        "1e-4",
        "--head-lr",
        "1e-3",
        "--score-warmup",
        "1000",
        "--out",
        "run",
    ],
    check=True,
    env={**os.environ, "PJRT_DEVICE": "TPU"},
)
