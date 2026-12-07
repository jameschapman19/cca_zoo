"""Kaggle script: fine-tune Kumo-Tabular small as a CCAPFN on every GPU.

Fetches the code at a pinned commit and installs structured-data-models, which
holds Kumo's code; its weights come from Hugging Face. Trains two-view tasks for
a fixed time budget under torchrun, one process per GPU, in half precision. The
body starts from Kumo's released weights and the heads from scratch, so the
score loss warms up first. The package is installed without its dependencies so
that pip leaves the image's PyTorch alone.
"""

import subprocess
import sys
import urllib.request

import torch

COMMIT = "86136394e467d07dcaa832052c0998d3fab7090a"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
for name in ("prior.py", "model.py", "train.py", "kumo_cca.py"):
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*pip, "--no-deps", "structured-data-models==0.3.0"], check=True)
subprocess.run([*pip, "huggingface_hub", "pyarrow", "safetensors"], check=True)
gpus = torch.cuda.device_count()
print(
    torch.__version__,
    f"{gpus} GPU(s):",
    [torch.cuda.get_device_name(i) for i in range(gpus)],
)
subprocess.run(
    [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={gpus}",
        "train.py",
        "--body",
        "kumo",
        "--views",
        "2",
        "--minutes",
        "120",
        "--cells",
        "100000",
        "--lr",
        "1e-4",
        "--score-warmup",
        "1000",
        "--amp",
        "--out",
        "run",
    ],
    check=True,
)
