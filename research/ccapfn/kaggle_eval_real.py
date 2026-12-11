"""Kaggle script: score the ten-hour heads on the real OpenML-CTR23 tables.

The masked heads cost one network pass per column for every whole row, and two
orders for the order gap, so scoring four heads on every table, width and
context size takes hours of CPU: a free Kaggle CPU session suits it. The script
fetches the code and checkpoints at a pinned commit, downloads the suite from
OpenML, and writes ``eval_real/evaluation.json``.
"""

import subprocess
import sys
import urllib.request

COMMIT = "a873d554e047ee9139b89971de662876551a2f71"
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "model.py", "joint.py", "masked.py", "copula.py",
    "evaluate_joint.py", "evaluate_real.py",
)  # fmt: skip
MODELS = {
    "anchored": "results/anchored_cpu_allkinds/joint.pt",
    "anchored10h": "results/kaggle_cpu_10h/anchored.pt",
    "masked": "results/masked_cpu/joint.pt",
    "masked10h": "results/kaggle_cpu_10h/masked.pt",
}
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
for label, path in MODELS.items():
    urllib.request.urlretrieve(f"{BASE}/{path}", f"{label}.pt")
command = [
    sys.executable, "evaluate_real.py",
    *(f"--model={label}={label}.pt" for label in MODELS),
    "--tasks", "64", "--held-out", "64", "--out", "eval_real",
]  # fmt: skip
subprocess.run(command, check=True)
