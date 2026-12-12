"""Kaggle script: one scenario of the frontier suite, on one shard.

SCENARIO picks the benchmark (results/frontier/DESIGN.md):

- "missing": imputation workloads of 16, 64 and 256 held-out rows per task,
  each row missing its own cells; chained TabPFN with unknowns as NaN in 8
  column orders, so its K-order ensembles cost no extra fits.
- "anomaly": contextual anomalies in 256 held-out rows per task; chained
  TabPFN's whole-row density in 8 column orders.
- "mi": mutual information between two views against its exact value, on
  synthetic tasks; chained TabPFN in both directions.

Every run scores the copula and MODELS; BASELINES adds the TabPFN copula and
kernel densities and the chain. Tasks are seeded by table (or kind) and size,
so later runs with other models pair with these task by task. Each stage writes
eval_<stage>/evaluation.json; a failed stage is reported and the rest still run.
"""

import subprocess
import sys
import urllib.request
from pathlib import Path

SCENARIO, SHARD, SHARDS = "missing", 0, 2
COMMIT = "pinned at push"
MODELS = {
    "kernel": "results/frontier/kernel.pt",
    "causal": "results/causal_cpu_10h/causal.pt",
}
BASELINES = True
BASE = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}/research/ccapfn"
)
CODE = (
    "prior.py", "scm.py", "warps.py", "model.py", "joint.py", "masked.py",
    "tabjoint.py", "copula.py", "density_baselines.py", "evaluate_joint.py",
    "evaluate_real.py", "evaluate_missing.py", "evaluate_anomaly.py",
    "evaluate_mi.py",
)  # fmt: skip
CHAIN = {"missing": "tabpfn_nan", "anomaly": "tabpfn_chain", "mi": "tabpfn_chain"}
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tabpfn==10.3.0"], check=True
)
for name in CODE:
    urllib.request.urlretrieve(f"{BASE}/{name}", name)
models = []
for label, spec in MODELS.items():
    path = spec.split("*")[0]
    local = f"{label}_{Path(path).name}"
    urllib.request.urlretrieve(f"{BASE}/{path}", local)
    models.append(f"--model={label}={local}{spec[len(path) :]}")
baselines = []
if BASELINES:
    for name in ("tabpfn_copula", "tabpfn_kernel", CHAIN[SCENARIO]):
        baselines += ["--baseline", name]
shard = ["--shard", f"{SHARD}/{SHARDS}"]
stages = {
    "missing": {
        f"missing_{held}": [
            "evaluate_missing.py", *shard, "--held-out", str(held), "--orders", "8",
        ]
        for held in (16, 64, 256)
    },
    "anomaly": {
        "anomaly": ["evaluate_anomaly.py", *shard, "--tasks", "8", "--orders", "8"]
    },
    "mi": {"mi": ["evaluate_mi.py", "--tasks", "16"]},
}[SCENARIO]  # fmt: skip
failed = []
for stage, command in stages.items():
    print(f"== {stage}", flush=True)
    code = subprocess.run(
        [sys.executable, *command, *models, *baselines, "--out", f"eval_{stage}"],
        check=False,
    ).returncode
    print(f"== {stage} exit {code}", flush=True)
    if code:
        failed.append(stage)
assert not failed, f"failed stages: {failed}"
