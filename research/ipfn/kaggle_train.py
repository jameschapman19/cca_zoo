"""Kaggle script: one training session of the interventional PFN.

Fetches ``research/ipfn`` at COMMIT with git (so ``config.json`` records it), and
trains with ARGS into ``/kaggle/working/run``. If an attached input holds a
``checkpoint.pt`` from an earlier session, training resumes from it. COMMIT and
ARGS are pinned at push.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

COMMIT = "PINNED_AT_PUSH"
ARGS = "PINNED_AT_PUSH"
REPO = "https://github.com/jameschapman19/cca_zoo.git"


def git(*args: str) -> None:
    """Run git in the working directory, failing loudly."""
    subprocess.run(["git", *args], check=True)


git("init", "-q", "repo")
os.chdir("repo")
git("remote", "add", "origin", REPO)
git("sparse-checkout", "set", "research/ipfn")
git("fetch", "-q", "--depth", "1", "origin", COMMIT)
git("checkout", "-q", "FETCH_HEAD")
os.chdir("research/ipfn")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "causal-learn==0.1.4.8"], check=True
)

out = Path("/kaggle/working/run")
out.mkdir(parents=True, exist_ok=True)
earlier = sorted(Path("/kaggle/input").glob("**/checkpoint.pt"))
assert len(earlier) <= 1, earlier
if earlier:
    shutil.copy(earlier[0], out / "checkpoint.pt")
    log = earlier[0].with_name("log.jsonl")
    shutil.copy(log, out / "log.jsonl")
command = [sys.executable, "train.py", "--out", str(out), *ARGS.split()]
subprocess.run(command, check=True)
