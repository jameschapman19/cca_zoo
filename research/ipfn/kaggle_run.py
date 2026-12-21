"""Kaggle script: run one experiment module of the interventional PFN.

Fetches ``research/ipfn`` at COMMIT with git, runs ``python -m MODULE ARGS`` from
it, and copies ``results/`` to ``/kaggle/working/results``. COMMIT, MODULE and
ARGS are pinned at push.
"""

import os
import shutil
import subprocess
import sys

COMMIT = "PINNED_AT_PUSH"
MODULE = "PINNED_AT_PUSH"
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
subprocess.run([sys.executable, "-m", MODULE, *ARGS.split()], check=True)
shutil.copytree("results", "/kaggle/working/results", dirs_exist_ok=True)
