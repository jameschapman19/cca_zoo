"""Kaggle script: train the toy CCAPFN with the linear score head for 15k steps.

Same seed, schedule and task stream as run 3, so the two differ only in the head.
"""

import subprocess
import sys
import urllib.request

COMMIT = "62a1162e493ec4fea7f9cf496cdb50d625c08145"
URL = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}"
    "/research/ccapfn_toy/ccapfn_toy.py"
)

urllib.request.urlretrieve(URL, "ccapfn_toy.py")
subprocess.run(
    [
        sys.executable,
        "ccapfn_toy.py",
        "--head",
        "linear",
        "--steps",
        "15000",
        "--seed",
        "0",
        "--out",
        "run",
    ],
    check=True,
)
