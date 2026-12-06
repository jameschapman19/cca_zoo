"""Kaggle script: continue the toy CCAPFN from run 3's checkpoint for 45k more steps.

The notebook takes the ``ccapfn-toy`` notebook's output as an input, so run 3's
checkpoint is mounted somewhere under /kaggle/input.
"""

import glob
import subprocess
import sys
import urllib.request

COMMIT = "b54f1250320f82cdd09fdbb3ba08c58949d0224d"
URL = (
    f"https://raw.githubusercontent.com/jameschapman19/cca_zoo/{COMMIT}"
    "/research/ccapfn_toy/ccapfn_toy.py"
)

urllib.request.urlretrieve(URL, "ccapfn_toy.py")
(checkpoint,) = glob.glob("/kaggle/input/**/ccapfn.pt", recursive=True)
subprocess.run(
    [
        sys.executable,
        "ccapfn_toy.py",
        "--resume",
        checkpoint,
        "--steps",
        "45000",
        "--max-minutes",
        "480",
        "--seed",
        "1",
        "--out",
        "run",
    ],
    check=True,
)
