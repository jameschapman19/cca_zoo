"""Train CCAPFNs on Modal's GPUs, launched from GitHub Actions.

Modal's client speaks gRPC, which the sandbox this research runs in cannot
reach, so ``.github/workflows/ccapfn-modal.yml`` deploys this app and launches
whatever ``modal_runs.json`` lists each time that file changes on the branch.
Each run trains in its own container and writes its checkpoint and log to the
``ccapfn-runs`` volume. The ``ccapfn-runs`` web endpoint serves that volume
read-only over plain HTTPS: ``?path=NAME`` lists a run's files and
``?path=NAME/train_log.json`` returns one.

``modal_runs.json`` holds ``runs``, each a name, a GPU type, a time limit in
hours, the training script (train.py if absent) and its arguments (``--out`` is
added), and ``cancel``, the call ids of runs to stop. Launch:
``python modal_app.py modal_runs.json`` with MODAL_TOKEN_ID and
MODAL_TOKEN_SECRET set.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).parent
RUNS = Path("/runs")
CODE = Path("/root/ccapfn")

volume = modal.Volume.from_name("ccapfn-runs", create_if_missing=True)
trainer = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.0", "numpy")
    .add_local_dir(HERE, str(CODE), ignore=["**/__pycache__"])
)
server = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
app = modal.App("ccapfn")


@app.function(image=trainer, gpu="T4", volumes={RUNS: volume}, timeout=12 * 3600)
def train(name: str, script: str, args: list[str]) -> None:
    """Run ``script`` with ``args`` into /runs/NAME, committing the volume as it goes.

    The checkpoint and log reach the endpoint at each five-minute commit.
    """
    process = subprocess.Popen(
        [sys.executable, script, *args, "--out", str(RUNS / name)], cwd=CODE
    )
    while True:
        try:
            code = process.wait(timeout=300)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if code:
        raise subprocess.CalledProcessError(code, process.args)


@app.function(image=server, volumes={RUNS: volume})
@modal.fastapi_endpoint(label="ccapfn-runs")
def files(path: str = "") -> Any:  # a listing, or a FileResponse
    """A run directory's listing, or one of its files, from the volume."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    volume.reload()
    target = (RUNS / path).resolve()
    if not target.is_relative_to(RUNS) or not target.exists():
        raise HTTPException(status_code=404)
    if target.is_dir():
        return sorted(p.name + "/" * p.is_dir() for p in target.iterdir())
    return FileResponse(target)


def main() -> None:
    """Cancel and launch the runs the file named on the command line lists."""
    spec = json.loads(Path(sys.argv[1]).read_text())
    for call in spec.get("cancel", []):
        modal.FunctionCall.from_id(call).cancel()
        print(json.dumps({"cancelled": call}), flush=True)
    function = modal.Function.from_name("ccapfn", "train")
    for run in spec.get("runs", []):
        options = function.with_options(gpu=run["gpu"], timeout=run["hours"] * 3600)
        call = options.spawn(run["name"], run.get("script", "train.py"), run["args"])
        print(json.dumps({"run": run["name"], "call": call.object_id}), flush=True)


if __name__ == "__main__":
    main()
